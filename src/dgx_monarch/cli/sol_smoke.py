"""Explicit model-free Sol kernel smoke; never used by passive Doctor."""
from __future__ import annotations

import inspect
import json
import math
import shlex
import subprocess
from collections.abc import Callable
from typing import Any, TypedDict, cast

from ..config import ClusterConfig, HostConfig
from ..restart_words import START
from .lifecycle import _is_local, _pkg_src_dir, _pybin_shell, run_on_host
from .lifecycle_lock import lifecycle_lock_source
from .lifecycle_managed import (
    POLICY_STALE,
    POLICY_STALE_EXIT,
    managed_source_probe,
    probe_cause,
    probe_failure,
)
from .lifecycle_systemd import MANAGED_SRC_REL
from .probe_certainty import SSH_LOST_EXIT, UNKNOWN_EXIT


class SmokeResult(TypedDict):
    backend: str
    capability: list[int]
    relative_l2: float
    shape: list[int]
    dtype: str
    scope: str


RESULT_PREFIX = "DGXM_SOL_SMOKE="
# The last line of a run the Worker source check stopped: the check's exit code.
SOURCE_EXIT_LINE = "dgxm_sol_smoke_source_exit="
# The one line of a run whose Worker source folder does not exist.
NO_SOURCE = "DGXM_SOL_SMOKE_NO_SOURCE"
# The one line of a run whose Worker source link moved while it was checked or bound.
MOVED = "DGXM_SOL_SMOKE_SOURCE_MOVED"
MOVED_REFUSAL = ("the Worker source link on that host moved while the smoke checked it, which only "
                 "a writer outside the lifecycle lock can do; run the smoke again")
# The one line of a run that met another lifecycle operation holding the lock.
LOCK_BUSY = "DGXM_SOL_SMOKE_LOCK_BUSY"


def kernel_control(torch: Any, sol_attn: Callable[..., Any], get_backend: Callable[..., str],
                   enable_cute: Callable[[], str]) -> SmokeResult:
    """Execute one BF16 full-KV control; injectable dependencies keep tests CPU-only."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.set_device(0)
    capability = tuple(torch.cuda.get_device_capability())
    enable_cute()
    backend = str(get_backend(torch.cuda.current_device()))
    if capability == (12, 1) and backend != "cute_sm120":
        raise RuntimeError("GB10 requires the CuTe backend")
    generator = torch.Generator(device="cuda").manual_seed(0)
    with torch.inference_mode():
        q, k, v = (torch.randn((1, 4096, 1, 128), device="cuda", dtype=torch.bfloat16,
                               generator=generator).contiguous() for _ in range(3))
        output = sol_attn(q, k, v, tau=1.0, thresh_type="exact", kv_splits=1,
                          sink_start=0, sink_tokens=4096)
        torch.cuda.synchronize()
        reference = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2).contiguous()
        torch.cuda.synchronize()
        if output.dtype != q.dtype or output.device != q.device:
            raise RuntimeError("Sol output dtype or device differs from BF16 CUDA input")
        if output.shape != reference.shape or not bool(torch.isfinite(output).all()):
            raise RuntimeError("Sol output shape or finiteness check failed")
        if not bool(torch.isfinite(reference).all()):
            raise RuntimeError("SDPA reference is nonfinite")
        denominator = reference.float().norm().item()
        if denominator <= 0:
            raise RuntimeError("SDPA reference has zero norm")
        error = (output.float() - reference.float()).norm().item() / denominator
        if not 0 <= error <= 0.01:
            raise RuntimeError("Sol dense control exceeds relative L2 tolerance")
    return {"backend": backend, "capability": list(capability), "relative_l2": error,
            "shape": [1, 4096, 1, 128], "dtype": "bfloat16", "scope": "dense-kernel-control"}


def _parse_result(stdout: str) -> SmokeResult:
    lines = [line[len(RESULT_PREFIX):] for line in stdout.splitlines()
             if line.startswith(RESULT_PREFIX)]
    if len(lines) != 1:
        raise ValueError("missing or ambiguous smoke result")
    result = json.loads(lines[0])
    if not isinstance(result, dict):
        raise ValueError("invalid smoke result")
    error = result.get("relative_l2")
    capability = result.get("capability")
    backend = result.get("backend")
    if (not isinstance(error, (int, float)) or isinstance(error, bool) or not math.isfinite(error) or not 0 <= error <= 0.01
            or not isinstance(capability, list) or len(capability) != 2
            or not all(type(part) is int and 0 <= part < 100 for part in capability)
            or not isinstance(backend, str) or not backend or len(backend) > 80
            or not all(char.isalnum() or char == "_" for char in backend)
            or (capability == [12, 1] and backend != "cute_sm120")
            or result.get("shape") != [1, 4096, 1, 128]
            or result.get("dtype") != "bfloat16"
            or result.get("scope") != "dense-kernel-control"):
        raise ValueError("invalid smoke evidence")
    return cast(SmokeResult, result)


def _worker_source(host: HostConfig) -> str:
    """The shell-quoted source a plain (unmanaged) Worker on this host imports, as `dgxm up` sets it."""
    return shlex.quote(str(_pkg_src_dir())) if _is_local(host) else f'"$HOME/{MANAGED_SRC_REL}"'


_LOCK_MARKER = "DGXM_SOL_SMOKE_LOCKED_PAYLOAD"
# Take the host's lifecycle lock without waiting (a lifecycle operation in
# progress refuses the smoke), then run the payload under it; the lock is held
# until the payload ends.
_LOCKED_RUN = lifecycle_lock_source() + r'''
import subprocess, sys
from pathlib import Path
try:
    lock_fd = acquire_lifecycle_lock(Path.home(), nonblocking=True)
except BlockingIOError:
    print("DGXM_SOL_SMOKE_LOCK_BUSY")
    raise SystemExit(1)
raise SystemExit(subprocess.run(["/bin/bash", "-s"], input=sys.stdin.buffer.read()).returncode)
'''


def smoke_script(config: ClusterConfig, host: HostConfig, plain_source: str) -> str:
    """Guard and kernel share a process under the ordinary host lifecycle lock.

    ``-I`` drops PYTHONPATH, so the script puts the Worker's own source on
    ``sys.path``: the source the host's Worker service imports, chosen by the
    ownership check ``dgxm up`` runs (``managed_source_probe``), and
    ``plain_source`` for a plain install. The lock is taken first, and the
    check, the bind to the real folder and the import all run under it, as
    ``dgxm up``'s own check does. The link's real folder is read before the
    check and again after it, and once more by the Python, so a link that a
    writer outside the lock moves at any of those points refuses the run.
    """
    from .sol_install_guard import PROBE_SOURCE

    source = ("from __future__ import annotations\n" + PROBE_SOURCE + "\n"
              + inspect.getsource(kernel_control) + f'''
import json, os, sys
require_idle()
worker_source, checked = sys.argv[1], sys.argv[2]
if os.path.realpath(worker_source) != checked:
    print({MOVED!r})
    raise SystemExit(1)
sys.path.insert(0, checked)
from dgx_monarch.cli.worker_process_env import filter_worker_environment
filter_worker_environment(os.environ)
import torch
from sol_attn import sol_attn, get_sol_attn_backend
from dgx_monarch.adapters.sol_attention_backend import enable_cute_on_gb10
result = kernel_control(torch, sol_attn, get_sol_attn_backend, enable_cute_on_gb10)
print("DGXM_SOL_SMOKE=" + json.dumps(result, allow_nan=False))
''')
    payload = f'''set -eu
{_pybin_shell(config.python_bin)}
DGXM_SMOKE_LINK="$HOME/{MANAGED_SRC_REL}"
DGXM_SMOKE_BEFORE=$(cd "$DGXM_SMOKE_LINK" 2>/dev/null && pwd -P) || DGXM_SMOKE_BEFORE=
DGXM_SMOKE_STATUS=0
DGXM_SMOKE_KIND=$(
{managed_source_probe(config, host)}) || DGXM_SMOKE_STATUS=$?
case "$DGXM_SMOKE_STATUS:$DGXM_SMOKE_KIND" in
  0:MANAGED|{POLICY_STALE_EXIT}:{POLICY_STALE}) DGXM_SMOKE_SOURCE="$DGXM_SMOKE_LINK";;
  0:PLAIN) DGXM_SMOKE_SOURCE={plain_source};;
  *) printf '%s\\n' "$DGXM_SMOKE_KIND"; echo "{SOURCE_EXIT_LINE}$DGXM_SMOKE_STATUS"; exit 1;;
esac
DGXM_SMOKE_REAL=$(cd "$DGXM_SMOKE_SOURCE" 2>/dev/null && pwd -P) || {{ echo {NO_SOURCE}; exit 1; }}
if [ "$DGXM_SMOKE_SOURCE" = "$DGXM_SMOKE_LINK" ] && [ "$DGXM_SMOKE_REAL" != "$DGXM_SMOKE_BEFORE" ]; then
  echo {MOVED}
  exit 1
fi
"$PYBIN" -I -c {shlex.quote(source)} "$DGXM_SMOKE_SOURCE" "$DGXM_SMOKE_REAL"'''
    if f"\n{_LOCK_MARKER}\n" in payload:
        raise ValueError("invalid Sol smoke payload")
    return (f"set -eu\n{_pybin_shell(config.python_bin)}\n"
            f'"$PYBIN" -I -S -B -c {shlex.quote(_LOCKED_RUN)} <<\'{_LOCK_MARKER}\'\n'
            f"{payload}\n{_LOCK_MARKER}")


def host_script(config: ClusterConfig, host: HostConfig) -> str:
    """The smoke script for one host, which the command line and Studio both run."""
    return smoke_script(config, host, _worker_source(host))


def source_refusal(stdout: str) -> str | None:
    """The cause, in `dgxm up`'s words, when the Worker source check stopped the run."""
    lines = stdout.strip().splitlines()
    if lines == [NO_SOURCE]:
        return ("the source folder that host's Worker service imports does not exist there; "
                f"{START}, which copies the package into it")
    if lines == [MOVED]:
        return MOVED_REFUSAL
    if lines == [LOCK_BUSY]:
        return ("another lifecycle operation holds that host's lifecycle lock (a `dgxm up`, "
                "`down`, `restart` or update); run the smoke when it ends")
    code = lines[-1][len(SOURCE_EXIT_LINE):] if lines and lines[-1].startswith(SOURCE_EXIT_LINE) else ""
    if not code.isdigit():
        return None
    probe = subprocess.CompletedProcess([], int(code), "\n".join(lines[:-1]), "")
    return probe_cause(probe_failure(probe, locked=False), probe)


def cmd_sol_smoke(config: ClusterConfig, *, idle_maintenance: bool = False,
                  timeout_s: int = 300) -> int:
    """Run explicit kernel controls sequentially, with no mesh or Worker changes."""
    if not idle_maintenance:
        print("Sol smoke refused: --idle-maintenance is required; close ComfyUI and settle actors first.")
        return 2
    if not config.hosts or any(host.gpus != 1 for host in config.hosts):
        print("Sol smoke requires configured single-GPU hosts.")
        return 2
    if not 30 <= timeout_s <= 1800:
        print("Sol smoke timeout must be between 30 and 1800 seconds.")
        return 2
    for host in config.hosts:
        try:
            completed = run_on_host(config, host, host_script(config, host), timeout=timeout_s,
                                    require_known_locality=True)
            if completed.returncode:
                refusal = source_refusal(completed.stdout)
                if refusal is not None:
                    print(f"{host.name}: Sol smoke refused: {refusal}; nothing ran there. "
                          "Remaining hosts untested.")
                    return 1
                if completed.returncode == SSH_LOST_EXIT:  # ssh lost the host or never reached it: the kernel may still run
                    raise ConnectionError("smoke transport exited 255")
                print(f"{host.name}: Sol smoke refused or failed (exit {completed.returncode}); "
                      "check idle state and optional dependencies. Remaining hosts untested.")
                return 1
            result = _parse_result(completed.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            print(f"{host.name}: Sol smoke outcome unknown; settle this host before retrying. "
                  "Remaining hosts untested.")
            return UNKNOWN_EXIT
        print(f"{host.name}: dense kernel control PASS backend={result['backend']} "
              f"relative_l2={result['relative_l2']:.6g}")
    print("Model-free kernel execution only; no render, sparse-attention fidelity or model accuracy evidence.")
    return 0
