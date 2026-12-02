"""Read swap, boot records and GPU co-residents, check SageAttention and each
host's system Python for ``dgxm doctor``.

The remote swap probe emits prefixed lines in doctor's per-host heredoc. The
Sage kernel probe checks the same ``nvidia-smi`` process list as the
co-resident GPU row and skips when another GPU process is observed. A command
that exits non-zero, or prints what its query cannot print, observed nothing:
its row says unobserved rather than an empty history or an idle GPU.

The system Python probe runs on each host as its own shell command, apart
from the heredoc, so its row still appears when the Worker venv is broken.

The kernel probe is doctor's only CUDA workload. Doctor checks CUDA
availability and imports SageAttention without allocating tensors, then runs
the kernel in a bounded subprocess of the caller's interpreter. A stale-ABI
crash therefore terminates the subprocess rather than doctor.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
from collections.abc import Callable

from ..config import ClusterConfig, HostConfig
from .lifecycle_generation import SYSTEM_PYTHON, SYSTEM_PYTHON_MIN
from .probe_certainty import FAIL, OK, WARN

SAGE_NAME = "sageattention"
FALLBACK_NAME = "sageattention fallbacks"
TROUBLESHOOTING_ENTRY = "docs/TROUBLESHOOTING.md #89"
_REBUILD_HINT = f"rebuild sageattention against the installed torch; {TROUBLESHOOTING_ENTRY}"

KERNEL_PROBE_TIMEOUT_S = 20.0

# Run standalone as `python_bin -c KERNEL_PROBE_SOURCE`, never embedded in
# another f-string, so it needs no brace escaping. head_dim 128 catches a
# missing or shadowed kernel; head_dim 64 adds the head_dim-conditional path.
KERNEL_PROBE_SOURCE = """import torch
from sageattention import sageattn
for _hd in (128, 64):
    _q = torch.randn(1, 8, 1024, _hd, dtype=torch.float16, device="cuda")
    _o = sageattn(_q, _q, _q, tensor_layout="HND")
    torch.cuda.synchronize()
    assert _o.shape == _q.shape and torch.isfinite(_o).all()
print("SAGE_KERNEL_PROBE_OK")"""

# Doctor selects the remote swap line from the per-host script output by this prefix.
SWAP_LINE_PREFIX = "swap_kib="

# Substituted into doctor.py's per-host f-string, like sol_attn_row.PROBE_SOURCE.
# It is a plain string, so its own f-string braces reach the child as written.
# An unreadable file prints swap_kib=unread and a size it cannot read
# swap_kib=malformed, so neither reads as swap off.
SWAP_PROBE_SOURCE = """_swap_state = "ok"
try:
    with open("/proc/swaps") as _swf:
        _swap_lines = _swf.read().splitlines()[1:]
except OSError:
    _swap_lines, _swap_state = [], "unread"
_swap_kib = 0
_swap_paths = []
for _sl in _swap_lines:
    _sp = _sl.split()
    if len(_sp) >= 3:
        _swap_paths.append(_sp[0])
        if _sp[2].isdigit():
            _swap_kib += int(_sp[2])
        else:
            _swap_state = "malformed"
_swap_field = _swap_kib if _swap_state == "ok" else _swap_state
print(f"swap_kib={_swap_field} swap_paths={','.join(_swap_paths) or 'none'}")"""

# Prints the interpreter's version, then exits 1 when it is older than the
# helpers need. It holds no single quote, so shlex.join quotes it as one word.
SYSTEM_PYTHON_PROBE_SOURCE = (
    'import sys; print("%d.%d.%d" % sys.version_info[:3]); '
    f"raise SystemExit(sys.version_info < {SYSTEM_PYTHON_MIN!r})")
SYSTEM_PYTHON_PROBE = shlex.join((SYSTEM_PYTHON, "-I", "-S", "-c", SYSTEM_PYTHON_PROBE_SOURCE))
SYSTEM_PYTHON_PROBE_TIMEOUT_S = 15
_VERSION_LINE = re.compile(r"(\d+)\.(\d+)\.(\d+)")

DEFAULT_FALLBACK_LOG = "~/comfyui-monarch.log"
_FALLBACK_ERROR_LINE = "Error running sage attention"
_FALLBACK_BENIGN = "Unsupported head_dim"


def _read_proc_swaps() -> str:
    """The local box's `/proc/swaps`. No sudo; readable by any user."""
    with open("/proc/swaps") as f:
        return f.read()


def _parse_swap(content: str) -> tuple[float, list[str]]:
    """`(gib, paths)` over every active swap device in `/proc/swaps` text."""
    gib_total = 0
    paths: list[str] = []
    for line in content.splitlines()[1:]:  # header row first
        parts = line.split()
        if len(parts) < 3:
            continue
        paths.append(parts[0])
        try:
            gib_total += int(parts[2])
        except ValueError:
            continue
    return gib_total / (1024 * 1024), paths


def _swap_warn_detail(gib: float, paths: list[str]) -> str:
    return (f"{gib:.1f} GiB active on {', '.join(paths)}. A load near the memory limit "
            "pages weights through swap and can freeze the box; with swap off the same "
            "overrun is a clean OOM kill. See docs/INSTALL.md")


def swap_row() -> tuple[str, str, str]:
    """`(status, name, detail)` for the local `swap` row. Never FAIL: swap on
    is a risk, not a broken install."""
    try:
        content = _read_proc_swaps()
    except Exception as exc:
        return (WARN, "swap", f"unobserved: /proc/swaps unreadable ({exc!r})")
    gib, paths = _parse_swap(content)
    if not paths:
        return (OK, "swap", "off")
    return (WARN, "swap", _swap_warn_detail(gib, paths))


def remote_swap_row(host_name: str, line: str) -> tuple[str, str, str]:
    """`(status, name, detail)` for one worker host's swap state, parsed from
    the `swap_kib=... swap_paths=...` line its per-host probe prints."""
    name = f"{host_name} swap"
    if not line:
        return (WARN, name, "unobserved: the swap probe did not answer")
    fields = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
    kib_field = fields.get("swap_kib", "")
    unknown = "so whether swap is on there is unknown"
    if kib_field == "unread":
        return (WARN, name, f"unobserved: /proc/swaps was unreadable on that host, {unknown}")
    if kib_field == "malformed":
        return (WARN, name, f"unobserved: /proc/swaps on that host held a size the probe "
                            f"could not read, {unknown}")
    if not kib_field.isdigit():
        return (WARN, name, f"unobserved: the swap probe printed a malformed line, {unknown}")
    kib = int(kib_field)
    paths_field = fields.get("swap_paths", "none")
    paths = [] if paths_field in ("none", "") else paths_field.split(",")
    if not paths or kib <= 0:
        return (OK, name, "off")
    return (WARN, name, _swap_warn_detail(kib / (1024 * 1024), paths))


def system_python_row(
    config: ClusterConfig, host: HostConfig,
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> tuple[str, str, str]:
    """`(status, name, detail)` for one host's system interpreter.

    The Worker generation and installation helpers run on ``SYSTEM_PYTHON``,
    not on the configured venv (see ``lifecycle_generation``), and need
    ``SYSTEM_PYTHON_MIN`` or newer. Doctor runs the probe through the caller's
    lifecycle runner. A transport loss reads as unobserved, never as FAIL: ssh
    exits 255 when the connection fails.
    """
    name = f"{host.name} system python"
    try:
        result = runner(config, host, SYSTEM_PYTHON_PROBE, timeout=SYSTEM_PYTHON_PROBE_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return (WARN, name, f"unobserved: the probe did not answer ({type(exc).__name__})")
    except Exception as exc:
        return (FAIL, name, f"probe failed: {exc!r}")
    # The interpreter prints its version last, after anything a login shell adds.
    printed = (result.stdout or "").strip().splitlines()
    match = _VERSION_LINE.fullmatch(printed[-1].strip()) if printed else None
    if result.returncode == 0:
        return (OK, name, f"{SYSTEM_PYTHON} is Python {match.group(0)}" if match
                else f"{SYSTEM_PYTHON} ran")
    if result.returncode == 255:
        return (WARN, name, "unobserved: the host transport exited 255")
    if match and tuple(int(part) for part in match.groups()) < SYSTEM_PYTHON_MIN:
        floor = ".".join(str(part) for part in SYSTEM_PYTHON_MIN)
        return (FAIL, name, f"{SYSTEM_PYTHON} is Python {match.group(0)}. The Worker lifecycle "
                            f"helpers need Python {floor} or newer; see docs/CLUSTER.md")
    tail = (result.stderr or result.stdout or "").strip().splitlines()
    reason = tail[-1] if tail else "no output"
    return (FAIL, name, f"{SYSTEM_PYTHON} exited {result.returncode}: {reason}. "
                        f"The Worker lifecycle helpers need {SYSTEM_PYTHON}; see docs/CLUSTER.md")


_LAST_BY_HAND = "Read it by hand: `last -Fx shutdown reboot`"
_GPU_APP_LINE = re.compile(r"\d+,[^,].*,.+")
_CO_RESIDENT = "co-resident GPU procs"
_POOL_UNKNOWN = "so who else shares the render pool is unknown"


_BOOT_RECORDS = 30
# The wtmp that logrotate moved aside when it started the current one (Ubuntu keeps one).
_ROTATED_WTMP = "/var/log/wtmp.1"


def _first_record_follows_a_crash(shown: int) -> bool:
    """Whether the oldest reboot `last` shows is the boot after one that logged no shutdown.

    Below a full window `last` shows the whole wtmp, so that reboot is its first record.
    logrotate starts a new wtmp while the box is up, and a clean end of that boot logs its
    shutdown there first; a reboot first means that boot ended without one. A wtmp with no
    predecessor starts at the install's first boot, whose reboot has no shutdown before it,
    and in a full window the oldest reboot's shutdown may lie past the window.
    """
    return shown < _BOOT_RECORDS and os.path.exists(_ROTATED_WTMP)


def boot_record_row() -> tuple[str, str, str]:
    """`(status, name, detail)` for unexpected shutdowns, from `last`'s boot records.

    The Spark power-delivery fault hard-resets the box and logs nothing; what
    it leaves is a reboot record with no shutdown record before it. Only a
    `last` that exits 0 is a reading: one that fails prints nothing or an
    error, and either would otherwise read as a clean history.
    """
    name = "unexpected shutdowns"
    try:
        result = subprocess.run(["last", f"-Fxn{_BOOT_RECORDS}", "shutdown", "reboot"],
                                capture_output=True, text=True, timeout=10)
    except Exception:
        return (WARN, name, "unobserved: the `last` boot-record probe did not complete, so "
                            f"the crash history is unknown. {_LAST_BY_HAND}")
    if result.returncode != 0:
        return (WARN, name, f"unobserved: `last` exited {result.returncode}, so the crash "
                            f"history is unknown. {_LAST_BY_HAND}")
    events = [line.split()[0] for line in (result.stdout or "").splitlines()
              if line.strip() and line.split()[0] in ("reboot", "shutdown")]
    # Newest first: every reboot should have a shutdown below it.
    crashes = sum(1 for i, event in enumerate(events) if event == "reboot"
                  and (i + 1 >= len(events) or events[i + 1] != "shutdown"))
    if events and events[-1] == "reboot" and not _first_record_follows_a_crash(len(events)):
        crashes -= 1
    if crashes > 0:
        return (WARN, name,
                f"{crashes} reboot(s) without a clean shutdown in the last {_BOOT_RECORDS} boot records. "
                "On a Spark this matches the power-delivery fault, a hard power-off that logs nothing. "
                "Doctor runs no load test, so it cannot tell if the GPU stayed stuck at a low clock; "
                "a stuck GPU needs a cold power cycle, not a reboot (TROUBLESHOOTING, PD-stuck state)")
    return (OK, name, "none in recent boot records")


def coresident_gpu_row() -> tuple[str, str, str]:
    """`(status, name, detail)` listing the other GPU processes on this box.

    On unified memory every other GPU process shares the render pool. The row
    only lists them. A query that exits non-zero, or prints a line that is not
    `pid, name, memory`, such as nvidia-smi's own failure text, observed nothing.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
    except Exception:
        return (WARN, _CO_RESIDENT, "unobserved: the `nvidia-smi` compute-app query did not "
                                    f"complete, {_POOL_UNKNOWN}")
    if result.returncode != 0:
        return (WARN, _CO_RESIDENT, f"unobserved: `nvidia-smi` exited {result.returncode}, "
                                    f"{_POOL_UNKNOWN}")
    procs = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if any(_GPU_APP_LINE.fullmatch(line.replace(", ", ",")) is None for line in procs):
        return (WARN, _CO_RESIDENT, "unobserved: `nvidia-smi` printed a line that names no "
                                    f"compute process, {_POOL_UNKNOWN}")
    if procs:
        return (OK, _CO_RESIDENT, f"{len(procs)}: " + "; ".join(p[:60] for p in procs[:4]))
    return (OK, _CO_RESIDENT, "none")


def gpu_busy() -> bool | None:
    """Return whether another GPU compute process is currently running.

    Use ``nvidia-smi --query-compute-apps``, as the co-resident GPU row does.
    Return ``None`` when the command is missing, times out or fails; a failed probe
    must not report the GPU as free.
    """
    import subprocess

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def run_kernel_probe(python_bin: str):
    """Run the kernel probe in a subprocess; tests monkeypatch this function."""
    import subprocess

    return subprocess.run([python_bin, "-c", KERNEL_PROBE_SOURCE],
                          capture_output=True, text=True, timeout=KERNEL_PROBE_TIMEOUT_S)


def sage_kernel_row(python_bin: str) -> tuple[str, str, str]:
    """`(status, name, detail)` for the `sageattention` row.

    Import state first (cheap, no CUDA tensor). Only when a CUDA device is
    present, the package imports, and no co-resident GPU process is running
    does this dispatch the bounded subprocess kernel probe; a live render
    reads a WARN-free skip instead of pausing behind it.
    """
    try:
        import torch
    except Exception as exc:
        return (WARN, SAGE_NAME, f"probe unavailable ({exc!r})")
    try:
        if not torch.cuda.is_available():
            return (OK, SAGE_NAME, "skipped: no CUDA device on this host")
    except Exception as exc:
        return (WARN, SAGE_NAME, f"probe unavailable ({exc!r})")

    try:
        import sageattention  # noqa: F401
    except Exception as exc:
        # Only the package itself missing reads as absent, as ComfyUI reads it at
        # launch. A build that fails to load (an undefined symbol after a torch
        # bump) or lacks one of its own parts is installed and broken.
        if isinstance(exc, ModuleNotFoundError) and exc.name == SAGE_NAME:
            return (OK, SAGE_NAME, "not installed (ComfyUI's default attention does not need it; "
                                   "--use-sage-attention and the SAGE_* kernels do)")
        return (FAIL, SAGE_NAME, f"installed but broken on this torch ({exc!r}); {_REBUILD_HINT}")

    busy = gpu_busy()
    if busy is None:
        return (WARN, SAGE_NAME,
                "installed; kernel probe NOT RUN (the co-resident GPU process "
                "check did not answer, so a kernel run here could disturb a "
                "live render)")
    if busy:
        return (OK, SAGE_NAME, "skipped: GPU busy")

    try:
        result = run_kernel_probe(python_bin)
    except Exception as exc:
        timed_out = type(exc).__name__ == "TimeoutExpired"
        reason = f"timed out after {KERNEL_PROBE_TIMEOUT_S:.0f}s" if timed_out else repr(exc)
        return (FAIL, SAGE_NAME, f"kernel probe failed: {reason} ({_REBUILD_HINT})")
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "no output").strip().splitlines()
        reason = tail[-1] if tail else "no output"
        return (FAIL, SAGE_NAME, f"kernel probe failed: {reason} ({_REBUILD_HINT})")
    return (OK, SAGE_NAME, "kernel ran (head_dim 128 and 64)")


def sage_fallback_row(log_path: str = DEFAULT_FALLBACK_LOG) -> tuple[str, str, str]:
    """`(status, name, detail)` counting real sage-to-torch fallbacks in the driver
    log on this box only; no other host's log is read. It counts the whole file, so
    it resets when the log rotates."""
    expanded = os.path.expanduser(log_path)
    try:
        # One line at a time: the log can grow for months between rotations.
        with open(expanded, errors="replace") as f:
            real = sum(1 for line in f
                       if _FALLBACK_ERROR_LINE in line and _FALLBACK_BENIGN not in line)
    except OSError:
        return (OK, FALLBACK_NAME,
                f"skipped: {log_path} is missing or unreadable, so this row cannot count fallbacks")
    if real:
        return (WARN, FALLBACK_NAME,
                f"{real} real fallback(s) in {log_path} (sampling ran on torch "
                "attention; the sweep records the kernel per cell)")
    return (OK, FALLBACK_NAME, f"0 real fallback(s) in {log_path}")


def python_headers_row() -> tuple[str, str, str]:
    """Python.h for this interpreter, which Sage and Triton compile against.

    Missing python3.x-dev headers make Sage and Triton JIT compilation fail;
    ComfyUI then runs slower torch attention without stopping. The folder is
    the one Triton compiles against: posix_prefix in place of Debian's
    posix_local, as ``int8_gemm_row`` and ``kernels/int8_gemm.py`` read it.
    """
    try:
        import sysconfig

        scheme = sysconfig.get_default_scheme()
        scheme = "posix_prefix" if scheme == "posix_local" else scheme
        header = os.path.join(sysconfig.get_paths(scheme=scheme)["include"], "Python.h")
        if os.path.exists(header):
            return (OK, "python dev headers", "Python.h present (triton JIT can compile)")
        return (FAIL, "python dev headers",
                "Python.h missing; triton and sage kernels fail to build on every call, "
                "and ComfyUI logs an error and runs torch attention instead (up to ~20x "
                "slower). Install the python3.x-dev package for this interpreter's version")
    except Exception as exc:
        return (WARN, "python dev headers", f"probe unavailable ({exc!r})")
