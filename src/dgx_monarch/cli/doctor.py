"""dgxm doctor: preflight checks of the driver, this box and every configured host, one row per check."""
from __future__ import annotations

import os
import shutil
import socket

from .. import TORCHMONARCH_PIN, fabric_rails, xfuser_build
from ..config import ClusterConfig
from ..restart_words import OTHERS_FIRST
from . import (
    actor_nccl_row,
    doctor_nccl,
    doctor_permissions,
    doctor_probes,
    driver_memory_row,
    fp8_matmul_row,
    int8_gemm_row,
    json_report,
    listener_generation,
    loopback_http,
    mesh_health_row,
    probe_certainty,
    sol_attn_row,
    stray_actors,
    transport_security_row,
    vae_decode_row,
    xfuser_row,
    yunchang_row,
)
from .advertised_address import hostname_row, unresolved_row
from .comfy_ports import driver_candidates, port_of, scan_gap
from .comfy_ports import find_comfy_ports as _find_comfy_ports
from .comfy_processes import argv_flag
from .comfy_processes import comfy_tree as _comfy_tree
from .comfy_processes import process_listens_on as _process_listens_on
from .comfy_processes import starting_comfy_processes as _starting_comfy_processes
from .comfy_processes import starting_frontend_verdicts as _starting_frontend_verdicts
from .doctor_nccl import normalize_proto as _normalize_nccl_proto
from .doctor_nccl import uses_ll as _uses_nccl_ll
from .doctor_worker_context import env_failure_row, worker_context, worker_source_rows
from .hwmon import board_hotspot_verdict
from .lifecycle import _pybin_shell, run_on_host
from .lifecycle_host import local_other_account
from .probe_certainty import probe_row as _row
from .update_pin_diagnostic import driver_pin_command
from .worker_health import passive_worker_health, worker_service_row

_OK, _WARN, _FAIL = probe_certainty.OK, probe_certainty.WARN, probe_certainty.FAIL


def _env_tokens(line: str) -> dict[str, str]:
    """Parse the remote probe's whitespace-separated ``key=value`` fields."""
    return {
        token.split("=", 1)[0]: token.split("=", 1)[1]
        for token in line.split()
        if "=" in token
    }


_transport_security_row = transport_security_row.doctor_row

# ComfyUI's own default for --front-end-version: the installed frontend package.
_PACKAGED_FRONTEND = "comfyanonymous/ComfyUI@latest"


def _parse_version(v: str):
    """Return a PEP 440 version key, or fall back to a numeric tuple.

    The fallback preserves numeric ordering, such as 1.48.0 after 1.45.20.
    """
    try:
        from packaging.version import parse as parse_pep440

        return parse_pep440(v)
    except Exception:
        return tuple(int(x) for x in str(v).split(".") if x.isdigit())


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _argv(system: dict) -> list[str]:
    argv = system.get("argv")
    return [str(a) for a in argv] if isinstance(argv, list) else []


def classify_frontend_skew(system: dict, resolve_latest=None) -> tuple[str, str]:
    """Frontend and backend compatibility verdict from a /system_stats payload.

    A served frontend newer than the backend blank-screens the ComfyUI canvas
    (vue-i18n compile error, no menu; docs/TROUBLESHOOTING.md #19) while every
    backend API the pack uses keeps answering 200, so no other row catches it.
    The served version comes from argv's `--front-end-version`. An `@latest`
    spec resolves through `resolve_latest(owner_repo)` to the newest downloaded
    copy under `web_custom_versions`. Without the flag, it comes from the
    installed `comfyui-frontend-package`. `--front-end-root` overrides both with
    a folder that names no version. Returns (status, detail); a non-OK detail
    says what to do. A field of another type reads as absent."""
    system = system if isinstance(system, dict) else {}
    required = _text(system.get("required_frontend_version"))
    argv = _argv(system)
    served = None
    source = "comfyui-frontend-package"
    moving_target = False
    spec = argv_flag(argv, "--front-end-version")
    if argv_flag(argv, "--front-end-root") is not None:
        source = "--front-end-root"
    elif spec is not None and spec != _PACKAGED_FRONTEND:
        owner_repo, _, tag = spec.rpartition("@")
        source = spec
        if tag == "latest":
            moving_target = True
            served = resolve_latest(owner_repo or spec) if resolve_latest else None
        elif tag and tag != "prerelease":  # which prerelease ComfyUI took is not in its reply
            served = tag
    else:
        packages = system.get("comfy_package_versions")
        for pkg in packages if isinstance(packages, list) else []:
            if isinstance(pkg, dict) and pkg.get("name") == "comfyui-frontend-package":
                served = _text(pkg.get("installed"))
                break
    if not required or not served:
        return (_WARN,
                f"could not determine {'required' if not required else 'served'} "
                f"frontend version (served source: {source}); if the canvas is "
                "blank, suspect frontend/backend skew (docs/TROUBLESHOOTING.md #19)")
    try:
        newer = _parse_version(served) > _parse_version(required)
        older = _parse_version(served) < _parse_version(required)
    except Exception:
        if served == required:
            newer = older = False
        else:
            return (_WARN,
                    f"serving frontend {served}, backend requires {required}, and "
                    "the versions cannot be compared on this host; if the canvas "
                    "is blank, treat this as skew (docs/TROUBLESHOOTING.md #19)")
    latest_note = (" Note: --front-end-version ...@latest re-downloads the newest "
                   "frontend at every launch, so the next frontend release can put it "
                   "ahead of the backend; pin an explicit version." if moving_target else "")
    if newer:
        return (_FAIL,
                f"serving frontend {served}, but this ComfyUI expects {required}. A "
                "frontend newer than the backend leaves the canvas blank (no menu, "
                "vue-i18n error). Fix it one of two ways: pin the launcher to "
                f"`--front-end-version Comfy-Org/ComfyUI_frontend@{required}`, or "
                "update ComfyUI (`git pull` in the checkout) so the backend targets "
                f"the newer frontend. Then relaunch.{latest_note}")
    if older:
        return (_WARN,
                f"serving frontend {served}, older than the backend's required "
                f"{required}; UI features may be missing. Fix: `pip install "
                f"comfyui-frontend-package=={required}` in ComfyUI's venv (or pin the "
                f"launcher flag to @{required}), then relaunch.{latest_note}")
    if moving_target:
        return (_WARN,
                f"frontend {served} matches the required {required} today, but the "
                f"launcher uses @latest.{latest_note}")
    return (_OK, f"served frontend {served} matches backend requirement ({source})")


def _resolve_latest_frontend(comfy_dir: str):
    """Resolver for `@latest` specs: ComfyUI downloads each version into
    web_custom_versions/<owner>_<repo>/<version>/. The newest-modified
    version directory is taken as the one the running instance serves."""

    def resolve(owner_repo: str):
        root = os.path.join(comfy_dir, "web_custom_versions",
                            owner_repo.replace("/", "_"))
        try:
            dirs = [(os.path.getmtime(os.path.join(root, d)), d)
                    for d in os.listdir(root)
                    if os.path.isdir(os.path.join(root, d))]
        except OSError:
            return None
        return max(dirs)[1] if dirs else None

    return resolve


def _frontend_skew_row() -> dict:
    """Probe every local ComfyUI of this account for frontend skew, so one healthy
    instance cannot mask a skewed one."""
    import json

    verdicts: list[tuple[str, str, str]] = []   # (status, host:port, detail)
    discovered = _find_comfy_ports()
    listening = {(port_of(address), pid) for address, pid in discovered.items()}
    starting = [(p, i) for p, i in _starting_comfy_processes() if (p, i) not in listening and _comfy_tree(i)]
    probed: dict[str, int | None] = {**{f"127.0.0.1:{p}": None for p, _ in starting},
                                     **{address: discovered[address] for address in driver_candidates(discovered)}}
    answered: set[int] = set()
    for candidate, pid in sorted(probed.items(), key=lambda item: (port_of(item[0]), item[0])):
        port = port_of(candidate)
        try:
            with loopback_http.urlopen(loopback_http.api_url(candidate, "/system_stats"), timeout=2) as r:
                payload = json.load(r)
        except Exception as exc:
            payload, error = None, type(exc).__name__
        else:
            error = "no system field"
        system = payload.get("system") if isinstance(payload, dict) else None
        if not system:
            # The folder rule decides only how a candidate with no reading reads: a
            # found process that runs from a ComfyUI checkout is unknown, never "none
            # found"; another `main.py --port` program, or a fixed port with no
            # process, stays out. A reply with a `system` field is read whatever it says.
            if pid is not None and _comfy_tree(pid):
                verdicts.append((_WARN, candidate, f"unobserved: ComfyUI (pid {pid}) on port {port} gave "
                                 f"no readable /system_stats reply within 2 s ({error}), so its served "
                                 "frontend is unknown; re-run doctor once it answers (docs/TROUBLESHOOTING.md #19)"))
            continue
        answered.add(port)
        if not isinstance(system, dict):
            verdicts.append((_WARN, candidate, "unobserved: /system_stats answered with a `system` "
                             "field doctor cannot read, so the served frontend is unknown; if the "
                             "canvas is blank, suspect frontend/backend skew (docs/TROUBLESHOOTING.md #19)"))
            continue
        argv0 = (_argv(system) or [""])[0]
        if not os.path.isabs(argv0):
            # `python main.py` from the checkout gives a relative argv[0]: only that
            # process's cwd tells which checkout. With no process seen, or a cwd that
            # may not be read, the folder is unknown, never doctor's own.
            try:
                import psutil

                argv0 = os.path.join(psutil.Process(pid).cwd(), argv0) if pid is not None and argv0 else ""
            except Exception:
                argv0 = ""
        status, detail = classify_frontend_skew(
            system, resolve_latest=_resolve_latest_frontend(os.path.dirname(argv0)) if argv0 else None)
        verdicts.append((status, candidate, detail))
    # A ComfyUI that has not opened its port yet is unobserved, never "none running". An answer on a port
    # where no process was seen to listen is its own: it is in a container, or it came up just now.
    seen = {port for port, pid in listening if pid is not None}
    verdicts.extend(_starting_frontend_verdicts(
        starting, answered, {c for _, c, _ in verdicts}, _WARN,
        listens_on=lambda pid, port: port not in seen or _process_listens_on(pid, port)))
    if not verdicts and (gap := scan_gap(discovered)):
        return _row(_WARN, "frontend/backend skew",
                    f"unobserved: {gap}, and no ComfyUI answered on port 8188 or 8191, so whether one "
                    "runs on another port is unknown")
    if not verdicts:
        return _row(_OK, "frontend/backend skew",
                    "no running ComfyUI found; start the driver and re-run "
                    "doctor to check the served frontend against the backend")
    rank = {_FAIL: 2, _WARN: 1, _OK: 0}
    worst = max(verdicts, key=lambda v: rank.get(v[0], 0))
    others = [f"{c}: {st}" for st, c, _ in verdicts if c != worst[1]]
    detail = f"{worst[1]}: {worst[2]}"
    if others:
        detail += f" (also probed {', '.join(others)})"
    return _row(worst[0], "frontend/backend skew", detail)


def _mesh_health_row() -> dict:
    """The driver's own mesh state over HTTP; no host probe can see it (`cli/mesh_health_row.py`)."""
    kind, detail = mesh_health_row.doctor_verdict(mesh_health_row.fetch_mesh_block())
    return _row({"fail": _FAIL, "warn": _WARN}.get(kind, _OK), "mesh health", detail)


def _failures(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["status"] == _FAIL]


def _reported_rows(config: ClusterConfig | None, as_json: bool) -> list[dict]:
    """Run every check once. Both modes read one set of rows; `--json` only redirects the prose."""
    rows = (json_report.quietly(lambda: _doctor_rows(config)) if as_json
            else _doctor_rows(config))
    if as_json:
        json_report.emit(json_report.doctor_payload(rows, len(_failures(rows))))
    return rows


def doctor_exit(config: ClusterConfig | None, as_json: bool = False) -> int:
    """The exit code the rows justify: `UNKNOWN_EXIT` when none is FAIL but a critical probe did not answer."""
    rows = _reported_rows(config, as_json)
    return probe_certainty.exit_code(rows, len(_failures(rows)))


def run_doctor(config: ClusterConfig | None, as_json: bool = False) -> bool:
    """Return True when no check failed and every critical probe answered, and False when a check failed.

    When none failed but a critical probe did not answer, `probe_certainty.Unanswered` names it: a caller that
    changes the cluster must neither go on as after a pass nor undo its work as after a failure.
    """
    rows = _reported_rows(config, as_json)
    if _failures(rows):
        return False
    if names := probe_certainty.unanswered(rows):
        raise probe_certainty.Unanswered(names)
    return True


def _doctor_rows(config: ClusterConfig | None) -> list[dict]:
    """Run checks in report order and print each result as it arrives."""
    rows: list[dict] = []
    permissions = doctor_permissions.config_permissions_row(config)
    rows.append(_row(permissions["status"], permissions["name"], permissions["detail"]))

    print("driver checks:")
    # The loopback-advertisement trap (docs/TROUBLESHOOTING.md #1), judged
    # against the loaded config: a client_bind on the fabric IP answers it.
    try:
        this_host = socket.gethostname()
        ok, text = hostname_row(this_host, socket.gethostbyname(this_host), config)
    except OSError as exc:
        ok, text = unresolved_row(config, exc)
    rows.append(_row(_OK if ok else _WARN, "hostname resolution", text))

    rows.append(_frontend_skew_row())

    try:
        from importlib.metadata import version

        installed = version("torchmonarch")
        status = _OK if installed == TORCHMONARCH_PIN else _FAIL
        rows.append(_row(status, "torchmonarch",
                         f"installed {installed}, pin {TORCHMONARCH_PIN}"
                         + ("" if installed == TORCHMONARCH_PIN else f"; {OTHERS_FIRST}, stop ComfyUI, then run `"
                            f"{driver_pin_command(TORCHMONARCH_PIN)}`. Change the pin only with a CHANGELOG entry and tests")))
    except Exception as exc:
        rows.append(_row(_FAIL, "torchmonarch", f"not importable: {exc!r}; run `{driver_pin_command(TORCHMONARCH_PIN)}`"))
    rows.append(_row(*xfuser_row.driver_row()))
    rows.append(_row(*yunchang_row.driver_row()))

    # A `pip install` in a venv other than ComfyUI's pulls PyPI's CPU-only torch
    # (aarch64 has no CUDA wheels there), and the first render fails far from
    # the cause.
    try:
        import torch

        if torch.cuda.is_available():
            rows.append(_row(_OK, "torch CUDA", f"{torch.__version__}, {torch.cuda.device_count()} device(s)"))
        else:
            rows.append(_row(_FAIL, "torch CUDA",
                             f"torch {torch.__version__} has no CUDA in this interpreter. If it is not "
                             "the venv that runs ComfyUI, run the install with ComfyUI's Python (docs/INSTALL.md)"))
    except Exception as exc:
        rows.append(_row(_FAIL, "torch CUDA", f"torch not importable: {exc!r}"))
    rows.append(_row(*actor_nccl_row.doctor_row(config)))

    # These rows check NCCL_PROTO in the driver env (inherited by local-mode procs) and the
    # fabric profile (applied inside cluster actor procs); the per-host loop below checks the
    # worker-host shell env. Loading cluster.toml refuses the key in any [fabric.*] table and
    # no shipped profile sets it, so only a ClusterConfig built in code reaches the fabric rows.
    proto = os.environ.get("NCCL_PROTO", "")
    normalized_proto = _normalize_nccl_proto(proto)
    if _uses_nccl_ll(proto):
        rows.append(_row(_FAIL, "NCCL_PROTO",
                         f"{normalized_proto} includes LL, the FSDP-killer; "
                         "unset it (docs/VALIDATION.md)"))
    else:
        rows.append(_row(_OK, "NCCL_PROTO", normalized_proto or "unset (correct default)"))
    if config is not None:
        fabric_proto = config.resolved_fabric_env().get("NCCL_PROTO", "")
        normalized_fabric_proto = _normalize_nccl_proto(fabric_proto)
        if _uses_nccl_ll(fabric_proto):
            rows.append(_row(_FAIL, "fabric NCCL_PROTO",
                             f"[fabric.{config.fabric_profile}] sets NCCL_PROTO={normalized_fabric_proto}, "
                             "which includes LL, the FSDP-killer. Worker setup refuses any "
                             "NCCL_PROTO in a fabric profile; remove it (docs/VALIDATION.md)"))
        elif fabric_proto:
            rows.append(_row(_WARN, "fabric NCCL_PROTO",
                             f"set to {normalized_fabric_proto!r} in the fabric profile, which worker setup refuses"))

    try:
        meminfo = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                meminfo[k] = int(v.strip().split()[0])
        avail_gib = meminfo.get("MemAvailable", 0) / 2**20
        total_gib = meminfo.get("MemTotal", 1) / 2**20
        # Linux counts shared memory inside Cached, and dropping the page cache frees none of it.
        shared_gib = meminfo.get("Shmem", 0) / 2**20
        cached_gib = max(0.0, meminfo.get("Cached", 0) / 2**20 - shared_gib)
        short = avail_gib < total_gib * 0.35
        if short and cached_gib > total_gib * 0.3:
            rows.append(_row(_WARN, "memory headroom",
                             f"{avail_gib:.0f}/{total_gib:.0f} GiB available; page cache holds {cached_gib:.0f} GiB. "
                             "On unified memory the page cache competes with GPU allocations, so drop the "
                             "page cache before a large load: `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`"))
        elif short and shared_gib > total_gib * 0.3:
            rows.append(_row(_WARN, "memory headroom",
                             f"{avail_gib:.0f}/{total_gib:.0f} GiB available; shared memory holds {shared_gib:.0f} GiB, "
                             "as the weights of a model a Worker keeps loaded under slab_weights do. Dropping the page "
                             "cache frees none of it; unload that model before another large load"))
        else:
            rows.append(_row(_OK, "memory headroom", f"{avail_gib:.0f}/{total_gib:.0f} GiB available"))
    except Exception as exc:
        rows.append(_row(_WARN, "memory headroom", repr(exc)))
    # Which free-memory reading the ComfyUI running on this box has. A driver exists in local
    # mode too, so this stays above the early return below.
    rows.append(_row(*driver_memory_row.doctor_row()))

    ib_dir = "/sys/class/infiniband"
    if os.path.isdir(ib_dir):
        rows.append(_row(_OK, "rdma rails", ", ".join(sorted(os.listdir(ib_dir))) or "none"))
    else:
        rows.append(_row(_OK, "rdma rails", "no ibverbs devices (TCP fallback applies)"))
    if config is not None:
        from ..config import fixup_fabric_ifaces

        _, rail_note = fixup_fabric_ifaces(config.resolved_fabric_env())
        if rail_note:
            rows.append(_row(_WARN, "fabric ifaces",
                             rail_note + "; each worker repeats this check at setup. To pin the interface "
                             f"instead, name one that is up on every host in [fabric.{config.fabric_profile}]"))
        elif config.resolved_fabric_env().get("NCCL_SOCKET_IFNAME"):
            rows.append(_row(_OK, "fabric ifaces",
                             f"{config.resolved_fabric_env()['NCCL_SOCKET_IFNAME']} is up on this host"))

    rows.append(_transport_security_row(config))

    # These rows must run in local mode too, so they stay above the early return
    # below: a bad safetensors build, a stale Sage ABI or a missing Python.h
    # otherwise shows only at the first render.
    print("local health checks:")
    rows.extend(_spark_health_rows(config))

    if config is None or not config.hosts:
        print("cluster checks: skipped (no cluster.toml; local mode needs none)")
        print(f"doctor: {len(rows)} checks, {len(_failures(rows))} failures")
        return rows

    print(f"cluster checks ({config.source}):")
    if not config.client_bind:
        rows.append(_row(_FAIL, "client_bind", "missing; attach refuses without it, since the driver may advertise "
                         "loopback, which ends in MESH_ATTACH_CONFIG_TIMEOUT. Set it to tcp://<driver fabric IP>:0"))
    else:
        rows.append(_row(_OK, "client_bind", config.client_bind))

    if shutil.which("rsync") is None:
        rows.append(_row(_FAIL, "rsync", "not installed; `dgxm up` cannot push the package (sync is on by default)"))

    # Driver-side failure state can block the next render even when all
    # Worker service checks pass.
    rows.extend((_mesh_health_row(), _row(*vae_decode_row.doctor_row(config))))

    driver_torch = ""
    try:
        import torch

        driver_torch = torch.__version__
    except Exception:
        pass

    remote_torch: dict[str, str] = {}
    remote_xfuser: dict[str, str] = {}
    sol_install: dict[str, dict[str, str]] = {}
    int8_gemm: dict[str, dict[str, str]] = {}  # empty, so unobserved, until a host's probe answers
    nccl_libs: dict[str, dict[str, str]] = {}
    other_account = local_other_account(config)  # its Worker rows would read this account's
    if other_account is not None:
        rows.append(_row(probe_certainty.FAIL, "Worker host account", other_account, "", False))
    for host in config.hosts:
        health = passive_worker_health(config, host, runner=run_on_host)
        rows.append(_row(*worker_service_row(host.name, host.address, health)))
        rows.append(_row(*doctor_probes.system_python_row(config, host, run_on_host)))

        # One heredoc carries the remote probes that run under the Worker venv. Add a
        # probe as a new print line: each consumer below selects its own line by prefix.
        comfy_dir = host.comfy_dir or config.comfy_dir or "~/ComfyUI"
        wanted_iface = config.resolved_fabric_env().get("NCCL_SOCKET_IFNAME", "")  # NCCL's selector
        script = f"""
{_pybin_shell(config.python_bin)}
{worker_context(config, host)}
"$PYBIN" - <<'EOF'
import glob, importlib.metadata as md, os
comfy_dir = {comfy_dir!r}
try:
    tm = md.version("torchmonarch")
except Exception:
    tm = "MISSING"
try:
    import torch
    tv = torch.__version__
except Exception:
    tv = "MISSING"
proto = ",".join(p.strip().upper() for p in os.environ.get("NCCL_PROTO", "").split(",") if p.strip())
print(f"torchmonarch={{tm}} torch={{tv}} comfy={{os.path.isdir(os.path.expanduser(comfy_dir))}} nccl_proto={{proto or 'unset'}}")
{fabric_rails.probe_source(wanted_iface)}
active = 0
for state_path in glob.glob("/sys/class/infiniband/*/ports/*/state"):
    try:
        active += int("ACTIVE" in open(state_path).read())
    except OSError:
        active = "unread"
        break
print(f"fabric_iface={{iface}} rdma_active={{active}}")
{sol_attn_row.PROBE_SOURCE}
{int8_gemm_row.PROBE_SOURCE}
{doctor_nccl.PROBE_SOURCE}
{xfuser_row.PROBE_SOURCE}
{yunchang_row.PROBE_SOURCE}
{doctor_probes.SWAP_PROBE_SOURCE}
{listener_generation.probe_source(host.address)}
{stray_actors.PROBE_SOURCE}
EOF
"""
        sol_install[host.name] = {}  # Unknown until this host's probe answers.
        try:
            result = run_on_host(config, host, script, timeout=60)
            if result.returncode != 0:
                rows.append(_row(*env_failure_row(host.name, result), critical=True))
                # Report unknown listener generation even when the host check fails.
                rows.append(_row(*listener_generation.unobserved_row(
                    host.name, f"remote check exited {result.returncode}")))
                continue
            lines = result.stdout.strip().splitlines()
            line = next((line for line in lines if line.startswith("torchmonarch=")), "no output")
            env_fields = _env_tokens(line)
            remote_monarch = env_fields.get("torchmonarch")
            bad = (
                remote_monarch in (None, "MISSING")
                or env_fields.get("torch") in (None, "MISSING")
                or env_fields.get("comfy") != "True"
            )
            version_mismatch = remote_monarch != TORCHMONARCH_PIN
            status = _FAIL if bad or version_mismatch else _OK
            detail = line + (
                "; version skew vs driver pin" if version_mismatch and not bad else "")
            rows.append(_row(status, f"{host.name} env", detail))
            fabric_line = next((line for line in lines if line.startswith("fabric_iface=")), "")
            fields = dict(token.split("=", 1) for token in fabric_line.split() if "=" in token)
            iface_state = fields.get("fabric_iface", "unknown")
            try:
                active_rails = int(fields.get("rdma_active", "0"))
            except ValueError:
                active_rails = 0
            rdma_expected = config.fabric_profile != "single-node"
            if "unread" in (iface_state, fields.get("rdma_active")):
                rows.append(_row(_WARN, f"{host.name} fabric",
                                 "unobserved: that host could not read its interface or RDMA port "
                                 "state in sysfs, so its fabric state is unknown"))
            elif iface_state in ("absent", "down", "unknown"):
                fabric_status = _WARN if active_rails else (_FAIL if rdma_expected else _WARN)
                fabric_detail = (
                    f"configured socket interface is {iface_state}; {active_rails} ACTIVE RDMA rail(s) "
                    + ("let the worker rewrite its fabric env at setup" if active_rails else "detected")
                )
                rows.append(_row(fabric_status, f"{host.name} fabric", fabric_detail))
            elif rdma_expected and active_rails == 0:
                rows.append(_row(_FAIL, f"{host.name} fabric",
                                 f"interface state {iface_state}; no ACTIVE RDMA rails"))
            else:
                rows.append(_row(_OK, f"{host.name} fabric",
                                 f"interface {iface_state}; {active_rails} ACTIVE RDMA rail(s)"))
            if env_fields.get("torch") not in (None, "MISSING"):
                remote_torch[host.name] = env_fields["torch"]
            remote_xfuser[host.name] = xfuser_row.select(lines)
            rows.append(_row(*xfuser_row.host_row(host.name, remote_xfuser[host.name],
                                                   config.python_bin)))
            rows.append(_row(*yunchang_row.host_row(host.name, lines, config.python_bin)))
            sol_line = next((ln for ln in lines if ln.startswith(sol_attn_row.LINE_PREFIX)), "")
            sol_install[host.name] = _env_tokens(sol_line) if sol_line else {}
            int8_gemm[host.name] = int8_gemm_row.select(lines)
            nccl_libs[host.name] = doctor_nccl.fields(lines)
            swap_line = next((ln for ln in lines if ln.startswith(doctor_probes.SWAP_LINE_PREFIX)), "")
            rows.append(_row(*doctor_probes.remote_swap_row(host.name, swap_line)))
            rows.extend(_row(*row) for row in worker_source_rows(host.name, lines))
            rows.append(_row(*listener_generation.doctor_row(
                host.name, listener_generation.select(lines))))
            rows.extend(_row(*row) for row in stray_actors.host_rows(host.name, lines))
            remote_proto = env_fields.get("nccl_proto", "")
            if _uses_nccl_ll(remote_proto):
                rows.append(_row(_FAIL, f"{host.name} NCCL_PROTO",
                                 f"{remote_proto} includes LL in the worker host shell env. The worker "
                                 "loop drops NCCL_PROTO before it starts actors, but other NCCL jobs started from "
                                 "that shell inherit it, and LL is the FSDP-killer: unset it (docs/VALIDATION.md)"))
        except Exception as exc:
            blind, reason = probe_certainty.blind_row(_FAIL, exc)
            rows.append(_row(blind, f"{host.name} env", f"ssh failed: {exc!r}",
                             reason, critical=True))
            rows.append(_row(*listener_generation.unobserved_row(
                host.name, f"ssh failed: {type(exc).__name__}")))

    # torch versions must match across hosts and the driver (docs/DESIGN.md
    # sections 6.1 and 6.3).
    versions = {v for v in remote_torch.values() if v and v != "MISSING"}
    if driver_torch:
        versions.add(driver_torch)
    if len(versions) > 1:
        detail = ", ".join(
            f"{name}={ver}" for name, ver in [("driver", driver_torch), *sorted(remote_torch.items())] if ver)
        rows.append(_row(_FAIL, "torch version match", f"skew across hosts: {detail}"))
    elif remote_torch:
        rows.append(_row(_OK, "torch version match", next(iter(versions), "unknown")))
    xfuser_match = xfuser_row.match_row(xfuser_build.installed_version(), remote_xfuser)
    if xfuser_match is not None:
        rows.append(_row(*xfuser_match))

    rows.append(_row(*doctor_nccl.doctor_row(nccl_libs, [host.name for host in config.hosts])))

    # Sol-attn requires sequence parallelism. The early return above excludes
    # configless, single-rank runs from this mesh-wide installation check.
    rows.append(_row(*sol_attn_row.doctor_row(sol_install)))
    # The sol probe's `cap=` field is each host's GPU compute capability.
    rows.append(_row(*fp8_matmul_row.doctor_row(
        config, {host: fields.get("cap", "unknown") for host, fields in sol_install.items()})))
    # One INT8 GEMM row per host: what that Worker venv's actors can run. Never FAIL.
    rows.extend(_row(*row) for row in int8_gemm_row.host_rows(config, int8_gemm))

    print(f"doctor: {len(rows)} checks, {len(_failures(rows))} failures")
    return rows


def _spark_health_rows(config: ClusterConfig | None) -> list[dict]:
    """Rows this box can check on itself. docs/TROUBLESHOOTING.md, "The Spark failure catalog",
    describes the GB10 failure modes among them."""
    import sys

    from .. import fabric_rails

    rows: list[dict] = []
    multi_host = bool(config and len(config.hosts) > 1)
    rdma_expected = bool(multi_host and config and config.fabric_profile != "single-node")

    # Unexpected shutdowns: reboot records with no clean shutdown before them.
    rows.append(_row(*doctor_probes.boot_record_row()))

    # Check safe_open's backend parameter: 0.8.0rc0 passes a simple version
    # check but lacks it, causing TypeError on model load.
    try:
        import inspect

        import safetensors

        has_backend = "backend" in inspect.signature(safetensors.safe_open).parameters
        if has_backend:
            rows.append(_row(_OK, "safetensors pread",
                             f"{safetensors.__version__}: safe_open has the backend param"))
        else:
            rows.append(_row(_FAIL, "safetensors pread",
                             f"{safetensors.__version__} has no safe_open backend param "
                             "(older than 0.8.0 or a pre-release), so loads stay on mmap or crash. Install "
                             "the final release: pip install 'safetensors>=0.8.0' (not an rc)"))
    except Exception as exc:
        rows.append(_row(_WARN, "safetensors pread", f"probe failed: {exc!r}"))

    # SageAttention import state and, on an idle GPU, a bounded kernel probe
    # that catches a stale-ABI or shadowed build (docs/TROUBLESHOOTING.md #89).
    rows.append(_row(*doctor_probes.sage_kernel_row(sys.executable)))

    # Sage-to-torch fallbacks counted from the driver log: whether sage ran,
    # not only whether it was selected.
    rows.append(_row(*doctor_probes.sage_fallback_row()))

    # Unified memory is the box's only memory, so an active swap device pages
    # weights under a near-limit overrun instead of a clean OOM kill
    # (docs/INSTALL.md). The row warns and never fails (`swap_row`).
    rows.append(_row(*doctor_probes.swap_row()))

    # RDMA rail link state, multi-host only, graded against the rails the profile
    # names. A rail that negotiated down stays down until a reboot (a CX7 firmware
    # link-training bug), so do not spend time on driver restarts.
    if rdma_expected and config is not None:
        rows.append(_row(*fabric_rails.grade_rdma_rails(
            config.fabric_profile, config.resolved_fabric_env())))

    # NCCL_P2P_DISABLE breaks cross-Spark NCCL over ConnectX; require it unset
    # for multi-host operation.
    p2p = os.environ.get("NCCL_P2P_DISABLE")
    if p2p and multi_host:
        rows.append(_row(_FAIL, "NCCL_P2P_DISABLE",
                         f"set to {p2p!r}; unset it before any cross-Spark NCCL work"))
    elif p2p:
        rows.append(_row(_WARN, "NCCL_P2P_DISABLE",
                         f"set to {p2p!r}; fine on one box, but unset it before pairing Sparks"))
    else:
        rows.append(_row(_OK, "NCCL_P2P_DISABLE", "unset (correct)"))

    # Report the power-load probe as not run. Synthetic matmul could contend
    # with or OOM a render and cannot validate cluster setup.
    try:
        import torch

        if torch.cuda.is_available():
            rows.append(_row(
                _WARN,
                "GPU clock under load",
                "synthetic CUDA load NOT RUN: doctor stays passive and gives no PD-state verdict",
            ))
        else:
            rows.append(_row(
                _OK,
                "GPU clock under load",
                "skipped: no CUDA device on this host",
            ))
    except Exception:
        rows.append(_row(_WARN, "GPU clock under load",
                         "unobserved: the torch CUDA probe did not complete, so this row "
                         "cannot say whether the box has a usable CUDA device"))

    # Without python3.x-dev headers Sage/Triton JIT builds fail and the INT8 GEMM kernel runs CUTLASS.
    rows.append(_row(*doctor_probes.python_headers_row()))
    rows.append(_row(*int8_gemm_row.local_row_for(config)))
    if config is None or not config.hosts:  # with hosts, it reads their GPUs after the host loop
        rows.append(_row(*fp8_matmul_row.doctor_row(config)))

    # The Spark fan curve tracks CPU load, so the community-identified 'temp6'
    # board sensor can sit at 90 C+ without a ramp. `hwmon.py` reads the
    # kernel's hwmon tree, so the check needs no package.
    try:
        hazard, detail = board_hotspot_verdict()
        rows.append(_row(_WARN if hazard else _OK, "board hotspots", detail))
    except Exception as exc:
        rows.append(_row(_WARN, "board hotspots", f"probe unavailable ({exc!r})"))

    # On unified memory every other GPU process shares the render pool.
    rows.append(_row(*doctor_probes.coresident_gpu_row()))

    # A worker actor that outlived its client holds its retained pool until it
    # exits: render pool nobody can reclaim on unified memory
    # (docs/TROUBLESHOOTING.md #51). A process counts from 4 GiB resident
    # (`actor_reaper.FAT_ANON_GIB`). WARN, not FAIL, because a sweep clears it.
    try:
        from . import actor_reaper

        report = actor_reaper.orphan_report()
        if report.orphans:
            named = "; ".join(f"pid {p.pid} {p.rss_gib:.1f} GiB resident ({p.gib:.1f} pooled) "
                              f"{p.signal_text}, {p.dwell_text}" for p in report.orphans[:4])
            rows.append(_row(
                _WARN, "orphaned actor procs",
                f"{len(report.orphans)} monarch actor process(es) hold "
                f"{sum(p.rss_gib for p in report.orphans):.1f} GiB with no live owner ({named}). "
                "That memory returns to the OS only when the process exits. This row sees only "
                "the box doctor runs on. Fix: `dgxm reap` sweeps every host in cluster.toml and "
                "this box, and leaves an actor with a live owner alone. Of a process that survives it "
                "the sweep says whether it is still ending or stuck in the kernel; for a stuck one capture "
                "its pid and the worker journal (TROUBLESHOOTING #51)"))
        else:
            rows.append(_row(_OK, "orphaned actor procs",
                             f"none ({report.tracked} tracked, {report.attached} attached)"))
    except Exception:
        rows.append(_row(_WARN, "orphaned actor procs",
                         "unobserved: the orphan scan did not complete, so any pool held by an "
                         "actor with no live owner is unknown. Run `dgxm reap` to sweep any that exist"))
    try:  # a failed bring-up's late spawn under a live loop, which no sweep classes as an orphan
        rows.extend(_row(*row) for row in stray_actors.local_rows())
    except Exception:
        pass  # the orphan row above already says when the scan cannot run

    return rows
