"""Worker-loop lifecycle: up/down/status/restart and systemd installation."""

from __future__ import annotations

import ipaddress
import shlex
import socket
import subprocess
import time
from pathlib import Path

from ..config import ClusterConfig, HostConfig, tcp_endpoint
from ..log import get_logger
from . import actor_sweep
from .lifecycle_host import (
    LifecycleResult,
    owned_listener_probe_shell,
    refuse_local_other_account,
    start_preflight,
    sync_outcome,
    sync_verdict,
)
from .lifecycle_host import combine_result as _combine_result
from .lifecycle_host import is_local as _is_local
from .lifecycle_host import terminal_marker_result as _terminal_marker_result
from .lifecycle_host import validate_stop_arguments as _validate_stop_arguments
from .lifecycle_host import validated_ssh_identity as _validated_ssh_identity
from .lifecycle_lock import locked_rsync_path, locked_script
from .lifecycle_managed import prepare_source_sync, restart_preflight, start_check_refusal, start_failure_detail
from .lifecycle_managed import stop_failure_notes as _stop_failure_notes
from .lifecycle_scripts import (
    START_ENDED_EARLY,
    STOP_BEGAN,
    STOP_RUN_TIMEOUT_S,
    build_start_script,
    build_stop_script,
    start_run_timeout_s,
)
from .lifecycle_scripts import worker_loop_args as _loop_args
from .lifecycle_systemd import MANAGED_SRC_REL as _MANAGED_SRC_REL
from .lifecycle_systemd import (
    MANAGER_VIEW_UNKNOWN,
    MANAGER_VIEW_UNKNOWN_DETAIL,
    UNIT_OWNERSHIP_MARKER,
    UNIT_REFUSALS,
)
from .lifecycle_systemd import UNIT_NAME as _UNIT_NAME
from .lifecycle_systemd import package_src_dir as _pkg_src_dir
from .lifecycle_systemd import refused_stop_detail as _refused_stop_detail
from .lifecycle_systemd import systemd_worker_unit as _systemd_worker_unit  # noqa: F401 (kept name)
from .lifecycle_systemd import unit_ownership_probe as _unit_ownership_probe  # noqa: F401 (kept name)
from .lifecycle_systemd import unit_publish_script as _unit_publish_script  # noqa: F401 (kept name)
from .lifecycle_systemd import unit_refusal as _unit_refusal
from .lifecycle_units import install_systemd as install_systemd
from .lifecycle_units import uninstall_systemd as uninstall_systemd
from .lifecycle_units import units_are_removable as units_are_removable
from .loop_lookup import LOOKUP_UNKNOWN, LOOKUP_UNKNOWN_DETAIL, loop_notes
from .worker_health import loop_regex as _loop_regex
from .worker_health import passive_worker_health

log = get_logger(__name__)
_listener_probe_shell = owned_listener_probe_shell

_LOG_PATH = "$HOME/.local/state/dgx-monarch/worker-loop.log"
_UNIT_OWNERSHIP_MARKER = UNIT_OWNERSHIP_MARKER

def _ssh_base(config: ClusterConfig, host: HostConfig) -> list[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "LogLevel=ERROR"]
    if config.ssh_key:
        cmd += ["-i", str(Path(config.ssh_key).expanduser())]
    name, user = _validated_ssh_identity(host)
    target = f"{user}@{name}" if user else name
    return [*cmd, "--", target]


def _rsync_target(host: HostConfig) -> str:
    """Rsync's remote-shell syntax needs brackets around literal IPv6 hosts."""
    name, user = _validated_ssh_identity(host)
    try:
        if ipaddress.ip_address(name).version == 6:
            name = f"[{name}]"
    except ValueError:
        pass
    return f"{user}@{name}" if user else name


def _rsync_remote_shell(config: ClusterConfig, host: HostConfig) -> str:
    """Rsync adds the login options and host itself; drop the trailing `--` and target."""
    return shlex.join(_ssh_base(config, host)[:-2])


def run_on_host(
    config: ClusterConfig, host: HostConfig, script: str, timeout: int = 60,
    *, require_known_locality: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a stdin-delivered shell script locally or through SSH."""
    locality = _is_local(host)
    if locality is None and require_known_locality:
        raise OSError("Worker host locality is unknown")
    if locality:
        return subprocess.run(["bash", "-s"], input=script, capture_output=True, text=True, timeout=timeout)
    return subprocess.run(
        [*_ssh_base(config, host), "bash", "-s"],
        input=script,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _pybin_shell(python_bin: str) -> str:
    return (
        f"PYBIN={shlex.quote(python_bin)}\n"
        'case "$PYBIN" in "~/"*) PYBIN="$HOME/${PYBIN#\\~/}";; "~") PYBIN="$HOME";; esac'
    )


def sync_package(config: ClusterConfig, host: HostConfig) -> LifecycleResult:
    """Sync the package; return None if transport loss leaves the outcome unknown."""
    _validated_ssh_identity(host)  # the refusal needs no lookup, so it comes first
    locality = _is_local(host)
    if locality is None:
        return None
    try:
        needed, prepared = prepare_source_sync(config, host, locality, run_on_host)
        if not needed or prepared is not True:
            return prepared
    except (OSError, subprocess.TimeoutExpired) as exc:
        return sync_outcome(exc, host.name, "mkdir/probe", log)
    src = _pkg_src_dir()
    ssh_cmd = _rsync_remote_shell(config, host)
    target = _rsync_target(host)
    dest = f"{target}:~/{_MANAGED_SRC_REL}/"
    try:
        result = subprocess.run(
            [
                "rsync",
                "-a",
                "--delete",
                "--delete-excluded",
                "--exclude=__pycache__/",
                "--exclude=*.pyc",
                "--exclude=*.pyo",
                "--include=/dgx_monarch/",
                "--include=/dgx_monarch/***",
                "--exclude=*",
                "-e",
                ssh_cmd,
                "--rsync-path",
                locked_rsync_path(config.python_bin, _MANAGED_SRC_REL),
                "--",
                f"{src}/",
                dest,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return sync_outcome(exc, host.name, "rsync", log)
    if result.returncode != 0:
        log.warning("rsync to %s failed: %s", host.name, result.stderr.strip())
        return None if result.returncode == 255 else False
    return True


def up(
    config: ClusterConfig, sync: bool = True, *, generation: str | None = None,
    only: frozenset[str] | None = None,
) -> LifecycleResult:
    """Start or restart every worker loop, including loops already running.

    A loop can still have a live process after a failed attach makes it unusable.
    ``only`` names the addresses to start, for a restart whose stop finished on
    some hosts alone; the others keep the config's own policy untouched.
    """
    if not start_preflight(config, generation):
        return False
    ok: LifecycleResult = True
    limit_s = start_run_timeout_s(generation)
    for host in config.hosts:
        if only is not None and host.address not in only:
            continue
        # The start's own checks run before the copy, so a host whose start
        # will refuse never gets the new package under its running Worker.
        refused = start_check_refusal(config, host, run_on_host, stopping=False) if sync else None
        if refused is not None:
            ok = _combine_result(ok, refused[0])
            print(f"  {refused[1]}")
            print(f"    {host.name}: nothing was copied, stopped or started there")
            continue
        synced = sync_package(config, host) if sync else True
        if synced is not True:
            ok = _combine_result(ok, synced)
            print(f"  {host.name}: {sync_verdict(synced, 'not started')}")
            continue
        pattern = _loop_regex(host)
        pythonpath = shlex.quote(str(_pkg_src_dir())) if _is_local(host) else f'"$HOME/{_MANAGED_SRC_REL}"'
        script = build_start_script(
            config,
            host,
            pattern=pattern,
            pythonpath=pythonpath,
            generation=generation,
            unit_name=_UNIT_NAME,
            log_path=_LOG_PATH,
            pybin_shell=_pybin_shell(config.python_bin),
            loop_args=_loop_args(host, config),
        )
        print(f"  {host.name}: starting the Worker (can take up to {limit_s} s)", flush=True)
        try:
            result = run_on_host(config, host, locked_script(config.python_bin, script), timeout=limit_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok = _combine_result(ok, None)
            print(f"  {host.name}: UNKNOWN (" + ("lifecycle transport unavailable)" if isinstance(exc, OSError) else
                  f"the start did not answer within {limit_s} s; it may have started the Worker)"))
            continue
        if result.returncode == 255:
            ok = _combine_result(ok, None)
            print(f"  {host.name}: UNKNOWN (lifecycle transport exited 255)")
            continue
        if LOOKUP_UNKNOWN in result.stdout.splitlines():
            ok = _combine_result(ok, None)
            print(f"  {host.name}: UNKNOWN ({LOOKUP_UNKNOWN_DETAIL})")
            continue
        if MANAGER_VIEW_UNKNOWN in result.stdout.splitlines():
            ok = _combine_result(ok, None)
            print(f"  {host.name}: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})")
            continue
        if _unit_refused(result.stdout):
            ok = _combine_result(ok, False)
            # The start's checks run before it changes anything, so this is what it did.
            print(f"  {host.name}: FAILED {_unit_refusal(result.stdout)}; this start stopped and started nothing there")
            continue
        started = _terminal_marker_result(
            result.stdout,
            ("STARTED_SYSTEMD", "STARTED_NOHUP"),
            (*START_ENDED_EARLY, "FAILED_SYSTEMD", "FAILED_NOHUP", "FAILED_GENERATION_RECORD"),
        )
        if started is None:
            ok = _combine_result(ok, None)
            print(f"  {host.name}: UNKNOWN (no terminal lifecycle marker)")
            continue
        lines = result.stdout.splitlines()
        by_unit = {"STARTED_SYSTEMD", "FAILED_SYSTEMD", "FAILED_STRAY_ACTIVE"}
        mode = "nohup" if by_unit.isdisjoint(lines) else "systemd"
        # A start that ended before its sweep has no sweep to report as failed.
        sweep_ok = set(START_ENDED_EARLY).isdisjoint(lines) and actor_sweep.report_result(host, result)
        host_ok = started and sweep_ok
        ok = _combine_result(ok, host_ok)
        verdict = "up" if host_ok else (
            "FAILED (actor sweep unsettled)" if started else "FAILED"
        )
        print(f"  {host.name}: {verdict} ({host.address}, {mode})")
        if not started:
            print(start_failure_detail(host.name, result))
        for note in loop_notes(result.stdout):
            print(f"    {host.name}: {note}")
    return ok


def _unit_refused(stdout: str) -> bool:
    """A host script refused a Worker unit it could not show dgx-monarch wrote, or its overrides."""
    return any(line.startswith(UNIT_REFUSALS) for line in stdout.splitlines())


def down(config: ClusterConfig, *, stopped: list[HostConfig] | None = None,
         not_idle: dict[str, str] | None = None) -> LifecycleResult:
    return _down(config, required_generation=None, stopped=stopped, not_idle=not_idle)


def down_if_generation(config: ClusterConfig, generation: str) -> LifecycleResult:
    """Stop only Workers whose recorded generation still matches this update."""
    return _down(config, required_generation=generation)


def _down(
    config: ClusterConfig, *, required_generation: str | None,
    stopped: list[HostConfig] | None = None, not_idle: dict[str, str] | None = None,
) -> LifecycleResult:
    """Stop every host's Worker; ``stopped`` collects the hosts whose stop began changing them.

    With ``not_idle`` (the driver's own restart) a host with a live actor
    refuses and is named there, and no later host is stopped. A stop that ends
    in any other way goes on: a later host may be the one whose Worker is dead.
    """
    _validate_stop_arguments(config.hosts, required_generation)
    if refuse_local_other_account(config):
        return False
    ok: LifecycleResult = True
    for host in config.hosts:
        ok = _combine_result(ok, _stop_host(config, host, required_generation, stopped, not_idle))
        if not_idle:
            break
    return ok


def _stop_host(
    config: ClusterConfig, host: HostConfig, required_generation: str | None,
    stopped: list[HostConfig] | None, not_idle: dict[str, str] | None = None,
) -> LifecycleResult:
    """Stop one host's Worker and print its line; True only when its stop and sweep finished."""
    # A hung Worker holds this host for the whole bound, and the hosts stop
    # one after the other: say so before the wait, not after it.
    print(f"  {host.name}: stopping the Worker (can take up to {STOP_RUN_TIMEOUT_S} s)", flush=True)
    try:
        script = build_stop_script(
            config,
            host,
            pattern=_loop_regex(host),
            required_generation=required_generation,
            unit_name=_UNIT_NAME,
            idle_only=not_idle is not None,
        )
        result = run_on_host(
            config,
            host,
            locked_script(config.python_bin, script, generation_fence=True),
            timeout=STOP_RUN_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        # The run outlasted every unit's stop timeout and the sweep. What it
        # printed before then says whether the stop began; with nothing read,
        # it may have, and a restart starts the host again.
        partial = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else exc.stdout
        began = partial is None or STOP_BEGAN in partial.splitlines()
        if stopped is not None and began:
            stopped.append(host)
        print(f"  {host.name}: UNKNOWN (the stop did not answer within {STOP_RUN_TIMEOUT_S} s"
              + ("; it may have stopped the Worker)" if began else "; it had changed nothing)"))
        return None
    except OSError:
        print(f"  {host.name}: UNKNOWN (lifecycle transport unavailable)")
        return None
    lines = result.stdout.splitlines()
    old_loop_left = not {"FAILED_NOHUP_ACTIVE", "FAILED_STRAY_ACTIVE"}.isdisjoint(lines)
    if stopped is not None and STOP_BEGAN in lines and not old_loop_left:
        # The stop changed this host, whatever its end, a lost transport
        # (exit 255) included: a restart starts it again. An old loop that did
        # not end still holds its port, so a start would only wait once more.
        stopped.append(host)
    unknown = (
        "lifecycle transport exited 255" if result.returncode == 255
        else "worker generation fence unavailable" if "UNKNOWN_GENERATION_FENCE" in lines
        else "worker generation changed" if "REFUSED_GENERATION" in lines
        else LOOKUP_UNKNOWN_DETAIL if LOOKUP_UNKNOWN in lines
        else MANAGER_VIEW_UNKNOWN_DETAIL if MANAGER_VIEW_UNKNOWN in lines
        else None
    )
    if unknown is not None:
        print(f"  {host.name}: UNKNOWN ({unknown})")
        return None
    if _unit_refused(result.stdout):
        print(f"  {host.name}: FAILED {_unit_refusal(result.stdout)}")
        print(f"    {host.name}: {_refused_stop_detail(result.stdout)}")
        return False
    if not_idle is not None and (reason := actor_sweep.not_idle(result.stdout)) is not None:
        not_idle[host.address] = reason
        print(f"  {host.name}: {actor_sweep.NOT_IDLE_WORDS[reason]}; its Worker was left as it was")
        return False
    done = _terminal_marker_result(
        result.stdout,
        ("DONE_SYSTEMD", "DONE_NOHUP"),
        (
            "FAILED_SYSTEMD_STOP", "FAILED_SYSTEMD_ACTIVE", "FAILED_STRAY_ACTIVE", "FAILED_NOHUP_ACTIVE",
            "FAILED_GENERATION_INVALIDATION",
        )
    )
    if done is None:
        print(f"  {host.name}: UNKNOWN (no terminal lifecycle marker)")
        return None
    sweep_ok = actor_sweep.report_result(host, result) if done else False
    host_ok = done and sweep_ok
    verdict = "down" if host_ok else (
        "FAILED (actor sweep unsettled)" if done else "FAILED (host reported a stop failure)"
    )
    print(f"  {host.name}: {verdict}")
    for note in [*_stop_failure_notes(result), *loop_notes(result.stdout)]:
        print(f"    {host.name}: {note}")
    return host_ok


def status(config: ClusterConfig) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if refuse_local_other_account(config):
        return rows
    for host in config.hosts:
        health = passive_worker_health(config, host, runner=run_on_host)
        loop = {True: "running", False: "stopped"}.get(health["running"], "unknown")
        port = {True: "open", False: "closed"}.get(health["listening"], "unknown")
        if port == "open" and health.get("owner") is False:
            port = "foreign"
        rows.append({"host": host.name, "loop": loop, "port": port, "address": host.address, "mode": health["mode"]})
        print(
            f"  {host.name}: worker_service={loop if loop == 'running' else loop.upper()} "
            f"listener={port if port == 'open' else port.upper()} "
            f"({host.address}, {health['mode']})"
        )
    return rows


def restart(config: ClusterConfig, sync: bool = True, *, not_idle: dict[str, str] | None = None) -> LifecycleResult:
    """Stop and start every Worker.

    A restart the driver makes by itself passes ``not_idle``. It goes ahead only
    while no host has a live actor, whoever started it: every host is asked
    first, and each is asked again right before its own stop. A host that
    refuses is named there by address, with the reason.
    """
    # Start refusals, the config-only ones and then each host's source verdict,
    # come before the stop, so a refused restart leaves the workers running.
    if not start_preflight(config):
        return False
    if not_idle is not None:  # before the source verdicts, which refuse for a silent host without naming it here
        not_idle.update(actor_sweep.hosts_not_idle(config, run_on_host))
        if not_idle:
            for address, reason in not_idle.items():
                print(f"  {address}: {actor_sweep.NOT_IDLE_WORDS[reason]}")
            print("the automatic restart stopped no Worker service")
            return False
    if (ready := restart_preflight(config, run_on_host)) is not True:
        return ready
    if sync:
        # The package goes out before any stop, so a copy that fails stops nothing.
        for host in config.hosts:
            synced = sync_package(config, host)
            if synced is not True:
                print(f"  {host.name}: {sync_verdict(synced, 'no Worker was stopped')}")
                print("restart refused before stopping any Worker service")
                return synced
    stopped: list[HostConfig] = []
    result = down(config, stopped=stopped) if not_idle is None else down(config, stopped=stopped, not_idle=not_idle)
    if result is not True:
        # Start again every Worker this restart stopped, except beside an old
        # loop that did not end, and report the stop's own result for the rest.
        if stopped:
            names = ", ".join(host.name for host in stopped)
            print(f"restart: the stop did not finish on every host; starting again the Worker services "
                  f"it stopped or began to stop ({names})")
            time.sleep(1)
            up(config, sync=False, only=frozenset(host.address for host in stopped))
        return result
    time.sleep(1)
    started = up(config, sync=False)
    if started is not True:
        # Say what this restart did, from what it recorded: every stop finished.
        print("restart: every Worker service above was stopped, and the start did not finish on "
              "every host (see its lines); dgxm up starts them once the cause is fixed")
    return started


def ensure_torchmonarch_pin(config: ClusterConfig, pin: str) -> bool:
    """Install the exact runtime pin in every configured worker interpreter.

    ``dgxm update`` installs the node package with ``--no-deps``, so torchmonarch,
    whose exact version is part of the worker wire and API contract, is
    installed here. ``--no-deps`` keeps this install off ComfyUI's torch build.
    """
    ok = True
    expected = shlex.quote(pin)
    requirement = shlex.quote(f"torchmonarch=={pin}")
    for host in config.hosts:
        script = f"""
set -eu
{_pybin_shell(config.python_bin)}
INSTALLED=$("$PYBIN" -c 'import importlib.metadata as m; print(m.version("torchmonarch"))' 2>/dev/null || true)
if [ "$INSTALLED" != {expected} ]; then
  "$PYBIN" -m pip install --no-deps -q {requirement}
fi
"$PYBIN" -c 'import importlib.metadata as m, sys; sys.exit(0 if m.version("torchmonarch") == sys.argv[1] else 1)' {expected}
echo PIN_OK
"""
        try:
            result = run_on_host(config, host, locked_script(config.python_bin, script), timeout=180)
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok = False
            print(f"  {host.name}: FAILED installing torchmonarch {pin} ({exc})")
            continue
        pinned = result.returncode == 0 and "PIN_OK" in result.stdout
        ok &= pinned
        print(f"  {host.name}: torchmonarch {pin} {'ready' if pinned else 'FAILED'}")
        if not pinned:
            detail = (result.stderr or result.stdout or "no output").strip()
            print(f"    {detail[-500:]}")
    return ok


def _tcp_probe(address: str, timeout: float = 3.0) -> bool | None:
    # True means connected, None means timed out, False means another error.
    # A timeout cannot establish that the port is free.
    try:
        host, port = tcp_endpoint(address)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except TimeoutError:
        return None
    except (OSError, ValueError):
        return False


