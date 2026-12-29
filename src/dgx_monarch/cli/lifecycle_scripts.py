"""Lock-held Worker start/stop payload builders, and the reading of what a start printed."""
from __future__ import annotations

import shlex
import subprocess

from ..config import ClusterConfig, HostConfig
from ..restart_words import OTHERS_FIRST
from ..runtime_provenance import SOURCE_ONLY_PYCACHE_PREFIX
from . import actor_sweep
from .lifecycle_generation import (
    UNIT_STOP_TIMEOUT_S,
    invalidate_generation_shell,
    settle_generation_shell,
    start_generation_shell,
    systemd_generation_invalidator,
)
from .lifecycle_host import (
    _RECORD,
    RECORD_LOCK_HINT,
    LifecycleResult,
    owned_listener_probe_shell,
    terminal_marker_result,
)
from .lifecycle_managed import managed_start_guard, probe_failure, start_failure_detail, stderr_tail
from .lifecycle_systemd import (
    MANAGER_VIEW_UNKNOWN,
    MANAGER_VIEW_UNKNOWN_DETAIL,
    UNIT_REFUSALS,
    manager_unit_check_shell,
    read_unit_state_shell,
    systemd_worker_unit,
    unit_ownership_probe,
    unit_refusal,
)
from .lifecycle_unit_proof import own_update_guard_shell, own_update_look_again_shell
from .loop_lookup import (
    CLEARED_FAILED_UNIT,
    FOREIGN_ACCOUNT_LOOP,
    LOOKUP_UNKNOWN,
    LOOKUP_UNKNOWN_DETAIL,
    LOOP_STILL_THERE,
    LOOP_STOP_WAIT_S,
    loop_gone_shell,
    loop_lookup_shell,
    loop_notes,
)

# Printed by a stop script and by a start script just before its first change.
STOP_BEGAN = "STOP_BEGAN"
START_BEGAN = "START_BEGAN"
# A start script that prints one of these ends there, before its actor sweep.
START_ENDED_EARLY = (FOREIGN_ACCOUNT_LOOP, "FAILED_SOURCE_LAYOUT", "POLICY_STALE", "FAILED_GENERATION_INVALIDATION",
                     "FAILED_STRAY_ACTIVE", "FAILED_NOHUP_ACTIVE")
# A stop script's run must outlast the unit's own stop, the two actor reads
# before it (idle, and what the stop will end), the wait for the loop and the
# actor sweep that follows, or a hung Worker always ends as a run timeout.
STOP_RUN_TIMEOUT_S = (UNIT_STOP_TIMEOUT_S + 2 * (actor_sweep.BEFORE_STOP_TIMEOUT_S + 1) + LOOP_STOP_WAIT_S
                      + actor_sweep.SWEEP_TIMEOUT_S + 15)
# How long a start looks for its new loop on the listener, after a first 1.5 s:
# on a cold or busy host the loop's imports alone can take longer than that.
LISTENER_WAIT_S = 10
# A start and an install stop the old Worker first, so their run must outlast the
# same unit stop and wait for the old loop, then the wait for the new one and a
# start's sweep.
INSTALL_RUN_TIMEOUT_S = (UNIT_STOP_TIMEOUT_S + LOOP_STOP_WAIT_S + LISTENER_WAIT_S + actor_sweep.SWEEP_TIMEOUT_S + 30)
# A start whose new loop never listens also stops that unit and waits for that
# loop, in the same way, before its sweep.
START_RUN_TIMEOUT_S = INSTALL_RUN_TIMEOUT_S + UNIT_STOP_TIMEOUT_S + LOOP_STOP_WAIT_S
# 75 s: listener 10, loop end 10, sweep 45, spare 10. A verified update confirms every
# host's stop before its start, so no unit stop is counted, nor that of a unit whose new
# loop hangs: such a start outlasts this limit and ends unknown. The updater that runs the
# start can be an older release's, which gives the starts of all hosts 180 s together: two
# hosts that never answer fit into that, a third is cut short.
UPDATE_START_RUN_TIMEOUT_S = LISTENER_WAIT_S + LOOP_STOP_WAIT_S + actor_sweep.SWEEP_TIMEOUT_S + 10


def start_run_timeout_s(generation: str | None) -> int:
    """How long one host's start may run; only a verified update passes a generation."""
    return START_RUN_TIMEOUT_S if generation is None else UPDATE_START_RUN_TIMEOUT_S


def clear_failed_unit_shell(unit_name: str) -> str:
    """Clear a ``failed`` state a stop left, so no later check reads it as running."""
    return f"""if [ "$(systemctl --user show {unit_name} --property=ActiveState --value 2>/dev/null)" = failed ] && \\
      systemctl --user reset-failed {unit_name} 2>/dev/null; then
    echo {CLEARED_FAILED_UNIT}
  fi"""


def foreign_loop_check_shell(pattern: str) -> str:
    """Refuse where another account's loop holds the address, or where the lookup cannot say so."""
    return loop_lookup_shell() + f"""
if dgxm_foreign_loop {shlex.quote(pattern)} >/dev/null; then
  echo "FOREIGN_LOOP_PID $DGXM_FOREIGN_PID"
  echo {FOREIGN_ACCOUNT_LOOP}
  exit 1
elif [ $? -ne 1 ]; then
  echo {LOOKUP_UNKNOWN}
  exit 75
fi
"""


def start_checks_shell(pattern: str, unit_name: str, *, replaces_unit: bool = False) -> str:
    """Everything a start refuses on, checked before it changes anything.

    The same text runs in a start, before its generation marker or any loop
    changes, and in restart's preflight, before any stop, so the two cannot
    drift: a restart never stops a Worker its start would then refuse. A
    process lookup that fails, another account's loop on the address, and,
    for a unit, the manager running it from another file or with a drop-in it
    lists. The manager is reloaded first, so it reads what the start will.
    ``replaces_unit``, for an install, admits this lifecycle's own unit when
    the manager could not load it: the install writes a new one.
    """
    quoted = shlex.quote(pattern)
    return foreign_loop_check_shell(pattern) + f"""\
dgxm_loop_pids {quoted} >/dev/null || [ $? -eq 1 ] || {{ echo {LOOKUP_UNKNOWN}; exit 75; }}
UNIT="$HOME/.config/systemd/user/{unit_name}"
if [ -f "$UNIT" ] || [ -L "$UNIT" ]; then
  if ! systemctl --user daemon-reload >/dev/null 2>&1; then
    echo {MANAGER_VIEW_UNKNOWN}
    exit 75
  fi
{manager_unit_check_shell(refuse_dropins=True, broken_ok=replaces_unit)}
fi
"""


def unit_listens_shell(unit_name: str) -> str:
    """Wait until the unit just started is active and its loop owns the listener.

    Leaves ``DGXM_UNIT_LISTENS`` (yes or no) and the unit's last read state. An
    active unit alone proves nothing: systemd calls it active as soon as the
    process starts, so one that dies on every start reads active in between. A
    stopped unit, or a state the manager does not give, ends the wait. Needs
    ``owned_listener_probe_shell``.
    """
    return f"""DGXM_UNIT_LISTENS=no
DGXM_LISTEN_UNTIL=$((SECONDS + {LISTENER_WAIT_S}))
sleep 1.5
while :; do
  {read_unit_state_shell(unit_name)}
  case "$DGXM_UNIT_STATE" in
    active) if dgxm_owned_listener_ready; then DGXM_UNIT_LISTENS=yes; break; fi;;
    stopped|unknown) break;;
  esac
  [ "$SECONDS" -le "$DGXM_LISTEN_UNTIL" ] || break  # whole seconds: never cut the wait short
  sleep 0.5
done"""


def build_start_script(
    config: ClusterConfig,
    host: HostConfig,
    *,
    pattern: str,
    pythonpath: str,
    generation: str | None,
    unit_name: str,
    log_path: str,
    pybin_shell: str,
    loop_args: str,
) -> str:
    """Build a start, exact listener proof, generation record, and sweep."""
    unit_path = f"$HOME/.config/systemd/user/{unit_name}"
    fenced_unit = ""
    if generation is not None:
        directive = shlex.quote(systemd_generation_invalidator())
        fenced_unit = f'''\
UNIT="{unit_path}"
if [ -f "$UNIT" ] && ! grep -Fqx -- {directive} "$UNIT"; then
  echo UNKNOWN_UNFENCED_SYSTEMD
  exit 75
fi
'''
    guard = managed_start_guard(config, host, pythonpath, allow_stale=generation is not None)
    # The reload a start makes can change the unit the manager runs, so the
    # check follows it, before the generation marker or any loop changes.
    reloaded = f"""
UNIT="{unit_path}"
if [ -f "$UNIT" ]; then
  systemctl --user set-environment PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX={shlex.quote(SOURCE_ONLY_PYCACHE_PREFIX)}
  if ! systemctl --user daemon-reload >/dev/null 2>&1; then
    echo {MANAGER_VIEW_UNKNOWN}
    exit 75
  fi
{manager_unit_check_shell(refuse_dropins=True)}
fi
"""
    script = guard + start_checks_shell(pattern, unit_name) + fenced_unit + reloaded + (
        f"echo {START_BEGAN}\n") + start_generation_shell(
        generation, pattern, host.address, unit_name
    ) + owned_listener_probe_shell(host, pattern) + loop_gone_shell(pattern) + f"""
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX={shlex.quote(SOURCE_ONLY_PYCACHE_PREFIX)}
UNIT="{unit_path}"
if [ -f "$UNIT" ]; then
  systemctl --user stop {unit_name} 2>/dev/null || true
  dgxm_loop_gone FAILED_STRAY_ACTIVE
  systemctl --user start {unit_name}
  {unit_listens_shell(unit_name)}
  if [ "$DGXM_UNIT_STATE" = unknown ]; then
    echo {MANAGER_VIEW_UNKNOWN}
    exit 75
  elif [ "$DGXM_UNIT_LISTENS" = yes ]; then
    DGXM_START_MODE=systemd
    if dgxm_record_generation; then echo STARTED_SYSTEMD
    else DGXM_RECORD_STATUS=$?; [ "$DGXM_RECORD_STATUS" -eq 10 ] || exit "$DGXM_RECORD_STATUS"; fi
  else
    if dgxm_quarantine_failed_start systemd; then echo FAILED_SYSTEMD
    else DGXM_SETTLE_STATUS=$?; exit "$DGXM_SETTLE_STATUS"; fi
    journalctl --user -u {unit_name} -n 5 --no-pager 2>/dev/null || true
  fi
else
  umask 077
  mkdir -p "$(dirname "{log_path}")"
  chmod 700 "$(dirname "{log_path}")"
  chmod 600 "{log_path}" "{log_path}.1" 2>/dev/null || true
  if [ -f "{log_path}" ] && [ "$(wc -c < "{log_path}" 2>/dev/null || echo 0)" -gt 52428800 ]; then
    mv -f "{log_path}" "{log_path}.1"
    chmod 600 "{log_path}.1"
  fi
  : >> "{log_path}"
  chmod 600 "{log_path}"
  dgxm_loop_gone FAILED_NOHUP_ACTIVE
  export PYTHONPATH={pythonpath}
  if [ "$DGXM_SOURCE_KIND" = MANAGED ]; then export PYTHONPATH="$DGXM_START_SOURCE"; fi
  {pybin_shell}
  nohup "$PYBIN" {loop_args} >> "{log_path}" 2>&1 < /dev/null &
  DGXM_NEW_LOOP=$!
  disown
  DGXM_LISTEN_UNTIL=$((SECONDS + {LISTENER_WAIT_S}))
  sleep 1.5
  while ! dgxm_owned_listener_ready && [ "$SECONDS" -le "$DGXM_LISTEN_UNTIL" ] && kill -0 "$DGXM_NEW_LOOP" 2>/dev/null; do
    sleep 0.5
  done
  if dgxm_owned_listener_ready; then
    DGXM_START_MODE=nohup
    if dgxm_record_generation; then echo STARTED_NOHUP
    else DGXM_RECORD_STATUS=$?; [ "$DGXM_RECORD_STATUS" -eq 10 ] || exit "$DGXM_RECORD_STATUS"; fi
  else
    if dgxm_quarantine_failed_start nohup; then echo FAILED_NOHUP
    else DGXM_SETTLE_STATUS=$?; exit "$DGXM_SETTLE_STATUS"; fi
    echo "--- log tail ---"
    tail -n 5 "{log_path}" 2>/dev/null || true
  fi
fi
"""
    return script + actor_sweep.sweep_script(config, host)


def build_stop_script(
    config: ClusterConfig,
    host: HostConfig,
    *,
    pattern: str,
    required_generation: str | None,
    unit_name: str,
    idle_only: bool = False,
) -> str:
    """Build a generic invalidating or generation-bound stop plus sweep.

    ``idle_only`` (the driver's own restart) looks for live actors right before
    the first change, and refuses while there is one or it cannot tell.
    """
    guard = (
        invalidate_generation_shell()
        if required_generation is None
        else own_update_guard_shell(required_generation, pattern, unit_name)
    )
    look_again, settled = ("", "") if required_generation is None else (
        own_update_look_again_shell(), settle_generation_shell())
    quoted = shlex.quote(pattern)
    # Before any change, the unit stopped by name must be one dgx-monarch wrote
    # (any release's marker or token), and the one the manager runs.
    from . import lifecycle

    legacy = systemd_worker_unit(config, host, marked=False, local=lifecycle._is_local(host) is True)
    owned = f"""
if [ -f "$HOME/.config/systemd/user/{unit_name}" ] || [ -L "$HOME/.config/systemd/user/{unit_name}" ]; then
{unit_ownership_probe(legacy, allow_setup_token=True)}
{manager_unit_check_shell(refuse_dropins=False, broken_ok=True)}
fi
"""
    # A lookup that fails before any change refuses while all is as it was.
    # STOP_BEGAN marks the first change, so a restart knows which hosts it
    # must start again whatever their stop's end.
    looked = f"""
dgxm_loop_pids {quoted} >/dev/null || [ $? -eq 1 ] || {{ echo {LOOKUP_UNKNOWN}; exit 75; }}
{actor_sweep.idle_check_script(config, host) if idle_only else ""}echo {STOP_BEGAN}
"""
    script = loop_lookup_shell() + loop_gone_shell(pattern) + owned + looked + guard + f"""
{actor_sweep.actors_before_stop_script(config, host)}
UNIT="$HOME/.config/systemd/user/{unit_name}"
if [ -f "$UNIT" ]; then
  {look_again}
  if ! systemctl --user stop {unit_name}; then
    echo FAILED_SYSTEMD_STOP
    exit 1
  fi
  {read_unit_state_shell(unit_name)}
  case "$DGXM_UNIT_STATE" in
    stopped) ;;
    unknown) echo {MANAGER_VIEW_UNKNOWN}; exit 75;;
    *) echo FAILED_SYSTEMD_ACTIVE; exit 1;;
  esac
  {clear_failed_unit_shell(unit_name)}
  dgxm_loop_gone FAILED_STRAY_ACTIVE
  {settled}
  echo DONE_SYSTEMD
else
  dgxm_loop_gone FAILED_NOHUP_ACTIVE
  {settled}
  echo DONE_NOHUP
fi
"""
    return script + actor_sweep.sweep_script(config, host, all_loop_children=True, before_stop=True)


def worker_loop_args(host: HostConfig, config: ClusterConfig | None = None) -> str:
    """Shell-safe args after the Python binary; also the process-match tail."""
    from ..monarch_launch import worker_policy_args

    args = ["-m", "dgx_monarch.cli.worker_loop", "--address", host.address]
    if config is not None:
        args.extend(worker_policy_args(config, host))
    return shlex.join(args)


def unit_refused(stdout: str) -> bool:
    """A host script refused a Worker unit it could not show dgx-monarch wrote, or its overrides."""
    return any(line.startswith(UNIT_REFUSALS) for line in stdout.splitlines())


# Why a script under the lifecycle lock never ran at all, in a command's own words.
_NEVER_RAN = {
    "FAILED_WORKER_INTERPRETER": "the shell could not run cluster.python there (missing or not executable)",
    "FAILED_LIFECYCLE_LOCK": "the lifecycle lock could not be taken there",
}
# What a start prints last when its outcome is open, and why. The first word: it could not record its new loop,
# or could not show that its cleanup left none. The second comes before its first change, or from that record or
# that cleanup, when the new loop can be alive: its words must hold for both, so not that nothing was started.
# While that lock is held, the next start stops at it too.
_OPEN_START_CAUSES = {
    "UNKNOWN_START_SETTLEMENT": "the new loop was not seen listening in time, or its start could not be recorded, "
                                f"and a loop may still be there; {OTHERS_FIRST}, then run dgxm up again: it first "
                                "ends a loop that is left, or names it",
    "UNKNOWN_GENERATION_FENCE": f"the lock on {_RECORD} is held or could not be taken, so the start did not finish, "
                                f"and an old or a new loop may be there; {OTHERS_FIRST}, then run dgxm up again: once "
                                f"it has the lock, it first ends a loop that is left, or names it; {RECORD_LOCK_HINT}",
}


def no_verdict_detail(result: subprocess.CompletedProcess[str], *, nothing_done: str = "") -> str:
    """Why a locked script printed no verdict: what kept it from running, or its exit, with the last error line.

    A stop or start that printed that it began did run, whatever its exit.
    ``nothing_done`` is what the caller may add for one that never ran.
    """
    lines = result.stdout.splitlines()
    began = not {STOP_BEGAN, START_BEGAN}.isdisjoint(lines)
    kind = "" if began else probe_failure(result)
    open_start = next((why for word, why in _OPEN_START_CAUSES.items() if word in lines), None)
    if kind in _NEVER_RAN:
        said = f"{kind}: {_NEVER_RAN[kind]}, exit {result.returncode}{nothing_done}"
    elif open_start is not None:
        said = open_start
    else:
        said = "no terminal lifecycle marker" + (f", exit {result.returncode}" if result.returncode else "")
    tail = stderr_tail(result.stderr)
    return said + (f"; stderr: {tail}" if tail else "")


def report_start(
    host: HostConfig, result: subprocess.CompletedProcess[str], *, generation: str | None,
) -> LifecycleResult:
    """Print one host's start result; None when what the script printed leaves the outcome open."""
    lines = result.stdout.splitlines()
    unknown = (
        "lifecycle transport exited 255" if result.returncode == 255
        else LOOKUP_UNKNOWN_DETAIL if LOOKUP_UNKNOWN in lines
        else MANAGER_VIEW_UNKNOWN_DETAIL if MANAGER_VIEW_UNKNOWN in lines
        else None
    )
    if unknown is not None:
        print(f"  {host.name}: UNKNOWN ({unknown})")
        return None
    if unit_refused(result.stdout):
        # The start's checks run before it changes anything, so this is what it did.
        print(f"  {host.name}: FAILED {unit_refusal(result.stdout)}; this start stopped and started nothing there")
        return False
    if any(line.startswith(f"{LOOP_STILL_THERE} ") for line in lines):
        # The start tells systemd to stop the unit and does not read whether it did.
        unit = "; systemd was told to stop its unit" if "FAILED_STRAY_ACTIVE" in lines else ""
        print(f"  {host.name}: FAILED (an old Worker loop is still there, so no new one was started{unit})")
        for note in loop_notes(result.stdout):
            print(f"    {host.name}: {note}")
        # A verified update has no generation record of this start, so it can
        # neither stop nor restore this host: for it the start is not settled.
        return False if generation is None else None
    started = terminal_marker_result(
        result.stdout,
        ("STARTED_SYSTEMD", "STARTED_NOHUP"),
        (*START_ENDED_EARLY, "FAILED_SYSTEMD", "FAILED_NOHUP", "FAILED_GENERATION_RECORD"),
    )
    if started is None:
        print(f"  {host.name}: UNKNOWN ({no_verdict_detail(result, nothing_done=', so nothing was started there')})")
        return None
    # A start that failed before it chose one has no mode.
    mode = next((f", {name.lower()}" for name in ("SYSTEMD", "NOHUP")
                 if f"STARTED_{name}" in lines or f"FAILED_{name}" in lines), "")
    # A start that ended before its sweep has no sweep to report as failed.
    sweep_ok = set(START_ENDED_EARLY).isdisjoint(lines) and actor_sweep.report_result(host, result)
    host_ok = started and sweep_ok
    verdict = "up" if host_ok else (
        "FAILED (actor sweep unsettled)" if started else "FAILED"
    )
    print(f"  {host.name}: {verdict} ({host.address}{mode})")
    if not started:
        print(start_failure_detail(host.name, result))
    for note in loop_notes(result.stdout):
        print(f"    {host.name}: {note}")
    return host_ok
