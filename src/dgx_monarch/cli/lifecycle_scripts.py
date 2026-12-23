"""Lock-held Worker start/stop payload builders."""
from __future__ import annotations

import shlex

from ..config import ClusterConfig, HostConfig
from ..runtime_provenance import SOURCE_ONLY_PYCACHE_PREFIX
from . import actor_sweep
from .lifecycle_generation import (
    invalidate_generation_shell,
    require_generation_shell,
    settle_generation_shell,
    start_generation_shell,
    systemd_generation_invalidator,
)
from .lifecycle_host import owned_listener_probe_shell
from .lifecycle_managed import managed_start_guard
from .lifecycle_systemd import (
    MANAGER_VIEW_UNKNOWN,
    manager_unit_check_shell,
    read_unit_state_shell,
    systemd_worker_unit,
    unit_ownership_probe,
)
from .loop_lookup import (
    CLEARED_FAILED_UNIT,
    FOREIGN_ACCOUNT_LOOP,
    LOOKUP_UNKNOWN,
    LOOP_STOP_WAIT_S,
    loop_gone_shell,
    loop_lookup_shell,
)

# Printed by a stop script just before its first change.
STOP_BEGAN = "STOP_BEGAN"
# A start script that prints one of these ends there, before its actor sweep.
START_ENDED_EARLY = (FOREIGN_ACCOUNT_LOOP, "FAILED_SOURCE_LAYOUT", "POLICY_STALE", "FAILED_GENERATION_INVALIDATION",
                     "FAILED_STRAY_ACTIVE", "FAILED_NOHUP_ACTIVE")
# The longest a Worker unit's stop can wait: the legacy unit sets no
# TimeoutStopSec, so systemd's default of 90 s applies (setup and update units
# set 20 s, the hardened unit 30 s). A stop script's run must outlast it, the
# two actor reads before it (idle, and what the stop will end), the wait for the
# loop and the actor sweep that follows, or a hung Worker always ends as a run
# timeout.
UNIT_STOP_TIMEOUT_S = 90
STOP_RUN_TIMEOUT_S = (UNIT_STOP_TIMEOUT_S + 2 * (actor_sweep.BEFORE_STOP_TIMEOUT_S + 1) + LOOP_STOP_WAIT_S
                      + actor_sweep.SWEEP_TIMEOUT_S + 15)
# A start stops the old Worker the same way first. The rest is the new one's
# start and readiness look, or the cleanup of a start that failed.
START_RUN_TIMEOUT_S = UNIT_STOP_TIMEOUT_S + LOOP_STOP_WAIT_S + actor_sweep.SWEEP_TIMEOUT_S + 35
# A start inside a verified update stops nothing: the update confirmed the stop
# before. The updater also limits the starts of all hosts together, and one from
# an earlier release allows 180 s, so a host that never answers must leave time
# for the next.
UPDATE_START_RUN_TIMEOUT_S = 60


def start_run_timeout_s(generation: str | None) -> int:
    """How long one host's start may run; only a verified update passes a generation."""
    return START_RUN_TIMEOUT_S if generation is None else UPDATE_START_RUN_TIMEOUT_S


def clear_failed_unit_shell(unit_name: str) -> str:
    """Clear a ``failed`` state a stop left, so no later check reads it as running."""
    return f"""if [ "$(systemctl --user show {unit_name} --property=ActiveState --value 2>/dev/null)" = failed ] && \\
      systemctl --user reset-failed {unit_name} 2>/dev/null; then
    echo {CLEARED_FAILED_UNIT}
  fi"""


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
    return loop_lookup_shell() + f"""
if dgxm_foreign_loop {quoted} >/dev/null; then
  echo "FOREIGN_LOOP_PID $DGXM_FOREIGN_PID"
  echo {FOREIGN_ACCOUNT_LOOP}
  exit 1
elif [ $? -ne 1 ]; then
  echo {LOOKUP_UNKNOWN}
  exit 75
fi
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
    script = guard + start_checks_shell(pattern, unit_name) + fenced_unit + reloaded + start_generation_shell(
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
  sleep 1.5
  {read_unit_state_shell(unit_name)}
  if [ "$DGXM_UNIT_STATE" = unknown ]; then
    echo {MANAGER_VIEW_UNKNOWN}
    exit 75
  elif [ "$DGXM_UNIT_STATE" = active ] && dgxm_owned_listener_ready; then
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
  disown
  sleep 1.5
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
        else require_generation_shell(required_generation, pattern)
    )
    settled = "" if required_generation is None else settle_generation_shell()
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
    script = loop_lookup_shell() + owned + looked + guard + f"""
{loop_gone_shell(pattern)}
{actor_sweep.actors_before_stop_script(config, host)}
UNIT="$HOME/.config/systemd/user/{unit_name}"
if [ -f "$UNIT" ]; then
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
