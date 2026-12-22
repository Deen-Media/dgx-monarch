"""Install and remove the legacy Worker systemd unit (``dgxm install-service``, ``dgxm uninstall``).

``lifecycle`` re-exports these commands. They reach hosts, sync the package
and take the lock through ``lifecycle``'s own names, read at call time, so a
test or a caller that replaces one of those seams replaces it here too.
"""
from __future__ import annotations

import shlex
import subprocess

from ..config import ClusterConfig
from . import probe_certainty
from .lifecycle_generation import invalidate_generation_command_shell
from .lifecycle_host import (
    LifecycleResult,
    combine_result,
    refuse_local_other_account,
    sync_verdict,
    transport_acknowledged,
)
from .lifecycle_managed import stderr_tail
from .lifecycle_scripts import start_checks_shell
from .lifecycle_systemd import (
    MANAGER_VIEW_UNKNOWN,
    MANAGER_VIEW_UNKNOWN_DETAIL,
    UNIT_NAME,
    UNIT_REFUSALS,
    manager_unit_check_shell,
)
from .lifecycle_systemd import systemd_worker_unit as _systemd_worker_unit
from .lifecycle_systemd import unit_ownership_probe as _unit_ownership_probe
from .lifecycle_systemd import unit_publish_script as _unit_publish_script
from .lifecycle_systemd import unit_refusal as _unit_refusal
from .lifecycle_systemd import unit_removal_leftovers as _unit_removal_leftovers
from .lifecycle_systemd import unit_remove_script as _unit_remove_script
from .lifecycle_systemd import validate_unit_arguments as _validate_unit_arguments
from .loop_lookup import FOREIGN_ACCOUNT_DETAIL, FOREIGN_ACCOUNT_LOOP, LOOKUP_UNKNOWN, LOOKUP_UNKNOWN_DETAIL
from .worker_health import loop_regex

_INSTALL_UNSEEN = (
    "The package there was updated. How far the unit got is not known, so its Worker may run or be stopped; "
    "read dgxm status, then rerun dgxm install-service."
)

_Answer = subprocess.CompletedProcess[str] | OSError | subprocess.TimeoutExpired


def _why_no_answer(probe: _Answer) -> str | None:
    """Why a script gave no answer; None when it gave one."""
    if isinstance(probe, subprocess.TimeoutExpired):
        return f"nothing within {probe.timeout:g} s"
    if isinstance(probe, OSError):
        return str(probe)
    if probe.returncode in (probe_certainty.UNKNOWN_EXIT, 255):
        said = stderr_tail(probe.stderr)
        return f"exit {probe.returncode}" + (f": {said}" if said else "")
    return None


def _no_answer(probe: _Answer) -> str | None:
    """The line for a host whose unit check gave no answer; None when it gave one.

    Only a line that starts with REFUSED_ refuses the unit. A host that is off,
    whose Python is missing or whose lifecycle lock could not be taken says
    nothing about its unit, so it must not read as one with a foreign unit.
    """
    why = _why_no_answer(probe)
    if why is None and isinstance(probe, subprocess.CompletedProcess) and not any(
            line.startswith("REFUSED_") for line in probe.stdout.splitlines()):
        said = stderr_tail(probe.stderr) or "it printed no clear verdict"
        why = f"exit {probe.returncode}: {said}"
    return why and f"UNKNOWN (the unit check did not answer: {why}); nothing was changed there"


def _check_ended(lines: list[str]) -> tuple[LifecycleResult, str] | None:
    """The outcome and the line of a start check that ended a script; None when none did."""
    if FOREIGN_ACCOUNT_LOOP in lines:
        return False, f"FAILED ({FOREIGN_ACCOUNT_DETAIL})"
    if LOOKUP_UNKNOWN in lines:
        return None, f"UNKNOWN ({LOOKUP_UNKNOWN_DETAIL})"
    if MANAGER_VIEW_UNKNOWN in lines:
        return None, f"UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})"
    return None


def install_systemd(config: ClusterConfig) -> LifecycleResult:
    """Install + enable a user systemd unit for the worker loop on each host; None when one did not confirm it."""
    from . import lifecycle as lc

    if not transport_acknowledged(config, "install/start worker services"):
        return False
    _validate_unit_arguments(config)
    if refuse_local_other_account(config):
        return False
    ok: LifecycleResult = True
    for host in config.hosts:
        unit = _systemd_worker_unit(config, host)
        legacy_unit = _systemd_worker_unit(config, host, marked=False)
        pattern = loop_regex(host)
        # A worker process/listener is not evidence that this unit is ours.
        # Refuse a foreign unit, another account's loop, or an unreadable lookup
        # before synchronizing any adjacent source.
        try:
            probe = lc.run_on_host(
                config,
                host,
                lc.locked_script(
                    config.python_bin, "set -eu\n" + _unit_ownership_probe(legacy_unit)
                    + manager_unit_check_shell(refuse_dropins=True)
                    + start_checks_shell(pattern, UNIT_NAME),
                ),
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok = combine_result(ok, None)
            print(f"  {host.name}: {_no_answer(exc)}")
            continue
        probe_lines = probe.stdout.splitlines()
        if ended := _check_ended(probe_lines):
            ok = combine_result(ok, ended[0])
            print(f"  {host.name}: {ended[1]}; nothing was changed there")
            continue
        # A vendor drop-in the manager lists is a note line beside the verdict, not a refusal.
        notes = [line for line in probe_lines if line.startswith("NOTE_VENDOR_DROPIN ")]
        verdict = "\n".join(line for line in probe_lines if line not in notes).strip()
        if probe.returncode != 0 or verdict not in {"UNIT_ABSENT", "UNIT_OWNED"}:
            unanswered = _no_answer(probe)
            ok = combine_result(ok, None if unanswered else False)
            print(f"  {host.name}: {unanswered or _unit_refusal(probe.stdout)}")
            continue
        for note in dict.fromkeys(notes):
            print(f"  {host.name}: note: the distribution's drop-in {note.split(' ', 1)[1]} also shapes the unit")
        # A unit install is a mutation: fail-closed on an unobserved sync.
        synced = lc.sync_package(config, host)
        if synced is not True:
            ok = combine_result(ok, synced)
            print(f"  {host.name}: {sync_verdict(synced, 'unit not installed')}")
            continue
        # The checks run again under the lock, and once more after the reload,
        # when the manager reads the new file: it must be the file systemd runs,
        # with no drop-in, before any loop is stopped or started. `restart`, not
        # `enable --now`, so a unit already running under an old address or
        # policy is replaced by the new one.
        # The start's own checks (process lookups, another account's loop, the
        # manager's view) run before the first change, as in a start and a restart.
        script = f"""
set -eu
{_unit_ownership_probe(legacy_unit)}
{start_checks_shell(pattern, UNIT_NAME)}
{invalidate_generation_command_shell()} || exit $?
{_unit_publish_script(unit)}
echo UNIT_PUBLISHED
systemctl --user daemon-reload >/dev/null 2>&1 || {{ echo {MANAGER_VIEW_UNKNOWN}; exit 75; }}
{manager_unit_check_shell(refuse_dropins=True)}
# A nohup loop from `dgxm up` would hold the bind address and crash-loop the
# Clear the unit first to avoid EADDRINUSE (idempotent install).
dgxm_loop_signal {shlex.quote(pattern)} || {{ echo {LOOKUP_UNKNOWN}; exit 75; }}
sleep 0.5
systemctl --user enable {UNIT_NAME}
systemctl --user restart {UNIT_NAME}
sleep 1
echo "STATE=$(systemctl --user is-active {UNIT_NAME})"
echo "LINGER=$(loginctl show-user "$USER" --property=Linger --value 2>/dev/null || echo unknown)"
"""
        try:
            result = lc.run_on_host(config, host, lc.locked_script(config.python_bin, script), timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok = combine_result(ok, None)
            print(f"  {host.name}: UNKNOWN (the install did not confirm its end: {_why_no_answer(exc)})")
            print(f"    {_INSTALL_UNSEEN}")
            continue
        state = linger = ""
        for line in result.stdout.splitlines():
            if line.startswith("STATE="):
                state = line.removeprefix("STATE=").strip()
            if line.startswith("LINGER="):
                linger = line.removeprefix("LINGER=").strip()
        active = result.returncode == 0 and state == "active"
        if active and linger != "yes":
            ok = combine_result(ok, False)
            print(
                f"  {host.name}: unit started, but lingering is not confirmed; without it the unit stops when your "
                "last session on that host ends. Enable it there, then retry: sudo loginctl enable-linger $USER"
            )
            continue
        lines = result.stdout.splitlines()
        if ended := _check_ended(lines):
            ok = combine_result(ok, ended[0])
            if "UNIT_PUBLISHED" in lines:
                print(f"  {host.name}: {ended[1]}")
                print("    The new unit file is in place, but the unit was not enabled or started and no "
                      "loop was stopped; fix the host fault, then rerun dgxm install-service.")
            else:
                print(f"  {host.name}: {ended[1]}; nothing was changed there")
            continue
        if any(line.startswith(UNIT_REFUSALS) for line in lines):
            ok = combine_result(ok, False)
            print(f"  {host.name}: {_unit_refusal(result.stdout)}")
            if "UNIT_PUBLISHED" in result.stdout.splitlines():
                print("    The new unit file is in place but was not enabled or started, and no loop "
                      "was stopped; after the fix, rerun dgxm install-service.")
            else:
                print("    Nothing was changed there.")
            continue
        if why := _why_no_answer(result):
            ok = combine_result(ok, None)
            print(f"  {host.name}: UNKNOWN (the install did not confirm its end: {why})")
            print(f"    {_INSTALL_UNSEEN}")
            continue
        ok = combine_result(ok, active)
        print(f"  {host.name}: systemd unit {'active' if active else 'FAILED'}")
        if not active:
            print(f"    {result.stdout.strip()} {result.stderr.strip()}")
            print("    (a user unit also needs lingering to survive logout: sudo loginctl enable-linger $USER)")
    return ok


def units_are_removable(config: ClusterConfig) -> LifecycleResult:
    """Check every host's unit ownership before stopping or removing anything; None when one did not answer.

    Run this before ``down`` so a foreign-unit refusal leaves Workers and their
    generation records intact. ``uninstall_systemd`` checks ownership again before
    removal.
    """
    from . import lifecycle as lc

    _validate_unit_arguments(config)
    if refuse_local_other_account(config):
        return False
    ok: LifecycleResult = True
    for host in config.hosts:
        legacy_unit = _systemd_worker_unit(config, host, marked=False)
        probe_script = "set -eu\n" + _unit_ownership_probe(legacy_unit, allow_setup_token=True)
        try:
            probe = lc.run_on_host(
                config, host, lc.locked_script(config.python_bin, probe_script), timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok = None
            print(f"  {host.name}: {_no_answer(exc)}")
            continue
        if probe.returncode != 0 or probe.stdout.strip() not in {"UNIT_ABSENT", "UNIT_OWNED"}:
            unanswered = _no_answer(probe)
            ok = combine_result(ok, None if unanswered else False)
            print(f"  {host.name}: {unanswered or _unit_refusal(probe.stdout)}")
    return ok


def uninstall_systemd(config: ClusterConfig) -> LifecycleResult:
    """Remove each host's unit; None when a host's removal was sent and its end was not seen."""
    from . import lifecycle as lc

    _validate_unit_arguments(config)
    ok: LifecycleResult = True
    for host in config.hosts:
        legacy_unit = _systemd_worker_unit(config, host, marked=False)
        try:
            result = lc.run_on_host(
                config,
                host,
                lc.locked_script(
                    config.python_bin, _unit_remove_script(legacy_unit), generation_fence=True),
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok = None
            print(f"  {host.name}: UNKNOWN (the unit removal did not answer: {exc})")
            continue
        if result.returncode in (probe_certainty.UNKNOWN_EXIT, 255):
            ok = None
            cause = (MANAGER_VIEW_UNKNOWN_DETAIL if MANAGER_VIEW_UNKNOWN in result.stdout.splitlines()
                     else f"the unit removal ended with exit {result.returncode}")
            print(f"  {host.name}: UNKNOWN ({cause})")
            continue
        removed = result.returncode == 0 and "DONE" in result.stdout
        ok = combine_result(ok, removed)
        if removed:
            print(f"  {host.name}: unit removed")
            leftovers = _unit_removal_leftovers(result.stdout)
            if leftovers:
                print(f"    left behind: {leftovers}")
        elif "REFUSED" in result.stdout:
            print(f"  {host.name}: {_unit_refusal(result.stdout)}")
        else:
            print(f"  {host.name}: FAILED removing unit")
    return ok
