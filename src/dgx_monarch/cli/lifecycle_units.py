"""Install and remove the legacy Worker systemd unit (``dgxm install-service``, ``dgxm uninstall``).

``lifecycle`` re-exports these commands. They reach hosts, sync the package
and take the lock through ``lifecycle``'s own names, read at call time, so a
test or a caller that replaces one of those seams replaces it here too.
"""
from __future__ import annotations

import subprocess

from ..config import ClusterConfig
from ..restart_words import OTHERS_FIRST
from . import probe_certainty
from .lifecycle_generation import invalidate_generation_command_shell
from .lifecycle_host import (
    LifecycleResult,
    combine_result,
    failure_output,
    owned_listener_probe_shell,
    refuse_local_other_account,
    sync_verdict,
    transport_acknowledged,
)
from .lifecycle_managed import stderr_tail
from .lifecycle_scripts import (
    INSTALL_RUN_TIMEOUT_S,
    LISTENER_WAIT_S,
    no_verdict_detail,
    start_checks_shell,
    unit_listens_shell,
)
from .lifecycle_systemd import (
    MANAGED_SRC_REL,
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
from .loop_lookup import (
    FOREIGN_ACCOUNT_DETAIL,
    FOREIGN_ACCOUNT_LOOP,
    LOOKUP_UNKNOWN,
    LOOKUP_UNKNOWN_DETAIL,
    LOOP_STILL_THERE,
    loop_gone_shell,
    loop_notes,
)
from .worker_health import loop_regex

_NOTE_VENDOR_DROPIN = "NOTE_VENDOR_DROPIN "
# Printed by a removal that leaves the link guided setup or a verified update
# published where a plain install has a folder.
_LEFT_SOURCE_LINK = "LEFT_SOURCE_LINK"
_LEFT_SOURCE_LINK_CHECK = f'if [ -L "$HOME/{MANAGED_SRC_REL}" ]; then echo {_LEFT_SOURCE_LINK}; fi\n'
# An install whose run was lost: the script on the host does not end with it.
_INSTALL_UNSEEN = (
    f"It may still finish there, so its Worker may run or be stopped; read dgxm status, {OTHERS_FIRST}, then "
    "rerun dgxm install-service."
)

_Answer = subprocess.CompletedProcess[str] | OSError | subprocess.TimeoutExpired


def _refused(stdout: str) -> bool:
    """Whether a unit script itself printed a refusal of the unit it found."""
    return any(line.startswith((*UNIT_REFUSALS, "REFUSED_SETUP_UNIT")) for line in stdout.splitlines())


def _exit_detail(result: subprocess.CompletedProcess[str]) -> str:
    """How a script that printed no verdict ended: its exit and its last error line."""
    if result.returncode in (126, 127):
        return no_verdict_detail(result)
    said = stderr_tail(result.stderr)
    ended = "lifecycle transport exited 255" if result.returncode == 255 else f"exit {result.returncode}"
    return ended + (f": {said}" if said else "")


def _why_no_answer(probe: _Answer) -> str | None:
    """Why a script gave no answer; None when it gave one."""
    if isinstance(probe, subprocess.TimeoutExpired):
        return f"nothing within {probe.timeout:g} s"
    if isinstance(probe, OSError):
        return str(probe)
    return _exit_detail(probe) if probe.returncode in (probe_certainty.UNKNOWN_EXIT, 255) else None


def _no_answer(probe: _Answer) -> str:
    """The line for a host whose unit check gave no answer.

    A host that is off, that has no Python where the config says, or whose
    lifecycle lock could not be taken says nothing about its unit, so it must
    not read as one with a foreign unit.
    """
    why = _why_no_answer(probe)
    if why is None and isinstance(probe, subprocess.CompletedProcess):
        why = _exit_detail(probe) if probe.returncode else "its output holds no verdict"
        if probe.returncode and not (probe.stderr or "").strip():
            why += ": it printed no clear verdict"
    return f"UNKNOWN (the unit check did not answer: {why}); nothing was changed there"


def _check_ended(lines: list[str]) -> tuple[LifecycleResult, str] | None:
    """The outcome and the line of a start check that ended a script; None when none did."""
    if FOREIGN_ACCOUNT_LOOP in lines:
        return False, f"FAILED ({FOREIGN_ACCOUNT_DETAIL})"
    if LOOKUP_UNKNOWN in lines:
        return None, f"UNKNOWN ({LOOKUP_UNKNOWN_DETAIL})"
    if MANAGER_VIEW_UNKNOWN in lines:
        return None, f"UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})"
    return None


def _unit_checked(probe: subprocess.CompletedProcess[str]) -> bool:
    """Whether the ownership check found no unit, or one this lifecycle owns.

    The check prints that word last, but for the notes of the distribution's
    drop-ins. A line that a shell start-up file printed comes before it and
    changes nothing, as in ``lifecycle_managed.probe_kind``.
    """
    said = [line.strip() for line in probe.stdout.splitlines()
            if line.strip() and not line.startswith(_NOTE_VENDOR_DROPIN)]
    return probe.returncode == 0 and said[-1:] in (["UNIT_ABSENT"], ["UNIT_OWNED"])


def install_systemd(config: ClusterConfig) -> LifecycleResult:
    """Install, enable and start a user systemd unit for the worker loop on each host.

    True only when every host's unit is active, its loop owns the listener and
    lingering is on; None when a host did not confirm it.
    """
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
                    + manager_unit_check_shell(refuse_dropins=True, broken_ok=True)
                    + start_checks_shell(pattern, UNIT_NAME, replaces_unit=True),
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
        if not _unit_checked(probe):
            refused = _refused(probe.stdout)
            ok = combine_result(ok, False if refused else None)
            print(f"  {host.name}: {_unit_refusal(probe.stdout) if refused else _no_answer(probe)}")
            continue
        # A vendor drop-in the manager lists is a note line beside the verdict, not a refusal.
        for note in dict.fromkeys(line for line in probe_lines if line.startswith(_NOTE_VENDOR_DROPIN)):
            print(f"  {host.name}: note: the distribution's drop-in {note.split(' ', 1)[1]} also shapes the unit")
        # A unit install is a mutation: fail-closed on an unobserved sync.
        synced = lc.sync_package(config, host)
        if synced is not True:
            ok = combine_result(ok, synced)
            print(f"  {host.name}: {sync_verdict(synced, 'unit not installed')}")
            continue
        # This command's own host runs the package it was started from, so nothing was copied there.
        package = f"The package there {'is up to date' if lc._is_local(host) else 'was updated'}"
        # The checks run again under the lock, and once more after the reload
        # and after the enable, which reloads too, when the manager reads the
        # new file: it must be the file systemd runs, with no drop-in, before
        # any loop is stopped or started. `restart`, not `enable --now`, so a
        # unit already running under an old address or policy is replaced by
        # the new one.
        # The start's own checks (process lookups, another account's loop, the
        # manager's view) run before the first change, as in a start and a restart.
        script = f"""
set -eu
{_unit_ownership_probe(legacy_unit)}
{start_checks_shell(pattern, UNIT_NAME, replaces_unit=True)}
{invalidate_generation_command_shell()} || exit $?
{_unit_publish_script(unit)}
echo UNIT_PUBLISHED
systemctl --user daemon-reload >/dev/null 2>&1 || {{ echo {MANAGER_VIEW_UNKNOWN}; exit 75; }}
{manager_unit_check_shell(refuse_dropins=True)}
systemctl --user enable {UNIT_NAME}
echo UNIT_ENABLED
{manager_unit_check_shell(refuse_dropins=True)}
# A nohup loop from `dgxm up` would hold the bind address and crash-loop the
# unit. Stop the unit's own loop first, as a start does: systemd gives it its
# whole stop timeout, and what is left then is a loop of no unit.
{owned_listener_probe_shell(host, pattern)}
{loop_gone_shell(pattern)}
echo UNIT_STOP_SENT
systemctl --user stop {UNIT_NAME} || true
dgxm_loop_gone FAILED_STRAY_ACTIVE
echo UNIT_RESTART_ASKED
systemctl --user restart {UNIT_NAME}
echo UNIT_RESTARTED
{unit_listens_shell(UNIT_NAME)}
if [ "$DGXM_UNIT_STATE" = unknown ]; then echo {MANAGER_VIEW_UNKNOWN}; exit 75; fi
echo "STATE=$DGXM_UNIT_SAID"
echo "LISTENER=$DGXM_UNIT_LISTENS"
echo "LINGER=$(loginctl show-user "$USER" --property=Linger --value 2>/dev/null || echo unknown)"
if [ "$DGXM_UNIT_LISTENS" != yes ]; then
  journalctl --user -u {UNIT_NAME} -n 5 --no-pager 2>/dev/null || true
fi
"""
        print(f"  {host.name}: installing the unit and starting it (can take up to {INSTALL_RUN_TIMEOUT_S} s)", flush=True)
        try:
            result = lc.run_on_host(
                config, host, lc.locked_script(config.python_bin, script), timeout=INSTALL_RUN_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok = combine_result(ok, None)
            print(f"  {host.name}: UNKNOWN (the install did not confirm its end: {_why_no_answer(exc)})")
            print(f"    {package}. {_INSTALL_UNSEEN}")
            continue
        state = listener = linger = ""
        for line in result.stdout.splitlines():
            if line.startswith("STATE="):
                state = line.removeprefix("STATE=").strip()
            if line.startswith("LISTENER="):
                listener = line.removeprefix("LISTENER=").strip()
            if line.startswith("LINGER="):
                linger = line.removeprefix("LINGER=").strip()
        active = result.returncode == 0 and state == "active" and listener == "yes"
        if active and linger != "yes":
            ok = combine_result(ok, False)
            print(
                f"  {host.name}: unit started, but lingering is not confirmed; without it the unit stops when your "
                "last session on that host ends. Enable it there, then retry: sudo loginctl enable-linger $USER"
            )
            continue
        lines = result.stdout.splitlines()
        # The package went out before this script ran, so a refusal here is
        # never "nothing was changed": say what did change and what did not.
        reached = (
            "The new unit file is in place and the unit was restarted, so its Worker may run"
            if "UNIT_RESTARTED" in lines
            else "The new unit file is in place and enabled; systemd did not confirm the restart and may still try "
            "it again, so read `dgxm status` first"
            if "UNIT_RESTART_ASKED" in lines
            else "The new unit file is in place and enabled; the unit was told to stop and was not started again"
            if "UNIT_STOP_SENT" in lines
            else "The new unit file is in place and enabled, but the unit was not started and no loop was stopped"
            if "UNIT_ENABLED" in lines
            else "The new unit file is in place, but the unit was not enabled or started and no loop was stopped"
            if "UNIT_PUBLISHED" in lines
            else f"{package}; no unit was changed and no Worker was stopped or started"
        )
        if ended := _check_ended(lines):
            ok = combine_result(ok, ended[0])
            print(f"  {host.name}: {ended[1]}")
            print(f"    {reached}; fix the host fault, {OTHERS_FIRST}, then rerun dgxm install-service.")
            continue
        if any(line.startswith(f"{LOOP_STILL_THERE} ") for line in lines):
            ok = combine_result(ok, False)
            print(f"  {host.name}: FAILED (an old Worker loop is still there, so the unit was not started)")
            for note in loop_notes(result.stdout):
                print(f"    {host.name}: {note}")
            print(f"    {reached}.")
            continue
        if _refused(result.stdout):
            ok = combine_result(ok, False)
            print(f"  {host.name}: {_unit_refusal(result.stdout, after_sync=True)}")
            print(f"    {reached}; after the fix, {OTHERS_FIRST}, then rerun dgxm install-service.")
            continue
        if why := _why_no_answer(result):
            ok = combine_result(ok, None)
            # Exit 75 is the script's own end, so what it printed is all it did.
            ended_itself = result.returncode == probe_certainty.UNKNOWN_EXIT
            print(f"  {host.name}: UNKNOWN (the install did not confirm its end: {why})")
            print(f"    {reached}; {OTHERS_FIRST}, then rerun dgxm install-service."
                  if ended_itself else f"    {package}. {_INSTALL_UNSEEN}")
            if ended_itself:
                print(failure_output(result))
            continue
        ok = combine_result(ok, active)
        if result.returncode == 0 and state == "active" and not active:
            print(f"  {host.name}: FAILED (the unit runs, but no loop of it was seen listening on {host.address} "
                  f"within {LISTENER_WAIT_S} s; it stays enabled and running)")
            print(failure_output(result))
            continue
        print(f"  {host.name}: systemd unit {'active' if active else 'FAILED'}")
        if not active:
            if not state:  # the script ended early, so nothing below says how far it came
                print(f"    {reached}.")
            print(failure_output(result))
            print("    (a user unit also needs lingering to survive logout: sudo loginctl enable-linger $USER)")
    return ok


def units_are_removable(config: ClusterConfig) -> LifecycleResult:
    """Check the unit on every host before stopping or removing anything; None when one did not answer.

    Run this before ``down``, which takes one host after the other: a refusal
    on a later host would come after the earlier Workers were stopped. So it
    asks all that ``down`` and ``uninstall_systemd`` ask of a unit, who wrote it
    and what the manager runs under its name. Both ask again on each host.
    """
    from . import lifecycle as lc

    _validate_unit_arguments(config)
    if refuse_local_other_account(config):
        return False
    ok: LifecycleResult = True
    for host in config.hosts:
        legacy_unit = _systemd_worker_unit(config, host, marked=False)
        probe_script = (
            "set -eu\n" + _unit_ownership_probe(legacy_unit, allow_setup_token=True)
            + 'if [ -f "$UNIT" ]; then\n' + manager_unit_check_shell(refuse_dropins=False, broken_ok=True) + "fi\n")
        try:
            probe = lc.run_on_host(
                config, host, lc.locked_script(config.python_bin, probe_script), timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            ok = None
            print(f"  {host.name}: {_no_answer(exc)}")
            continue
        if not _unit_checked(probe):
            ended = _check_ended(probe.stdout.splitlines())
            refused = ended is None and _refused(probe.stdout)
            ok = combine_result(ok, False if refused else None)
            unanswered = f"{ended[1]}; nothing was changed there" if ended else _no_answer(probe)
            print(f"  {host.name}: {_unit_refusal(probe.stdout) if refused else unanswered}")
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
                    config.python_bin, _unit_remove_script(legacy_unit) + _LEFT_SOURCE_LINK_CHECK,
                    generation_fence=True),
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
        removed = result.returncode == 0 and "DONE" in result.stdout.splitlines()
        ok = combine_result(ok, removed)
        if removed:
            print(f"  {host.name}: unit removed")
            leftovers = _unit_removal_leftovers(result.stdout)
            if leftovers:
                print(f"    left behind: {leftovers}")
            if _LEFT_SOURCE_LINK in result.stdout.splitlines():
                print(f"    left behind: the source link ~/{MANAGED_SRC_REL}. With no unit beside it, the next "
                      f"start or install refuses it; on that host, remove the link alone with: rm ~/{MANAGED_SRC_REL}")
        elif _refused(result.stdout):
            print(f"  {host.name}: {_unit_refusal(result.stdout)}")
        elif "FAILED_STILL_PRESENT" in result.stdout.splitlines():
            print(f"  {host.name}: FAILED removing unit (a {UNIT_NAME} is still there or still runs on that host, "
                  f"perhaps from another unit folder; systemctl --user status {UNIT_NAME} names its file)")
        else:
            print(f"  {host.name}: FAILED removing unit ({_exit_detail(result)})")
    return ok
