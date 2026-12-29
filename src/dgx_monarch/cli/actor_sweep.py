"""Run host-local actor sweeps for ``dgxm down``, ``dgxm up``, and ``dgxm reap``.

``actor_reaper`` owns the policy and runs on each target as a stdlib-only
module. This module builds its invocation and parses its summary into a
per-host verdict. The standalone ``reap`` command also covers local-mode
hosts, which have no configured workers for ``down`` or ``up`` to visit.
"""
from __future__ import annotations

import contextlib
import io
import re
import shlex
import sys
from collections.abc import Callable
from typing import Any

from ..restart_words import START
from . import actor_liveness, actor_reaper, actor_stop_accounting, proc_identity

SWEEP_TIMEOUT_S = 45
# What ``python -m`` prints when the package is there but has no reaper
# module, as "<interpreter>: No module named dgx_monarch.cli.actor_reaper".
_PREDATES_REAPER = re.compile(r"(?:^|: )No module named dgx_monarch\.cli\.actor_reaper$")


# How long a read of the actors before a stop may take. A process stuck in the
# kernel can hold a read of its own procfs entry, and no stop waits for that.
BEFORE_STOP_TIMEOUT_S = 10


def _reaper_environment(config: Any, host: Any) -> str:
    """The nohup environment setup of lifecycle_scripts, for one reaper invocation.

    ``set -u``, ``_pybin_shell`` and exported PYTHONPATH are required because a
    systemd unit's Environment= does not reach a separate ``bash -s`` script.
    Quote every interpolated value.
    """
    from ..runtime_provenance import SOURCE_ONLY_PYCACHE_PREFIX
    from . import lifecycle

    pythonpath = (
        shlex.quote(str(lifecycle._pkg_src_dir())) if lifecycle._is_local(host)
        else f'"$HOME/{lifecycle._MANAGED_SRC_REL}"'
    )
    return f"""
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX={shlex.quote(SOURCE_ONLY_PYCACHE_PREFIX)}
export PYTHONPATH={pythonpath}
{lifecycle._pybin_shell(config.python_bin)}
"""


def actors_before_stop_script(config: Any, host: Any) -> str:
    """Set ``DGXM_BEFORE_STOP`` to the actors a stop would end; a sweep counts them with ``before_stop``.

    Empty when the host's package predates the read, and the sweep then counts
    nothing, as before. The assignment runs in a subshell, so the reaper's
    environment reaches no later command of the stop.
    """
    return f"""
DGXM_BEFORE_STOP=$(
{_reaper_environment(config, host)}
timeout -k 1 {BEFORE_STOP_TIMEOUT_S} "$PYBIN" -m dgx_monarch.cli.actor_reaper --before-stop \
--loop-address {shlex.quote(host.address)} </dev/null 2>/dev/null
) || case $? in 124|137) DGXM_BEFORE_STOP=unknown;; *) DGXM_BEFORE_STOP=;; esac
"""


# Printed with the answer by a host that is not provably free of actors.
NOT_IDLE = "NOT_IDLE"
NOT_IDLE_WORDS = {actor_liveness.IN_USE: "in use, an actor is running", actor_liveness.UNREAD: "its actors could not be read"}


def idle_check_script(config: Any, host: Any) -> str:
    """Exit 1 with ``NOT_IDLE`` and the reason unless this host shows no live actor (``actor_reaper --idle``).

    A read that fails, does not end in time or comes from a package without
    ``--idle`` counts as unread. The read runs in a subshell and signals nothing.
    """
    return f"""
DGXM_IDLE=$(
{_reaper_environment(config, host)}
timeout -k 1 {BEFORE_STOP_TIMEOUT_S} "$PYBIN" -m dgx_monarch.cli.actor_reaper --idle \
--loop-address {shlex.quote(host.address)} </dev/null 2>/dev/null
) || DGXM_IDLE=
case "$DGXM_IDLE" in
  {actor_liveness.IDLE}) ;;
  {actor_liveness.IN_USE}) echo "{NOT_IDLE} {actor_liveness.IN_USE}"; exit 1;;
  *) echo "{NOT_IDLE} {actor_liveness.UNREAD}"; exit 1;;
esac
"""


def not_idle(stdout: str) -> str | None:
    """The reason an ``idle_check_script`` in this output refused, or None when none did."""
    reasons = [line.split(" ", 1)[1] for line in stdout.splitlines() if line.startswith(NOT_IDLE + " ")]
    if not reasons:
        return None
    return actor_liveness.IN_USE if actor_liveness.IN_USE in reasons else actor_liveness.UNREAD


def hosts_not_idle(config: Any, runner: Callable[..., Any]) -> dict[str, str]:
    """Ask every host; name each that shows a live actor, or that does not answer, with the reason."""
    import subprocess

    found: dict[str, str] = {}
    for host in config.hosts:
        script = idle_check_script(config, host) + "echo " + actor_liveness.IDLE + "\n"
        try:
            result = runner(config, host, script, timeout=BEFORE_STOP_TIMEOUT_S + 10)
        except (OSError, subprocess.SubprocessError):
            found[host.address] = actor_liveness.UNREAD
            continue
        # The last line is printed only past the check; a login shell may print others before it.
        reason = not_idle(result.stdout)
        if reason or result.returncode != 0 or result.stdout.splitlines()[-1:] != [actor_liveness.IDLE]:
            found[host.address] = reason or actor_liveness.UNREAD
    return found


def sweep_script(
    config: Any,
    host: Any,
    *,
    all_loop_children: bool = False,
    grace_s: float = 0.0,
    dry_run: bool = False,
    before_stop: bool = False,
) -> str:
    """Build the host's sweep invocation; ``before_stop`` counts what ``actors_before_stop_script`` named."""
    flags = ["--sweep", "--loop-address", shlex.quote(host.address), "--grace", f"{grace_s:g}"]
    if all_loop_children:
        flags.append("--all-loop-children")
    if dry_run:
        flags.append("--dry-run")
    if before_stop:
        flags.append('${DGXM_BEFORE_STOP:+--ended-with-stop "$DGXM_BEFORE_STOP"}')
    return f"""{_reaper_environment(config, host)}
"$PYBIN" -m dgx_monarch.cli.actor_reaper {" ".join(flags)}
"""


def sweep_host(
    config: Any,
    host: Any,
    *,
    runner: Callable[..., Any],
    all_loop_children: bool = False,
    grace_s: float = 0.0,
    dry_run: bool = False,
) -> bool:
    """Sweep one host; return False on failure or surviving targets.

    Two compatibility cases are non-fatal: a missing module and exit 0 without a
    summary. Every other missing summary is a failure because the summary is
    emitted only after the SIGTERM/SIGKILL sequence completes. A nonzero exit or
    timeout therefore leaves the survivor count unknown. The signal waits total
    ``term_wait_s + kill_wait_s`` and at most ``SWEEP_FREE_MAX_S`` more for a large
    actor, below ``SWEEP_TIMEOUT_S``; reaching that timeout
    can indicate an unresponsive host or uninterruptible target.
    """
    import subprocess

    script = sweep_script(
        config, host, all_loop_children=all_loop_children,
        grace_s=grace_s, dry_run=dry_run)
    try:
        result = runner(config, host, script, timeout=SWEEP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        print(f"    {host.name}: actor sweep did not finish within {SWEEP_TIMEOUT_S}s, so "
              "stray actor processes on this host are unaccounted for")
        return False
    except OSError as exc:
        print(f"    {host.name}: actor sweep unavailable ({exc})")
        return False
    return report_result(host, result, dry_run=dry_run)


def report_result(host: Any, result: Any, *, dry_run: bool = False) -> bool:
    """Print one host's sweep result; False when it failed or, outside a dry run, left a survivor.

    `lifecycle` also calls it on the sweep that `lifecycle_scripts` appends to
    each stop and start script.
    """
    stdout = getattr(result, "stdout", "") or ""
    stderr = (getattr(result, "stderr", "") or "").strip()
    code = int(getattr(result, "returncode", 0) or 0)
    try:
        summary = actor_reaper.parse_summary(stdout)
    except ValueError as exc:
        lines = stderr.splitlines() or stdout.splitlines()
        detail = lines[-1] if lines else "no output"
        print(f"    {host.name}: actor sweep FAILED ({exc}; exit {code}; "
              f"last output: {detail}), so stray actor processes on this host "
              "are unaccounted for")
        return False
    if summary is None:
        note = stderr.splitlines()[-1] if stderr else "no summary line"
        if _PREDATES_REAPER.search(note):
            # A mixed-version fleet during rollout must not fail `dgxm down`.
            # Only Python's own line for a package without the reaper module
            # counts: a reaper that cannot import its own parts, or a host
            # with no package at all, ran no sweep, so the host fails below.
            note = f"host package predates the actor sweep; {START}, which syncs it"
        elif code:
            if "No module named 'dgx_monarch'" in note:
                note = ("no dgx_monarch package where the sweep looks on that host; "
                        f"{START}, which syncs it, then rerun")
            print(f"    {host.name}: actor sweep FAILED (exit {code}: {note}), so stray "
                  "actor processes on this host are unaccounted for")
            return False
        print(f"    {host.name}: actor sweep skipped ({note})")
        return True
    note = actor_stop_accounting.ended_note(stdout)
    if note is not None:
        print(f"    {host.name}: {note}")
    print(f"    {host.name}: actor sweep {actor_reaper.summary_fields(summary)}")
    if summary["left"] and not dry_run:
        _say_left(f"    {host.name}", summary["left"], stderr)
    if code:
        note = stderr.splitlines()[-1] if stderr else "non-zero exit after the summary"
        print(f"    {host.name}: actor sweep FAILED (exit {code}: {note}), so stray "
              "actor processes on this host are unaccounted for")
    return not code and (dry_run or not summary["left"])


def _say_left(place: str, left: int, stderr: str) -> None:
    """Say of the actors that outlived a sweep which were not killed, are stuck in the kernel or are still ending."""
    unheld = [line for line in stderr.splitlines() if line.startswith(actor_reaper.UNHELD_PREFIX)]
    if unheld:
        print(f"{place}: {len(unheld)} actor process(es) were not killed, because that host "
              "could not open a handle on them (the reason is below); clear that, then run dgxm reap")
    stuck = [line for line in stderr.splitlines() if line.startswith(actor_reaper.STUCK_PREFIX)]
    if stuck:
        print(f"{place}: {len(stuck)} actor process(es) got SIGKILL and are stuck in the kernel; "
              "a reboot is the only remedy")
    ending = left - len(unheld) - len(stuck)
    if ending > 0:
        print(f"{place}: {ending} actor process(es) got SIGKILL and are still ending, which takes "
              "longer the more memory they hold; run dgxm reap again in a minute")


def reap_command(config: Any, *, dry_run: bool = False, grace_s: float = 0.0) -> bool:
    """Sweep every configured host and the local host once.

    A driver may not be a configured worker, and local-mode configurations have no
    workers. Skip the separate local pass only if a configured host is local.
    """
    from . import lifecycle
    from .lifecycle_host import refuse_local_other_account

    hosts = tuple(config.hosts) if config is not None else ()
    if config is not None and refuse_local_other_account(config):
        return False
    ok = True
    for host in hosts:
        ok &= sweep_host(
            config, host, runner=lifecycle.run_on_host,
            grace_s=grace_s, dry_run=dry_run)
    if not any(lifecycle._is_local(host) for host in hosts):
        told = io.StringIO()
        try:
            with contextlib.redirect_stderr(told):
                summary = actor_reaper.run_sweep(grace_s=grace_s, dry_run=dry_run)
        except actor_reaper.ParentUnreadable as exc:
            print(f"  local: actor sweep FAILED ({exc.strerror}, so whether a live owner holds "
                  "that actor is unknown; nothing was signalled), so stray actor processes on "
                  "this host are unaccounted for")
            return False
        except proc_identity.ProcListingError as exc:
            print(f"  local: actor sweep FAILED (cannot list the process table: {exc}), so "
                  "stray actor processes on this host are unaccounted for")
            return False
        print(f"  local: actor sweep {actor_reaper.summary_fields(summary)}")
        if summary["left"] and not dry_run:
            _say_left("  local", summary["left"], told.getvalue())
        print(told.getvalue(), end="", file=sys.stderr)
        ok = ok and (dry_run or not summary["left"])
    return ok
