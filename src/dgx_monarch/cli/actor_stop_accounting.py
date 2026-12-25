"""Count the actors that end with a stopped Worker, apart from those its sweep reaps.

Stopping the Worker unit ends its whole control group, so the sweep after the
stop finds none of the actors that were in it and rightly reports zero. The
stop script therefore names the actors before the stop (``identities``) and
counts, before the sweep signals anything, how many of those are gone
(``ended``). Standard library only: it runs on each Worker host. Neither read
signals anything.
"""
from __future__ import annotations

import os
import re

from . import proc_identity as pi

UNKNOWN = "unknown"
NONE = "-"
ENDED_PREFIX = "STOP_ACTORS"
_IDENTITIES = re.compile(r"[1-9][0-9]*:[0-9]+(?:,[1-9][0-9]*:[0-9]+)*")
_ENDED = re.compile(rf"{ENDED_PREFIX} ended=(unknown|0|[1-9][0-9]*)")


def identities(
    *,
    proc_root: str = pi.PROC_ROOT,
    ledger_file: str | None = None,
    uid: int | None = None,
    self_pid: int | None = None,
    loop_addresses: tuple[str, ...] = (),
) -> str:
    """Name the actors a stop can end now, as ``pid:starttime,...``.

    That is what the sweep after the stop would select, and each actor it would
    hold whose parent is a Worker loop on any address: the unit is stopped by
    name, also while its loop still runs on an address the config no longer
    has. Naming one that then survives is harmless, as only those gone count.
    ``-`` means none. ``unknown`` means that a process of this account, or the
    parent of an actor, could not be read, or that an actor started meanwhile,
    so a count could be short.
    """
    from . import actor_reaper

    try:
        found = actor_reaper.scan(
            proc_root=proc_root, ledger_file=ledger_file, uid=uid, self_pid=self_pid,
            loop_addresses=loop_addresses, sizes=False)
        live = actor_reaper.liveness(
            proc_root=proc_root, ledger_file=ledger_file, uid=uid, self_pid=self_pid,
            loop_addresses=loop_addresses)
    except OSError:
        return UNKNOWN
    if live["unreadable"] or live["actors_marked"] > len(found) or any(proc.parent_unread for proc in found):
        return UNKNOWN
    named = [proc for proc in found if proc.provenance != actor_reaper.HELD
             or pi.loop_argv_address(pi.read_argv(proc.ppid, proc_root)) is not None]
    return ",".join(f"{proc.pid}:{proc.starttime}" for proc in named) or NONE


def ended(named: str, *, proc_root: str = pi.PROC_ROOT) -> int | None:
    """Count the named actors that are gone or exiting; None when that cannot be told.

    A named process was an actor before the stop. One that keeps its start time
    but whose command line and environment read empty is freeing its memory: it
    can only be exiting, and the sweep no longer sees an actor in it.
    """
    if named == NONE:
        return 0
    if _IDENTITIES.fullmatch(named) is None:
        return None
    gone = 0
    for item in named.split(","):
        pid, starttime = (int(part) for part in item.split(":"))
        if pi.alive_and_not_zombie(pid, starttime, proc_root) and not pi.reads_empty(pid, proc_root):
            continue
        if pi.read_stat(pid, proc_root) is None and os.path.lexists(os.path.join(proc_root, str(pid))):
            return None
        gone += 1
    return gone


def format_ended(count: int | None) -> str:
    return f"{ENDED_PREFIX} ended={UNKNOWN if count is None else count}"


def ended_note(text: str) -> str | None:
    """Say what a stop's output counted; None when it counted nothing or predates the count."""
    counts = [match.group(1) for line in text.splitlines() if (match := _ENDED.fullmatch(line))]
    if not counts or counts == ["0"]:
        return None
    if len(counts) != 1 or counts[0] == UNKNOWN:
        return ("how many actors ended with the Worker service is unknown, as a process on that host "
                "could not be read; the sweep below counts only what it found after the stop")
    return f"{counts[0]} actor process(es) ended with the Worker service"
