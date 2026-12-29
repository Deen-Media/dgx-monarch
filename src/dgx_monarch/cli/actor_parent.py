"""Find a candidate actor's parent before the reaper decides who can still stop it.

Standard library only, like ``actor_reaper``, which runs on each Worker host.
"""
from __future__ import annotations

import os
from dataclasses import replace

from . import proc_identity as pi


class ParentUnreadable(pi.ProcListingError):
    """An actor's parent exists but its process entry could not be read.

    Whether a live owner can still stop that actor is then unknown, so a
    sweep signals nothing and the host reports its actors unaccounted for.
    It is a ``ProcListingError``: every caller that already refuses an
    unlistable process table refuses this the same way.
    """

    def __init__(self, pid: int, ppid: int) -> None:
        super().__init__(0, f"the parent {ppid} of actor {pid} could not be read")


def settle_parent(
    info: pi.ProcInfo, procs: dict[int, pi.ProcInfo], proc_root: str,
) -> tuple[pi.ProcInfo, pi.ProcInfo | None, bool]:
    """Return ``(info, parent, unread)`` for one candidate.

    The scan leaves out any process whose stat it could not read, so a parent
    missing from it either exited or could not be read, and those differ. A
    parent that exits has its children reparented at once, so the actor's own
    stat, read again, names its new parent; one whose entry still answers to
    the old parent means that parent is there and unreadable (``unread``), and
    so does an actor whose own entry is there but will not read.
    ``parent`` is None only for an actor reparented to init or itself gone.
    """
    if info.ppid <= 1 or info.ppid in procs:
        return info, procs.get(info.ppid), False
    stat = pi.read_stat(info.pid, proc_root)
    if stat is None and os.path.lexists(f"{proc_root}/{info.pid}"):
        return info, None, True  # the actor is still there: a read that failed is no exit
    if stat is None or stat[1] != info.starttime:
        # The actor itself is gone; the check before any signal drops it.
        return info, None, False
    if stat[0] == info.ppid:
        return info, None, True
    moved = replace(info, ppid=stat[0])
    if stat[0] <= 1:
        return moved, None, False
    parent = pi.proc_info(stat[0], proc_root)
    return moved, parent, parent is None
