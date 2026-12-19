"""Tell a cluster fleet's actor processes from another Monarch program's; read only.

The liveness question (``actor_reaper.liveness``) counted every own-user Monarch
actor process on a host. Another Monarch program of the same user (a CPU test
run, a second tool) then kept the host "alive" after the fleet's own processes
were gone: on the pair a test run's two actors held a stop to its bound (123.9 s
where the proof would have ended it near 99 s), and a poisoned session never
lifts that way. A cluster fleet's processes are spawned by its Worker loop, so
when the probe names the fleet's loop addresses a process is left out only
when it is POSITIVELY another program's, which takes every one of:

- its parent is alive and readable, and no process on its chain of ancestors is
  a Worker loop (any address: a loop started before a cluster.toml edit still
  spawned this fleet; the whole chain, so a shell between loop and actor is
  allowed for);
- it was not adopted: its session and its parent's both read, and are equal. An
  actor its loop left behind is reparented to the user manager or init, in
  another session; a process a program forks keeps that program's session;
- it has no row in this host's actor ledger, the loop-side record of the
  loop's descendants by pid and start time.

Whatever cannot be read on that path counts, as before: an unknown is never
read as gone. A scan with no loop address (a local fleet, whose actors are the
driver's own children) counts every process, since no parent rule tells them
from another program's. Nothing here signals anything.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from . import proc_identity as pi

# A chain longer than this is not walked further and the process counts.
_MAX_DEPTH = 64


def adopted(info: pi.ProcInfo, proc_root: str) -> bool:
    """True when a subreaper adopted this process, so its spawner is gone.

    If neither process called ``setsid`` after the fork, a parent in another
    session did not spawn this one (``proc_identity.read_session``). Both
    readings must succeed: an unreadable session is not evidence of anything,
    and this decides whether a process may be signalled.
    """
    child = pi.read_session(info.pid, proc_root)
    parent = pi.read_session(info.ppid, proc_root)
    return child is not None and parent is not None and child != parent


def _under_a_loop_or_unplaceable(pid: int, proc_root: str) -> bool:
    """Whether some ancestor of ``pid`` is a Worker loop, or the chain cannot be read to its end."""
    seen: set[int] = set()
    current = pid
    for _depth in range(_MAX_DEPTH):
        stat = pi.read_stat(current, proc_root)
        if stat is None:
            return True
        parent = stat[0]
        if parent <= 1:
            return False
        if parent in seen:
            return True
        seen.add(parent)
        argv = pi.read_argv(parent, proc_root)
        if not argv or pi.read_stat(parent, proc_root) is None:
            return True
        if pi.loop_argv_address(argv) is not None:
            return True
        current = parent
    return True


def foreign(proc: Any, ledger_keys: Iterable[tuple[int, int]], proc_root: str) -> bool:
    """Whether this actor process is positively another program's (the module docstring)."""
    pid, starttime, ppid = int(proc.pid), int(proc.starttime), int(proc.ppid)
    if (pid, starttime) in set(ledger_keys) or ppid <= 1:
        return False
    if pi.read_stat(ppid, proc_root) is None or not pi.read_argv(ppid, proc_root):
        return False
    child_session, parent_session = pi.read_session(pid, proc_root), pi.read_session(ppid, proc_root)
    if child_session is None or parent_session is None or child_session != parent_session:
        return False
    return not _under_a_loop_or_unplaceable(pid, proc_root)
