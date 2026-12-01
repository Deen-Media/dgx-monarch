"""Find actor processes under a live Worker loop whose spawning driver is gone; read only.

The actor sweep and doctor's orphan row class every child of a live Worker loop
as the loop's (``actor_reaper.LOOP_CHILD``): Monarch's host agent and the client
lease look after it. A failed bring-up whose spawn was still queued in a frozen
loop breaks that: the spawn lands when the loop resumes, no client ever leases
the process, and it ran on after ComfyUI exited, which no row reported (leg U1
on the pair, two processes ten minutes later). Such a process still carries the
driver marker it was started with (``DGXM_DRIVER``, the driver's pid and start
time), so on the box that ran that driver a marker naming a process that is
gone shows it. Only that box can tell: another box's process table does not
hold the driver. Nothing here signals anything; ``dgxm restart`` ends them with
their loop, and each also exits by itself at its first-lease deadline
(``actor_lifetime.NO_FIRST_LEASE``).
"""
from __future__ import annotations

from . import actor_reaper
from . import proc_identity as pi


def strays(*, proc_root: str = pi.PROC_ROOT, ledger_file: str | None = None,
           uid: int | None = None, self_pid: int | None = None) -> tuple[actor_reaper.ActorProc, ...]:
    """This box's loop children whose driver marker names a process that is gone."""
    found = []
    for proc in actor_reaper.scan(proc_root=proc_root, ledger_file=ledger_file, uid=uid,
                                  self_pid=self_pid, sizes=False):
        if proc.provenance != actor_reaper.LOOP_CHILD:
            continue
        _bootstrap, _owned, owner = pi.read_env_markers(proc.pid, proc_root)
        if owner is not None and not pi.alive(owner[0], owner[1], proc_root):
            found.append(proc)
    return tuple(found)
