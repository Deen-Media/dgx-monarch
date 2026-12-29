"""The driver's read-only ``--liveness`` answer: does this host still hold worker actors.

``actor_reaper`` re-exports it and runs it for ``--liveness``, and ``idle``
for ``--idle``. Standard
library only, like the reaper, since it runs on each Worker host. The scan
comes from ``actor_reaper`` at call time.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from .. import worker_proc_id
from . import actor_ledger, driver_marker, fleet_placement
from . import proc_identity as pi

LIVENESS_SCHEMA = 1
LIVENESS_MAX_PIDS = 32

# What ``idle`` answers, in one word.
IDLE = "idle"      # no actor runs on this host
IN_USE = "in-use"  # one does, whoever started it
UNREAD = "unread"  # it could not be told


def idle(**where: Any) -> str:
    """Whether a Worker restart the driver makes by itself may stop this host's Worker: only on ``idle``."""
    answer = liveness(**where)
    if answer["actors"] or answer["ledger_rows_alive"]:
        return IN_USE
    return UNREAD if answer["unreadable"] or answer["ledger_unreadable"] else IDLE


def _ledger_unreadable(ledger_file: str | None, proc_root: str) -> bool:
    """Whether this boot's actor record is there but not whole, so an actor in it may go unnamed.

    A missing record is normal, and one from before a reboot names nothing that runs.
    """
    try:
        with open(ledger_file or actor_ledger.ledger_path(), encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        return False
    except (OSError, ValueError, RecursionError):
        return True
    boot, running = raw.get("boot_id") if isinstance(raw, dict) else None, pi.boot_id(proc_root)
    if not isinstance(boot, str) or not boot or not running:
        return True
    if boot != running:
        return False
    actors = raw.get("actors")
    return (raw.get("version") != actor_ledger.LEDGER_VERSION or not isinstance(actors, list)
            or any(actor_ledger._coerce_row(row) is None for row in actors))


_PF_KTHREAD = 0x00200000  # the kernel's own flag, in the flags field of /proc/<pid>/stat


def _kernel_thread(pid: int, proc_root: str) -> bool:
    """Whether the kernel marks ``pid`` as its own thread. A number says nothing: in a container pid 2 can be anyone's."""
    fields = (pi._read_text(f"{proc_root}/{pid}/stat") or "").rpartition(")")[2].split()
    return len(fields) > 6 and fields[6].isdigit() and bool(int(fields[6]) & _PF_KTHREAD)


def liveness(
    *,
    proc_root: str = pi.PROC_ROOT,
    ledger_file: str | None = None,
    uid: int | None = None,
    self_pid: int | None = None,
    loop_addresses: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Report whether this host still holds worker actors, without signals or smaps.

    Count every actor regardless of provenance or address attribution: an orphan
    may have lost both and must still block driver replacement. Disable the marker
    requirement so unreadable environments or missing ledger rows cannot hide
    actors; return the stricter count separately as ``actors_marked``.

    Unidentifiable processes count as unreadable, so the caller reports unknown
    rather than gone. This includes empty cmdline/environ reads and sufficiently
    large processes with a refused environ read and no Python module in argv
    (``proc_identity.unreadable_to_us``).

    ``drivers`` says who started the counted ones (``driver_marker.tally``). It
    takes nothing off the counts: only the asking driver can tell which of
    those drivers still runs, and an automatic restart must see their actors.
    """
    from . import actor_reaper

    uid = os.getuid() if uid is None else uid
    self_pid = os.getpid() if self_pid is None else self_pid
    # One scan gives both `actors` and `actors_marked`; a second scan would
    # double every procfs read on a starved host. A zombie whose thread group
    # is empty is not an actor here: it has released every page, so counting
    # one would answer alive. A zombie leader whose other threads still run
    # holds every page, so it stays (proc_identity.zombie_group).
    actors = [proc for proc in actor_reaper.scan(
        proc_root=proc_root, ledger_file=ledger_file, uid=uid,
        self_pid=self_pid, loop_addresses=loop_addresses,
        require_marker=False, sizes=False)
        if pi.zombie_group(proc.pid, proc_root) in (None, "threads")]
    # A cluster probe leaves out what is positively another program's (fleet_placement).
    keys = list(actor_reaper._ledger_rows(actor_ledger.read_ledger(ledger_file, proc_root=proc_root)))
    foreign = [proc for proc in actors if loop_addresses and fleet_placement.foreign(proc, keys, proc_root)]
    actors = [proc for proc in actors if proc not in foreign]
    marked = sum(1 for proc in actors if proc.strictly_marked)
    actor_pids = {proc.pid for proc in actors}
    placed = actor_pids | {proc.pid for proc in foreign}

    excluded = {self_pid, 1, 0, *pi.ancestry(self_pid, proc_root)}
    zombies = unreadable = 0
    boot = pi.boot_id(proc_root)
    # Each live Worker loop's listener generation (worker_proc_id.derive's first 12 digits),
    # for failed_bring_up; None whenever one cannot be named, so a list is never short.
    loops: list[str] | None = [] if boot else None
    for pid in pi.iter_pids(proc_root):
        if pid in excluded:
            continue
        proc_uid = pi.read_uid(pid, proc_root)
        if proc_uid is not None and proc_uid != uid:
            continue
        stat = pi.read_stat(pid, proc_root)
        if stat is None or proc_uid is None:
            if pi.stat_unreadable_for_uid(pid, uid, proc_uid, proc_root):
                unreadable += 1
            continue
        empty = pi.reads_empty(pid, proc_root)
        if empty and _kernel_thread(pid, proc_root):
            continue  # an account that is root owns these: no command line by nature, and never an actor
        group = pi.zombie_group(pid, proc_root)
        if group is not None:
            info = pi.proc_info(pid, proc_root)
            ours = empty or (info is not None and info.marked)
            if group == "gone":
                zombies += int(ours)
            elif ours and pid not in placed:
                # A leader that exited while its other threads run and that no
                # thread's entry identifies, or a group that will not read: it
                # may still hold every page, so the host answers unknown, never gone.
                unreadable += 1
            continue
        if loops is not None and pi.loop_argv_address(pi.read_argv(pid, proc_root)) is not None:
            loops = [*loops, worker_proc_id.derive(boot, pid, stat[1])[:12]] if stat[1] > 0 else None
        if pi.unreadable_to_us(pid, stat[1], empty, proc_root):
            unreadable += 1

    ledger = actor_ledger.read_ledger(ledger_file, proc_root=proc_root)
    rows_alive = [row["pid"] for row in ledger.get("actors") or []
                  if pi.alive(row["pid"], row["starttime"], proc_root)]
    written = float(ledger.get("written_at") or 0.0)
    loop = ledger.get("loop")
    loop_alive: bool | None = None
    if isinstance(loop, dict):
        # The loop record passes through unvalidated; Infinity reads as None here.
        loop_pid = actor_ledger.ledger_int(loop.get("pid") or 0)
        loop_start = actor_ledger.ledger_int(loop.get("starttime") or 0)
        if loop_pid is not None and loop_start is not None:
            loop_alive = pi.alive(loop_pid, loop_start, proc_root)
            named = loop_alive and boot and loop_start > 0 and worker_proc_id.derive(boot, loop_pid, loop_start)[:12]
            loops = loops if not loop_alive or named in (loops or ()) else None  # a live loop argv missed
    return {
        "schema": LIVENESS_SCHEMA,
        "actors": len(actors),
        "actors_marked": marked,
        # Every own-uid zombie whose thread group is empty, not only actor
        # zombies: the kernel frees its mm, so both reads come back empty and
        # nothing identifies it any more. A stray zombie from an unrelated
        # command raises this count. A zombie leader with live threads counts
        # in `unreadable` (or `actors`) instead.
        "zombies": zombies,
        "unreadable": unreadable,
        "ledger_rows_alive": len(rows_alive),
        "drivers": driver_marker.tally(actor_pids.union(rows_alive), proc_root),
        "ledger_unreadable": _ledger_unreadable(ledger_file, proc_root),
        "ledger_boot_ok": bool(boot) and str(ledger.get("boot_id", "")) == boot,
        # Age of the tracker's last write. Negative when no ledger has been
        # written at all, which is not the same as an old one.
        "ledger_age_s": (round(max(time.time() - written, 0.0), 1)
                         if written > 0 else -1.0),
        "loop_alive": loop_alive,
        "loop_gens": loops,
        "pids": [
            {"pid": proc.pid, "provenance": proc.provenance,
             "argv_tail": proc.argv_tail}
            for proc in actors[:LIVENESS_MAX_PIDS]
        ],
        # Another Monarch program's processes, which this answer leaves out; never signalled.
        "foreign": [{"pid": proc.pid, "ppid": proc.ppid, "argv_tail": proc.argv_tail}
                    for proc in foreign[:LIVENESS_MAX_PIDS]],
    }
