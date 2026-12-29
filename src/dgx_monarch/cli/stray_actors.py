"""Find actor processes under a live Worker loop whose spawning driver is gone; read only.

The actor sweep and doctor's orphan row class every child of a live Worker loop
as the loop's (``actor_reaper.LOOP_CHILD``): Monarch's host agent and the client
lease look after it. A failed bring-up whose spawn was still queued in a frozen
loop breaks that: the spawn lands when the loop resumes, no client ever leases
the process, and it ran on after ComfyUI exited, which no row reported (on the
pair, two processes ten minutes later). Such a process still carries the
driver marker it was started with (``DGXM_DRIVER``, the driver's pid and start
time) and the scope it was planted in (``DGXM_DRIVER_BOOT``, the boot id and
process namespace that ran that driver; ``driver_marker``). A pid and start
time name a process only in that scope, so only a doctor there judges the
marker: on this box from its own process table, on every other host from the
loop children doctor's per-host probe lists. For a driver in a container that
is a doctor in that container, which reads its own host as another. A marker
of another scope, or none, says nothing. Nothing here signals anything;
``dgxm restart`` ends them with their loop. A killed ComfyUI leaves strays too:
its leased actors, which exit when their lease runs out. One never leased exits
at its first-lease deadline (``actor_lifetime.NO_FIRST_LEASE``) unless an older
Worker package set it up (the deadline stands down once the pack runs) or an
older driver started it (the old start command arms none).
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from . import driver_marker
from . import proc_identity as pi
from .driver_marker import DRIVER_BOOT_ENV as DRIVER_BOOT_ENV
from .probe_certainty import WARN

ROW_NAME = "stray actor procs"
PROBE_PREFIX = "dgxm_loop_child_owners="

# Prints one line: the host's scope (driver_marker.scope, said again here), then
# every actor process of this user whose parent is a Worker loop, as
# "<pid>/<DGXM_DRIVER>/<DGXM_DRIVER_BOOT>" ("none" for a variable the process
# lacks, "unread" for an environ that would not read). Standard library only: it
# runs under each host's Worker Python.
_PROBE_BODY = '''
def _stray_children():
    import os as _os
    def _read(path, mode="rb"):
        with open(path, mode) as handle:
            return handle.read()
    def _argv(pid):
        try:
            raw = _read("%s/%s/cmdline" % (_stray_proc, pid))
        except OSError:
            return []
        return [part.decode("utf-8", "replace") for part in raw.split(b"\\0") if part]
    def _runs(argv, module):
        return any(argv[i] == "-m" and argv[i + 1] == module for i in range(len(argv) - 1))
    try:
        boot = _read(_stray_proc + "/sys/kernel/random/boot_id", "r").strip() or "unread"
    except OSError:
        boot = "unread"
    try:
        boot += "@" + _os.readlink(_stray_proc + "/self/ns/pid")
    except OSError:
        pass
    found = []
    for name in _os.listdir(_stray_proc):
        if not name.isdigit():
            continue
        try:
            if _os.stat("%s/%s" % (_stray_proc, name)).st_uid != _os.getuid():
                continue
            # Bytes: the kernel cuts a process name at 15 bytes, which can split a character.
            parent = _read("%s/%s/stat" % (_stray_proc, name)).rpartition(b")")[2].split()[1].decode()
        except (OSError, IndexError):
            continue
        if not _runs(_argv(name), _stray_actor) or not _runs(_argv(parent), _stray_loop):
            continue
        owner, owner_boot = "none", "none"
        try:
            for entry in _read("%s/%s/environ" % (_stray_proc, name)).split(b"\\0"):
                text = entry.decode("utf-8", "replace")
                if text.startswith(_stray_owner):
                    owner = text[len(_stray_owner):] or "none"
                elif text.startswith(_stray_boot):
                    owner_boot = text[len(_stray_boot):] or "none"
        except OSError:
            owner = owner_boot = "unread"
        found.append("%s/%s/%s" % (name, owner, owner_boot))
    print(_stray_prefix + "boot=" + boot + " " + ",".join(found))
try:
    _stray_children()
except Exception:
    print(_stray_prefix + "unread")
'''


def probe_source(proc_root: str = pi.PROC_ROOT) -> str:
    """The snippet doctor's per-host heredoc runs, with its names set in the header."""
    return (
        f"_stray_proc = {proc_root!r}\n"
        f"_stray_prefix = {PROBE_PREFIX!r}\n"
        f"_stray_actor = {pi.ACTOR_MODULE!r}\n"
        f"_stray_loop = {pi.LOOP_MODULE!r}\n"
        f"_stray_owner = {pi.DRIVER_ENV_MARKER!r}\n"
        f"_stray_boot = {DRIVER_BOOT_ENV + '='!r}\n"
    ) + _PROBE_BODY


PROBE_SOURCE = probe_source()


def _row(name: str, where: str, pids: Iterable[int | str]) -> tuple[str, str, str]:
    shown = [str(pid) for pid in pids]
    return (WARN, name, (
        f"{len(shown)} actor process(es) under a live Worker loop on {where} were started by a "
        f"driver that is gone (pids {', '.join(shown[:6])}): a ComfyUI that was killed leaves "
        "them, and so does a bring-up that failed while a Worker loop was frozen. One its driver "
        "leased exits when that lease runs out; one it never leased exits at its first-lease "
        "deadline, unless an older Worker package set it up or an older driver started it: those "
        "have none. `dgxm restart` ends them all now, and every other render on these Workers "
        "with them, so finish those first"))


def host_rows(host_name: str, lines: list[str], *,
              proc_root: str = pi.PROC_ROOT) -> list[tuple[str, str, str]]:
    """Doctor's stray row for one host, from the line its probe printed.

    A host whose scope is this process's own is this box, and local_rows
    reports it. A missing line says nothing: that host's env row already names
    a check that failed. Neither does an unread one, which a process table that
    cannot be listed leaves behind.
    """
    here = driver_marker.scope(proc_root)
    line = next((entry for entry in lines if entry.startswith(PROBE_PREFIX)), "")
    head, _sep, items = line[len(PROBE_PREFIX):].partition(" ")
    if not here or not head.startswith("boot=") or head == f"boot={here}":
        return []
    found = []
    for item in filter(None, items.split(",")):
        parts = item.split("/")
        if len(parts) != 3 or not parts[0].isdigit() or parts[2] != here:
            continue
        owner = pi.parse_owner(parts[1])
        if owner is not None and not pi.alive(owner[0], owner[1], proc_root):
            found.append(parts[0])
    return [_row(f"{host_name} {ROW_NAME}", host_name, found)] if found else []


def local_rows() -> list[tuple[str, str, str]]:
    """Doctor's stray row for this box."""
    found = strays()
    return [_row(ROW_NAME, "this box", (proc.pid for proc in found))] if found else []


def strays(*, proc_root: str = pi.PROC_ROOT, ledger_file: str | None = None,
           uid: int | None = None, self_pid: int | None = None) -> tuple[Any, ...]:
    """This box's loop children whose driver, run in this very scope, is gone."""
    from . import actor_reaper

    here = driver_marker.scope(proc_root)
    found = []
    for proc in actor_reaper.scan(proc_root=proc_root, ledger_file=ledger_file, uid=uid,
                                  self_pid=self_pid, sizes=False):
        if proc.provenance != actor_reaper.LOOP_CHILD:
            continue
        _bootstrap, _owned, owner = pi.read_env_markers(proc.pid, proc_root)
        if owner is None or not here or driver_marker.planted_scope(proc.pid, proc_root) != here:
            continue
        if not pi.alive(owner[0], owner[1], proc_root):
            found.append(proc)
    return tuple(found)
