"""Tell which driver started an actor, and whether this process table can answer for it; read only.

Every actor carries its driver's pid and start time (``DGXM_DRIVER``) and the
scope those numbers count in (``DGXM_DRIVER_BOOT``): the boot id of the
driver's box and the process namespace the driver ran in. A container with
process numbers of its own shares its host's boot id. With the boot id alone
the host looked a container's pid up in its own table, found nothing and took
a running driver for a dead one. So a marker is looked up only in the scope
that planted it; in any other it says nothing about its driver. One from
before 1.5.0 names no scope, and the sweep looks it up in any, as before.

One thing shows across namespaces: a process's status lists the number it has
in its own (``NSpid``), so a live parent that is the driver is known as that
whatever its number is here.

Standard library only: it runs on each Worker host. Nothing here signals anything.
"""
from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable
from typing import Any

from . import proc_identity as pi

# Planted beside DGXM_DRIVER by client_lease.plant_driver_marker.
DRIVER_BOOT_ENV = "DGXM_DRIVER_BOOT"


def scope(proc_root: str = pi.PROC_ROOT) -> str:
    """This process's boot id and process namespace, as ``<boot id>@pid:[<number>]``.

    The boot id alone on a kernel without process namespaces, which has no
    such link, and "" when the boot id cannot be read.
    """
    boot = pi.boot_id(proc_root)
    try:
        space = os.readlink(f"{proc_root}/self/ns/pid")
    except OSError:
        space = ""
    return f"{boot}@{space}" if boot and space else boot


def planted_scope(pid: int, proc_root: str = pi.PROC_ROOT) -> str | None:
    """The scope an actor's marker was planted in: "" when it names none, None when it cannot be read."""
    raw = pi._identity_bytes(pid, "environ", proc_root)
    if not raw:
        return None
    prefix = f"{DRIVER_BOOT_ENV}=".encode()
    return next((entry[len(prefix):].decode("utf-8", "replace")
                 for entry in raw.split(b"\0") if entry.startswith(prefix)), "")


def _own_number(pid: int, proc_root: str) -> int:
    """The number a process has in its own process namespace: the last one its status lists."""
    for line in (pi._read_text(f"{proc_root}/{pid}/status") or "").splitlines():
        if line.startswith("NSpid:"):
            last = line.split()[-1]
            return int(last) if last.isdigit() else pid
    return pid


def is_driver(parent: pi.ProcInfo, owner: tuple[int, int] | None, proc_root: str = pi.PROC_ROOT) -> bool:
    """Whether an actor's live parent is the very driver its marker names."""
    return owner is not None and owner == (_own_number(parent.pid, proc_root), parent.starttime)


def driver_alive(
    pid: int, owner: tuple[int, int] | None, here: str, proc_root: str = pi.PROC_ROOT,
) -> bool | None:
    """Whether the driver that actor ``pid`` names still runs; None when this table cannot tell.

    A driver from before 1.5.0 plants no scope, and its marker is looked up here as before.
    """
    if owner is None:
        return None
    planted = planted_scope(pid, proc_root)
    if planted is None or (planted and planted != here):
        return None
    return pi.alive(owner[0], owner[1], proc_root)


def tally(pids: Iterable[int], proc_root: str = pi.PROC_ROOT) -> dict[str, int]:
    """How many of these actors each driver started, by ``<pid>:<starttime>/<scope>``.

    Those whose marker is absent, incomplete or unreadable count under "".
    """
    names: Counter[str] = Counter()
    for pid in pids:
        owner, planted = pi.read_env_markers(pid, proc_root)[2], planted_scope(pid, proc_root)
        names[f"{owner[0]}:{owner[1]}/{planted}" if owner and planted else ""] += 1
    return dict(names)


def whole_tally(raw: Any, least: int) -> dict[str, int] | None:
    """A tally as a host sent it, or None unless it names every actor that host counted."""
    if not isinstance(raw, dict) or not all(
            isinstance(count, int) and not isinstance(count, bool) and count > 0 for count in raw.values()):
        return None
    return raw if sum(raw.values()) >= least else None


def started_by_others(counts: dict[str, int], proc_root: str = pi.PROC_ROOT) -> int:
    """How many actors of a tally another driver started that runs on this box now.

    Asked in the driver, whose own actors never count, nor do those of a
    driver that is gone, of another scope, or not named.
    """
    own, here = pi.parse_owner(pi.driver_identity(proc_root=proc_root)), scope(proc_root)
    if own is None or not here:
        return 0
    found = 0
    for name, count in counts.items():
        driver, _, planted = name.partition("/")
        owner = pi.parse_owner(driver)
        if (owner is not None and owner != own and planted == here
                and pi.alive_and_not_zombie(owner[0], owner[1], proc_root)):
            found += count
    return found
