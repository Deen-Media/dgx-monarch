"""Count each process's ESTABLISHED TCP sockets from procfs, passively.

Standard library only: ``proc_identity`` re-exports ``established_counts``
for the actor sweep, which runs on each Worker host.
"""
from __future__ import annotations

import os

_ESTABLISHED = "01"


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def _socket_inodes(pid: int, proc_root: str) -> set[str]:
    directory = f"{proc_root}/{pid}/fd"
    try:
        names = os.listdir(directory)
    except OSError:
        return set()
    inodes: set[str] = set()
    for name in names:
        try:
            target = os.readlink(f"{directory}/{name}")
        except OSError:
            continue
        if target.startswith("socket:[") and target.endswith("]"):
            inodes.add(target[len("socket:["):-1])
    return inodes


def _established_inodes(proc_root: str) -> set[str]:
    """Inodes of every ESTABLISHED TCP socket in the host's proc tables.

    Passive, like the LISTEN check in worker_health: connecting to a monarch
    port is not a harmless probe. Column 4 is the state and column 10 the
    inode.
    """
    inodes: set[str] = set()
    for table in ("net/tcp", "net/tcp6"):
        text = _read_text(f"{proc_root}/{table}")
        if not text:
            continue
        for line in text.splitlines()[1:]:
            fields = line.split()
            if len(fields) >= 10 and fields[3] == _ESTABLISHED:
                inodes.add(fields[9])
    return inodes


def established_counts(pids: list[int], proc_root: str) -> dict[int, int]:
    """ESTABLISHED socket count per pid, from one pass over the proc tables."""
    established = _established_inodes(proc_root)
    return {
        pid: len(_socket_inodes(pid, proc_root) & established)
        for pid in pids
    }
