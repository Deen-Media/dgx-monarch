"""The room a cgroup v2 memory limit leaves this process, for the make-room step (context_room).

The product sets no memory limit on its units, but an operator can add
``MemoryMax=`` or ``MemoryHigh=`` or run the Worker in a container, and the
kernel then reclaims or kills a process that writes past the limit whatever
the host has free.
"""
from __future__ import annotations

import os


def _cgroup_number(path: str) -> int | None:
    """A cgroup v2 memory file as bytes; None for "max" or a file that cannot be read."""
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def cgroup_headroom(proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> int | None:
    """The least room under any memory limit on this process's cgroup or above it, in bytes.

    Each level's ``memory.max`` and ``memory.high`` less its
    ``memory.current``. None where no level sets a limit or the files cannot
    be read.
    """
    try:
        with open(proc_cgroup) as f:
            entry = next((line for line in f if line.startswith("0::")), None)
    except OSError:
        return None
    if entry is None:
        return None
    path, least = os.path.join(root, entry[3:].strip().lstrip("/")), None
    while True:
        current = _cgroup_number(os.path.join(path, "memory.current"))
        for name in ("memory.max", "memory.high"):
            limit = _cgroup_number(os.path.join(path, name))
            if limit is not None and current is not None:
                least = max(0, limit - current) if least is None else min(least, max(0, limit - current))
        if os.path.normpath(path) == os.path.normpath(root) or path in ("", os.sep):
            return least
        path = os.path.dirname(path)
