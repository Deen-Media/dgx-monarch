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


_V1_UNLIMITED = 1 << 60


def _v1_headroom(lines: list[str], root: str) -> int | None:
    entry = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            entry = parts
            break
    if entry is None:
        return None
    controllers, rel = entry[1], entry[2].strip().lstrip("/")
    mem_root = os.path.join(root, controllers)
    if not os.path.isdir(mem_root):
        mem_root = os.path.join(root, "memory")
    path, least = os.path.join(mem_root, rel), None
    while True:
        current = _cgroup_number(os.path.join(path, "memory.usage_in_bytes"))
        limit = _cgroup_number(os.path.join(path, "memory.limit_in_bytes"))
        if limit is not None and current is not None and limit < _V1_UNLIMITED:
            room = max(0, limit - current)
            least = room if least is None else min(least, room)
        if os.path.normpath(path) == os.path.normpath(mem_root) or path in ("", os.sep):
            return least
        path = os.path.dirname(path)


def _v2_headroom(lines: list[str], root: str) -> int | None:
    entry = next((line for line in lines if line.startswith("0::")), None)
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


def cgroup_headroom(proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> int | None:
    """The least room under any cgroup v2 or v1 memory limit on this process, in bytes."""
    try:
        with open(proc_cgroup) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    rooms = [room for room in (_v2_headroom(lines, root), _v1_headroom(lines, root)) if room is not None]
    return min(rooms) if rooms else None
