"""The room a cgroup memory limit leaves this process, for the make-room step (context_room).

The product sets no memory limit on its units, but an operator can add
``MemoryMax=`` or ``MemoryHigh=`` or run the Worker in a container, and the
kernel then reclaims or kills a process that writes past the limit whatever
the host has free. Both hierarchies count, at this process's level and every
level above it: cgroup v2 (``memory.max`` and ``memory.high`` against
``memory.current``) and v1, alone or beside v2 on a hybrid host
(``memory.limit_in_bytes`` against ``memory.usage_in_bytes``).

"max", and a limit file that does not exist, set no limit. A limit that cannot
be known leaves no room: a file that exists but cannot be read or holds no byte
count, a set finite limit whose usage file is missing, unreadable or holds no
byte count, or a ``/proc/self/cgroup`` that cannot be read. The room is then 0,
so the step writes nothing, and one WARNING names the file.
"""
from __future__ import annotations

import os

from ..log import get_logger

log = get_logger(__name__)

_V1_UNLIMITED = 1 << 60
_WARNED: set[str] = set()  # proc lifetime: each reason a limit cannot be known is logged once


class _UnknownLimit(Exception):
    """A cgroup memory file that exists but cannot be read or parsed."""


def _read(path: str) -> str | None:
    """The file's text; None where it does not exist."""
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _UnknownLimit(f"{path} could not be read ({exc.strerror or exc})") from exc


def _cgroup_number(path: str, *, allow_max: bool = True) -> int | None:
    """A cgroup limit file as bytes; None when absent or (if allowed) ``max``."""
    text = _read(path)
    if text is None:
        return None
    stripped = text.strip()
    if allow_max and stripped == "max":
        return None
    if not stripped.isdigit():
        raise _UnknownLimit(f"{path} holds {stripped[:40]!r}, not a byte count")
    return int(stripped)


def _usage_bytes(path: str) -> int:
    """Current usage bytes beside a set finite limit; raises when absent or malformed."""
    text = _read(path)
    if text is None:
        raise _UnknownLimit(f"{path} is missing beside a set memory limit")
    stripped = text.strip()
    if not stripped.isdigit():
        raise _UnknownLimit(f"{path} holds {stripped[:40]!r}, not a byte count")
    return int(stripped)


def _safe_cgroup_path(root: str, rel: str) -> tuple[str, str]:
    """Return ``(norm_root, target_path)`` within ``root`` or raise ``_UnknownLimit``."""
    parts = [part for part in rel.strip().split("/") if part and part != "."]
    if any(part == ".." for part in parts):
        raise _UnknownLimit(f"cgroup path {rel!r} contains '..'")
    norm_root = os.path.normpath(root)
    return norm_root, os.path.join(norm_root, *parts) if parts else norm_root


def _least(least: int | None, limit: int, path: str, usage_name: str) -> int:
    """The room under ``limit`` at this level, against the least found below it."""
    current = _usage_bytes(os.path.join(path, usage_name))
    room = max(0, limit - current)
    return room if least is None else min(least, room)


def _v1_headroom(lines: list[str], root: str) -> int | None:
    entry = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            entry = parts
            break
    if entry is None:
        return None
    controllers, rel = entry[1], entry[2]
    mem_root = os.path.join(root, controllers)
    if not os.path.isdir(mem_root):
        mem_root = os.path.join(root, "memory")
    norm_root, path = _safe_cgroup_path(mem_root, rel)
    least: int | None = None
    while True:
        limit = _cgroup_number(os.path.join(path, "memory.limit_in_bytes"), allow_max=False)
        if limit is not None and limit < _V1_UNLIMITED:
            least = _least(least, limit, path, "memory.usage_in_bytes")
        if os.path.normpath(path) == norm_root or path in ("", os.sep):
            return least
        path = os.path.dirname(path)


def _v2_headroom(lines: list[str], root: str) -> int | None:
    entry = next((line for line in lines if line.startswith("0::")), None)
    if entry is None:
        return None
    norm_root, path = _safe_cgroup_path(root, entry[3:])
    least: int | None = None
    while True:
        limits = [_cgroup_number(os.path.join(path, name)) for name in ("memory.max", "memory.high")]
        set_limits = [limit for limit in limits if limit is not None]
        if set_limits:
            least = _least(least, min(set_limits), path, "memory.current")
        if os.path.normpath(path) == norm_root or path in ("", os.sep):
            return least
        path = os.path.dirname(path)


def cgroup_headroom(proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> int | None:
    """The least room under any cgroup v2 or v1 memory limit on this process, in bytes.

    None where no limit is set; 0 where a limit cannot be known (module docstring).
    """
    try:
        text = _read(proc_cgroup)
        if text is None:
            return None
        lines = text.splitlines()
        rooms = [room for room in (_v2_headroom(lines, root), _v1_headroom(lines, root)) if room is not None]
    except _UnknownLimit as unknown:
        reason = str(unknown)
        if reason not in _WARNED:
            _WARNED.add(reason)
            log.warning("the Worker cannot tell its cgroup memory limit: %s; it takes no memory to make "
                        "room for its GPU context", reason)
        return 0
    return min(rooms) if rooms else None
