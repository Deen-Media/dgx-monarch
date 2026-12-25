"""A gate ledger's directory: its links are followed once, then it is opened part by part.

ComfyUI hands out its output directory as it was configured, links included, and saves
through them, so each ``GateLedger`` follows them too, once. The walk that opens the
directory follows none, so a part that a link replaced afterwards is refused. Leaf module:
standard library only.
"""
from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable

# Empty 0o700 marker dirs persisted before ``os.mkdir`` and cleared after synced parent ``fsync``.
UNSYNCED_MARKER_PREFIX = ".dgxm_unsynced_"
_DIRECTORY = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_PASS_THROUGH = getattr(os, "O_PATH", 0)

# One opened part: its descriptor, and whether that descriptor can be locked and synced.
Opened = tuple[int, bool]


def real_directory(directory: str) -> str:
    """``directory`` with every link followed, except one that cannot be.

    The target of such a link may be on a disk that is not mounted. An append that
    followed it would make the missing folders on the disk below, so the path keeps that
    link, below the real folder that holds it, and the walk refuses it by name.

    A path that steps up from a folder that is not there is returned as given, and the walk
    refuses its "..". The system cannot follow it either, and ``realpath`` would drop both
    names and could then follow such a link.
    """
    part = directory or "."
    while not os.path.lexists(part) and part != (parent := os.path.dirname(part) or "."):
        part = parent
    below = directory[len(part):]
    if os.path.exists(part):
        return directory if os.pardir in below.split(os.sep) else os.path.realpath(directory)
    above, link = os.path.split(part)
    return os.path.join(os.path.realpath(above), link) + below


def _split(directory: str) -> tuple[str, list[str]]:
    raw = (directory or ".").replace(os.altsep, os.sep) if os.altsep else (directory or ".")
    if os.path.isabs(raw):
        drive, rest = os.path.splitdrive(raw)
        anchor, parts = ((drive + os.sep) if drive else os.sep), [p for p in rest.split(os.sep) if p and p != "."]
    else:
        anchor, parts = ".", [p for p in raw.split(os.sep) if p and p != "."]
    if any(p == ".." or p.startswith(UNSYNCED_MARKER_PREFIX) for p in parts):
        raise OSError(f"gate ledger directory {directory!r} contains a disallowed component")
    return anchor, parts


def pass_through(parent_fd: int | None, part: str) -> Opened:
    """Open ``part`` only to reach what is below it: that needs no right to list it."""
    return os.open(part, _DIRECTORY | _PASS_THROUGH, dir_fd=parent_fd), False


def open_part(parent_fd: int | None, part: str, *, last: bool) -> Opened:
    """Open ``part`` to lock and sync it, or only to pass through when it cannot be listed.

    An account may enter a folder it may not list (another owner's, mode 0711). Only the
    ``last`` part, the ledger's own directory, has to be readable: every append syncs it.
    """
    try:
        return os.open(part, _DIRECTORY, dir_fd=parent_fd), True
    except PermissionError:
        if last or not _PASS_THROUGH:
            raise
        return pass_through(parent_fd, part)


def _refused_link(parent_fd: int, part: str) -> str | None:
    """Why the walk stopped at ``part``, or None when ``part`` is no link."""
    try:
        if not stat.S_ISLNK(os.lstat(part, dir_fd=parent_fd).st_mode):
            return None
    except OSError:
        return None
    try:
        os.stat(part, dir_fd=parent_fd)
    except FileNotFoundError:
        return f"{part!r} is a link whose target is missing"
    except OSError as exc:
        return f"{part!r} is a link that cannot be followed: {exc.strerror}"
    return f"{part!r} is a link that appeared or changed after the ledger's path was read"


def walk(directory: str, step: Callable[[int, bool, str, bool], Opened]) -> int:
    """Open ``directory`` part by part; ``step`` opens one from its parent's descriptor."""
    anchor, parts = _split(directory)
    cur_fd, listable = open_part(None, anchor, last=not parts)
    try:
        for index, part in enumerate(parts, 1):
            try:
                next_fd, listable = step(cur_fd, listable, part, index == len(parts))
            except NotADirectoryError as exc:
                if (why := _refused_link(cur_fd, part)) is None:
                    raise
                raise NotADirectoryError(errno.ENOTDIR, why) from exc
            prev_fd, cur_fd = cur_fd, next_fd
            os.close(prev_fd)
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise
