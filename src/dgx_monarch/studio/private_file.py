"""Owner-only files the companion reads, writes, replaces and removes.

Every write goes to a new O_EXCL, O_NOFOLLOW, mode 0600 inode. A file the
companion read earlier is replaced or removed only while the entry at its
path is still that file with that content: the entry first moves to a
private name beside it, and an entry that turns out to be another file goes
back by link, which replaces nothing. Standard library only, so the
aiohttp-free CLI can import it.
"""
from __future__ import annotations

import errno
import os
import secrets
import stat
from contextlib import suppress
from pathlib import Path

# The errors os.link gives where the file system has no hard links.
_NO_LINK = frozenset({errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK})


class EntryChanged(Exception):
    """The entry at path was not the file read earlier, so nothing replaced or removed it.

    ``kept`` is None when that entry is back at path, or its private name
    when it could not go back: another entry took the path meanwhile, or the
    file system has no hard links.
    """

    def __init__(self, path: Path, kept: Path | None) -> None:
        super().__init__(f"{path} changed" if kept is None else f"{path} changed and is now at {kept}")
        self.path, self.kept = path, kept


def read_private_entry(path: Path, limit: int) -> tuple[bytes, os.stat_result] | None:
    """The bytes of an owner-only regular file of at most limit bytes and the fstat of the descriptor read.

    Opened with O_NOFOLLOW and O_NONBLOCK and checked with fstat on the open
    descriptor, so a symlink or a FIFO swapped in can neither redirect nor
    hang the read. Returns None when the file is absent. Raises ValueError for
    any other shape (a symlink, not a regular file, another owner, group or
    other mode bits, too large) and OSError when it cannot be read.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{path} is a symlink") from exc
        raise
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path} is not a regular file")
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError(f"{path} is not private to this user")
        if info.st_size > limit:
            raise ValueError(f"{path} is larger than {limit} bytes")
        chunks: list[bytes] = []
        size = 0
        while chunk := os.read(descriptor, limit + 1 - size):
            chunks.append(chunk)
            size += len(chunk)
            if size > limit:
                raise ValueError(f"{path} is larger than {limit} bytes")
        return b"".join(chunks), info
    finally:
        os.close(descriptor)


def read_private_file(path: Path, limit: int) -> tuple[bytes, int] | None:
    """The bytes and st_mtime_ns of an owner-only regular file of at most limit bytes; see read_private_entry."""
    found = read_private_entry(path, limit)
    return None if found is None else (found[0], found[1].st_mtime_ns)


def _beside(path: Path, suffix: str) -> Path:
    return path.parent / f".{path.name}.{secrets.token_hex(8)}.{suffix}"


def take_aside(path: Path, read: tuple[int, int], content: bytes) -> Path:
    """Move the file read earlier off path; return its private name.

    ``read`` is the (st_dev, st_ino) of the descriptor that read content.

    The entry is checked before the move and again after it, by st_dev,
    st_ino and content, so a file another program put at path, or rewrote
    in place, at any moment before the move is never the one taken. Such an
    entry goes back by link and EntryChanged is raised; see EntryChanged for
    an entry that cannot go back. FileNotFoundError when path is empty.
    """
    before = os.lstat(path)
    if (before.st_dev, before.st_ino) != read:
        raise EntryChanged(path, None)
    aside = _beside(path, "old")
    os.rename(path, aside)
    try:
        found = read_private_entry(aside, len(content))
        same = found is not None and found[0] == content and (found[1].st_dev, found[1].st_ino) == read
    except (OSError, ValueError):
        same = False
    if same:
        return aside
    try:
        os.link(aside, path, follow_symlinks=False)
    except OSError:
        raise EntryChanged(path, aside) from None
    with suppress(OSError):
        os.unlink(aside)
    raise EntryChanged(path, None)


def _write_excl(path: Path, data: bytes) -> os.stat_result:
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    ok = False
    try:
        os.fchmod(descriptor, 0o600)
        view = memoryview(data)
        while view:
            view = view[os.write(descriptor, view):]
        os.fsync(descriptor)
        stat_result = os.fstat(descriptor)
        ok = True
        return stat_result
    finally:
        try:
            os.close(descriptor)
        finally:
            if not ok:
                with suppress(OSError):
                    os.unlink(path)


def _publish(temporary: Path, path: Path, data: bytes, written: os.stat_result) -> os.stat_result:
    """Give the written temporary file the name path without replacing an entry there; FileExistsError if taken."""
    try:
        os.link(temporary, path)
    except OSError as exc:
        if exc.errno not in _NO_LINK:
            raise
        return _write_excl(path, data)
    return written


def create_private(path: Path, data: bytes) -> tuple[int, int]:
    """Create a new mode 0600 file at path without overwriting an existing entry; return (st_dev, st_ino)."""
    temporary = _beside(path, "tmp")
    written = _write_excl(temporary, data)
    try:
        written = _publish(temporary, path, data, written)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
    return written.st_dev, written.st_ino


def swap_private(path: Path, data: bytes, read: tuple[int, int], content: bytes) -> tuple[int, int]:
    """Put a new mode 0600 file holding data at path in place of the file read earlier; return (st_dev, st_ino).

    The new file is written and synced first; then the earlier file is taken
    aside (take_aside), the new one is linked in, and the earlier one is
    removed. A file another program put at path is never replaced:
    EntryChanged. When one appears after the earlier file moved, or the new
    file cannot be published, the earlier file (a token of a launch that
    ended) goes back by link if it can, and is removed otherwise. A path
    found empty takes the new file as a fresh one.
    """
    temporary = _beside(path, "tmp")
    written = _write_excl(temporary, data)
    try:
        try:
            aside: Path | None = take_aside(path, read, content)
        except FileNotFoundError:
            aside = None
        try:
            written = _publish(temporary, path, data, written)
        except FileExistsError:
            raise EntryChanged(path, None) from None
        except BaseException:
            if aside is not None:
                with suppress(OSError):
                    os.link(aside, path, follow_symlinks=False)
            raise
        finally:
            if aside is not None:
                with suppress(OSError):
                    os.unlink(aside)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
    return written.st_dev, written.st_ino


def replace_private(path: Path, data: bytes) -> tuple[int, int]:
    """Write data to an O_EXCL mode 0600 temporary file beside path, fsync it, rename it over path."""
    temporary = _beside(path, "tmp")
    _write_excl(temporary, data)
    try:
        os.replace(temporary, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise
    written = os.lstat(path)
    return written.st_dev, written.st_ino
