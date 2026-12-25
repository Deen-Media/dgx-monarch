"""Owner-only files the companion reads, writes, replaces and removes.

Every write goes to a new O_EXCL, O_NOFOLLOW, mode 0600 inode. A file the
companion read earlier is replaced or removed only while the entry at its
path is still that file with that content: the entry first moves to a
private name beside it, and an entry that turns out to be another file goes
back by link, which replaces nothing. Standard library only, so the
aiohttp-free CLI can import it.

The private directory and unpredictable staging names belong to the
companion. Moving an entry there isolates it from writers using the public
name. It cannot stop a writer holding an open descriptor from changing
bytes after the final check.
"""
from __future__ import annotations

import errno
import os
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

# The errors os.link gives where the file system has no hard links.
_NO_LINK = frozenset({errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK})


class EntryChanged(Exception):
    """The expected entry or its contents changed.

    ``kept`` names a displaced file that could not go back. Other possible
    recovery locations carry no such claim about where the file came from.
    Only the link or exclusive open of the destination sets ``collision``.
    """

    def __init__(self, path: Path, kept: Path | None, *, collision: FileExistsError | None = None) -> None:
        super().__init__(f"{path} changed" if kept is None else f"{path} changed and is now at {kept}")
        self.path, self.kept = path, kept
        self.collision = collision


@contextmanager
def _closing(descriptor: int) -> Iterator[None]:
    """Attempt close once, without replacing an earlier failure."""
    try:
        yield
    except BaseException:
        with suppress(BaseException):
            os.close(descriptor)
        raise
    os.close(descriptor)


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
    with _closing(descriptor):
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


def read_private_file(path: Path, limit: int) -> tuple[bytes, int] | None:
    """The bytes and st_mtime_ns of an owner-only regular file of at most limit bytes; see read_private_entry."""
    found = read_private_entry(path, limit)
    return None if found is None else (found[0], found[1].st_mtime_ns)


def _beside(path: Path, suffix: str) -> Path:
    return path.parent / f".{path.name}.{secrets.token_hex(8)}.{suffix}"


def _matches(path: Path, identity: tuple[int, int], content: bytes) -> bool:
    try:
        found = read_private_entry(path, len(content))
        if found is None or found[0] != content or (found[1].st_dev, found[1].st_ino) != identity:
            return False
        current = os.lstat(path)
        return (current.st_dev, current.st_ino, current.st_size) == (*identity, len(content))
    except (FileNotFoundError, ValueError):
        return False


def _locations(error: BaseException) -> tuple[Path, ...]:
    return getattr(error, "_studio_locations", ())


def _notice(error: BaseException, path: Path) -> str:
    if path in getattr(error, "_studio_unverified", ()):
        return " Studio could not verify the recovery location."
    return f" Check {path} for a retained file."


def retention_notice(error: BaseException) -> str:
    """Only the recovery information, for callers that substitute their own error text."""
    return "".join(_notice(error, path) for path in _locations(error))


def _retained(error: BaseException, path: Path) -> None:
    """Record possible partial progress, skipping a name known to have gone away."""
    locations = _locations(error)
    if path in locations:
        return
    try:
        os.lstat(path)
    except FileNotFoundError:
        return
    except BaseException:
        # Keep track of partial progress without advertising an unverified name.
        error.__dict__.setdefault("_studio_unverified", set()).add(path)
    error.__dict__["_studio_locations"] = (*locations, path)
    message = _notice(error, path)
    if isinstance(error, OSError) and error.strerror is not None:
        error.strerror = (error.strerror or str(error)) + message
    elif isinstance(error, (EntryChanged, OSError)):
        error.args = (str(error) + message,)
    elif hasattr(error, "add_note"):
        error.add_note(message.strip())
    else:
        error.args += (message.strip(),)


def remove_entry(path: Path, identity: tuple[int, int], content: bytes) -> None:
    """Remove the verified private name once. An unlink can take effect before raising."""
    aside = take_aside(path, identity, content)
    try:
        os.unlink(aside)
    except BaseException as error:
        _retained(error, aside)
        raise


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
    # Reserve the private name exclusively. Never rename over a prior recovery file.
    slot = _open_excl(aside)
    try:
        with _closing(slot):
            reserved = os.fstat(slot)
            identity = reserved.st_dev, reserved.st_ino
            if not _matches(aside, identity, b""):
                raise EntryChanged(path, None)
            try:
                os.rename(path, aside)
            except BaseException:
                # Rename may have moved even a substituted source before raising.
                # Only the empty reservation, still pinned by slot, is disposable.
                with suppress(BaseException):
                    if _matches(aside, identity, b""):
                        os.unlink(aside)
                raise
        if _matches(aside, read, content):
            return aside
    except BaseException as error:
        _retained(error, aside)
        raise
    try:
        _put_back(aside, path)
    except EntryChanged:
        raise
    except BaseException as error:
        _retained(error, aside)
        raise
    raise EntryChanged(path, None)


def _displaced(aside: Path, path: Path) -> bool:
    """Check that the private entry exists and has no link at the original name."""
    moved = os.lstat(aside)
    try:
        current = os.lstat(path)
    except FileNotFoundError:
        return True
    return (moved.st_dev, moved.st_ino) != (current.st_dev, current.st_ino)


def _put_back(aside: Path, path: Path) -> None:
    """Release the private name only after confirming the public link."""
    try:
        os.link(aside, path, follow_symlinks=False)
    except OSError as error:
        if error.errno in _NO_LINK or isinstance(error, FileExistsError):
            displaced = False
            with suppress(BaseException):
                displaced = _displaced(aside, path)
            if displaced:
                raise EntryChanged(path, aside) from None
        raise
    if not os.path.samestat(os.lstat(aside), os.lstat(path)):
        changed = EntryChanged(path, None)
        _retained(changed, aside)
        raise changed
    os.unlink(aside)


def _rollback(path: Path, info: os.stat_result, prefix: bytes, error: BaseException) -> None:
    """Remove only our acknowledged prefix, while the original descriptor pins the inode."""
    identity = info.st_dev, info.st_ino
    location = path
    try:
        if not _matches(path, identity, prefix):
            _retained(error, path)
            return
        location = take_aside(path, identity, prefix)
        os.unlink(location)
    except BaseException as cleanup:
        # If the move committed but never returned, location is still the public name.
        for retained in _locations(cleanup):
            _retained(error, retained)
        if isinstance(cleanup, EntryChanged) and cleanup.kept is not None:
            _retained(error, cleanup.kept)
        _retained(error, location)


def _open_excl(path: Path) -> int:
    return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)


def _write_excl(path: Path, data: bytes) -> os.stat_result:
    return _write_new(path, data, _open_excl(path))


def _write_new(path: Path, data: bytes, descriptor: int) -> os.stat_result:
    info = None
    count = 0
    try:
        info = os.fstat(descriptor)
        os.fchmod(descriptor, 0o600)
        view = memoryview(data)
        while count < len(data):
            size = os.write(descriptor, view[count:])
            if size <= 0:
                raise OSError(errno.EIO, "Private file write made no progress.")
            count += size
        os.fsync(descriptor)
        written = os.fstat(descriptor)
    except BaseException as error:
        try:
            if info is None:
                _retained(error, path)
            else:
                _rollback(path, info, data[:count], error)
        finally:
            with suppress(BaseException):
                os.close(descriptor)
        raise
    try:
        os.close(descriptor)
    except BaseException as error:
        # The descriptor may already be gone. Neither retry close nor remove by name.
        _retained(error, path)
        raise
    return written


def _publish(temporary: Path, path: Path, data: bytes, written: os.stat_result,
             *, classify_collision: bool) -> os.stat_result:
    """Publish without replacing an occupant. Distinguish a collision from a later write error."""
    if not _matches(temporary, (written.st_dev, written.st_ino), data):
        raise EntryChanged(path, None)
    try:
        try:
            os.link(temporary, path)
            return written
        except OSError as exc:
            if exc.errno not in _NO_LINK:
                raise
        descriptor = _open_excl(path)
    except FileExistsError as exc:
        if classify_collision:
            raise EntryChanged(path, None, collision=exc) from None
        raise
    # Only a collision before open can retire an earlier dead token on failure.
    return _write_new(path, data, descriptor)


def _published_identity(path: Path, written: os.stat_result, data: bytes) -> tuple[int, int]:
    identity = written.st_dev, written.st_ino
    if not _matches(path, identity, data):
        raise EntryChanged(path, None)
    return identity


@contextmanager
def _staged(path: Path, data: bytes) -> Iterator[tuple[Path, os.stat_result]]:
    """A private staging entry remains ours only while its identity and bytes agree."""
    temporary = _beside(path, "tmp")
    written = _write_excl(temporary, data)
    failure: BaseException | None = None
    try:
        yield temporary, written
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            if not _matches(temporary, (written.st_dev, written.st_ino), data):
                raise EntryChanged(path, None)
            os.unlink(temporary)
        except BaseException as cleanup:
            if failure is None:
                _retained(cleanup, temporary)
                raise
            _retained(failure, temporary)


def create_private(path: Path, data: bytes) -> tuple[int, int]:
    """Create a mode 0600 file and preserve the original FileExistsError if the name is taken."""
    return _create(path, data, classify_collision=False)


def claim_private(path: Path, data: bytes) -> tuple[int, int]:
    """Tell the sign-in caller when the destination itself was occupied."""
    return _create(path, data, classify_collision=True)


def _create(path: Path, data: bytes, *, classify_collision: bool) -> tuple[int, int]:
    with _staged(path, data) as (temporary, staged):
        written = _publish(temporary, path, data, staged, classify_collision=classify_collision)
    return _published_identity(path, written, data)


def _restore(aside: Path, path: Path, read: tuple[int, int], content: bytes) -> bool:
    """Restore only by no-replace link. Keep the private copy on any uncertainty."""
    if not _matches(aside, read, content):
        return False
    try:
        os.link(aside, path, follow_symlinks=False)
    except OSError:
        return False
    return _matches(path, read, content)


def swap_private(path: Path, data: bytes, read: tuple[int, int], content: bytes) -> tuple[int, int]:
    """Put a new mode 0600 file holding data at path in place of the file read earlier; return (st_dev, st_ino).

    The new file is written and synced first; then the earlier file is taken
    aside (take_aside), the new one is linked in, and the earlier one is
    removed. A file another program put at path is never replaced:
    EntryChanged. A collision before publication retires the earlier dead
    token. A failed write instead restores it by link or keeps it under
    its private name. A path found empty takes the new file as a fresh one.
    """
    aside: Path | None = None
    try:
        with _staged(path, data) as (temporary, staged):
            try:
                aside = take_aside(path, read, content)
            except FileNotFoundError as missing:
                if _locations(missing):
                    raise
            written = _publish(temporary, path, data, staged, classify_collision=True)
        if aside is None:
            return _published_identity(path, written, data)
        _published_identity(path, written, data)
    except BaseException as error:
        if aside is not None:
            with suppress(BaseException):
                occupied = isinstance(error, EntryChanged) and error.collision is not None
                if occupied or _restore(aside, path, read, content):
                    if _matches(aside, read, content):
                        os.unlink(aside)
            _retained(error, aside)
        raise
    try:
        if not _matches(aside, read, content):
            raise EntryChanged(path, None)
        os.unlink(aside)
    except BaseException as error:
        _retained(error, aside)
        raise
    return _published_identity(path, written, data)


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
