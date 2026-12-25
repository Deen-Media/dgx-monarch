"""Gate ledger file I/O: ComfyUI commit stamping, locked durable appends, and bounded reads.

Every append takes an advisory exclusive lock, syncs the row and directory fd under lock,
and holds no state or descriptor between calls; every read takes a bounded shared lock.
The path comes with its links already followed (``gate_ledger_path``), so a link met here,
in the directory or at the ledger's own name, is refused.
"""
from __future__ import annotations

import contextvars
import ctypes
import errno
import hashlib
import json
import os
import stat
import time
from typing import IO, Any

from .finite_json import replace_nonfinite
from .gate_ledger_path import UNSYNCED_MARKER_PREFIX, Opened, open_part, pass_through, walk

READ_LOCK_DEADLINE_S = 1.5
DIR_LOCK_DEADLINE_S = READ_LOCK_DEADLINE_S
READ_LOCK_POLL_S = 0.01
_OPEN_TRIES = 3
_IN_NONBLOCK, _IN_CLOEXEC, _IN_DIR_MUTATED = 0x800, 0x80000, 0x0FC0
_ACTIVE_SYNC_DIR: contextvars.ContextVar[tuple[str, int] | None] = contextvars.ContextVar(
    "_dgxm_ledger_sync_dir", default=None)


def _load_inotify() -> tuple[Any, Any] | None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        init1, add_watch = libc.inotify_init1, libc.inotify_add_watch
    except (OSError, AttributeError):
        return None
    init1.argtypes, init1.restype = [ctypes.c_int], ctypes.c_int
    add_watch.argtypes, add_watch.restype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int
    return init1, add_watch


_INOTIFY = _load_inotify()


class NameNotDurable(OSError):
    """The row is written and fsynced, but the directory sync after it failed."""


def _git_dirs(checkout: str) -> tuple[str, str] | None:
    """Return ``(git_dir, common_dir)`` for a clone, linked worktree or submodule, or None."""
    dot_git = os.path.join(checkout, ".git")
    if os.path.isdir(dot_git):
        return dot_git, dot_git
    if not os.path.isfile(dot_git) or not (line := _first_line(dot_git)).startswith("gitdir:"):
        return None
    git_dir = os.path.normpath(os.path.join(checkout, line[len("gitdir:"):].strip()))
    common_file = os.path.join(git_dir, "commondir")
    common = (os.path.normpath(os.path.join(git_dir, _first_line(common_file)))
              if os.path.isfile(common_file) else git_dir)
    return git_dir, common


def _first_line(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.readline().strip()


def comfy_commit_at(checkout: str) -> str:
    """The checkout's commit, 12 characters, or "unknown"; never raises."""
    try:
        if (dirs := _git_dirs(checkout)) is None:
            return "unknown"
        git_dir, common = dirs
        head = _first_line(os.path.join(git_dir, "HEAD"))
        if not head.startswith("ref: "):
            return head[:12]
        ref = head[5:].strip()
        for base in dict.fromkeys((git_dir, common)):
            loose = os.path.join(base, ref)
            if os.path.isfile(loose):
                return _first_line(loose)[:12]
        packed = os.path.join(common, "packed-refs")
        if os.path.isfile(packed):
            with open(packed, encoding="utf-8") as handle:
                for line in handle:  # "<sha> <full ref name>"; comments and peeled lines skip
                    parts = line.split()
                    if len(parts) == 2 and not line.startswith(("#", "^")) and parts[1] == ref:
                        return parts[0][:12]
        return "unknown"
    except Exception:
        return "unknown"


def _lock(handle: IO[bytes], exclusive: bool, *, strict: bool) -> bool:
    """Take the advisory lock; True when held. Only a strict caller sees a failure."""
    try:
        import fcntl
    except ImportError as exc:
        # Windows has no fcntl; non-strict records keep O_APPEND plus one write.
        if strict:
            raise OSError("identity-gate retest requires advisory file locking") from exc
        return False
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    except OSError:
        if strict:
            raise
        return False
    return True


def _unlock_fd(fd: int) -> None:
    try:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass


def _unlock(handle: IO[bytes]) -> None:
    _unlock_fd(handle.fileno())


def _flock_within(fd: int, op: int, deadline_s: float) -> bool:
    """Try nonblocking ``flock`` until ``deadline_s``; True when held, False on timeout."""
    import fcntl
    flags = op | fcntl.LOCK_NB
    stop = time.monotonic() + deadline_s
    while True:
        try:
            fcntl.flock(fd, flags)
            return True
        except BlockingIOError:
            if time.monotonic() >= stop:
                return False
            time.sleep(READ_LOCK_POLL_S)


def _dir_lock(fd: int, *, exclusive: bool, strict: bool) -> bool:
    try:
        import fcntl
    except ImportError as exc:
        if strict:
            raise OSError("identity-gate retest requires advisory file locking") from exc
        return False
    op = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    if not _flock_within(fd, op, DIR_LOCK_DEADLINE_S):
        raise TimeoutError("timed out waiting for gate ledger directory lock")
    return True


def _marker_name(part: str) -> str:
    digest = hashlib.sha256(os.fsencode(part)).hexdigest()[:16]
    return f"{UNSYNCED_MARKER_PREFIX}{digest}"


def _validate_basename(basename: str) -> None:
    if (basename in ("", ".", "..") or basename.startswith(UNSYNCED_MARKER_PREFIX)
            or os.sep in basename or (os.altsep and os.altsep in basename)):
        raise OSError(f"gate ledger filename {basename!r} is invalid")


def _watch_dir(cur_fd: int) -> int:
    if _INOTIFY is None:
        raise OSError("gate ledger parent-sync verification requires Linux inotify")
    init1, add_watch = _INOTIFY
    ifd = init1(_IN_NONBLOCK | _IN_CLOEXEC)
    if ifd < 0:
        raise OSError(err := ctypes.get_errno(), os.strerror(err))
    try:
        if add_watch(ifd, f"/proc/self/fd/{cur_fd}".encode(), _IN_DIR_MUTATED) < 0:
            raise OSError(err := ctypes.get_errno(), os.strerror(err))
        return ifd
    except BaseException:
        os.close(ifd)
        raise


def _drain_inotify(ifd: int) -> bool:
    saw = False
    for _ in range(64):
        try:
            if not os.read(ifd, 4096):
                return saw
        except BlockingIOError:
            return saw
        saw = True
    return True


def _has_unsynced_marker(dir_fd: int, marker: str) -> bool:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        marker_fd = os.open(marker, flags, dir_fd=dir_fd)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise OSError(f"unexpected object at gate ledger marker {marker!r}") from exc
    try:
        st, geteuid = os.fstat(marker_fd), getattr(os, "geteuid", None)
        if (not stat.S_ISDIR(st.st_mode) or (st.st_mode & 0o077) != 0
                or (geteuid is not None and st.st_uid != geteuid()) or os.listdir(marker_fd)):
            raise OSError(f"unexpected object at gate ledger marker {marker!r}")
        return True
    finally:
        os.close(marker_fd)


def _clear_unsynced_marker(dir_fd: int, marker: str) -> None:
    if not _has_unsynced_marker(dir_fd, marker):
        return
    try:
        # Kernel-atomic rmdir never unlinks files, symlinks, FIFOs, or non-empty directories.
        os.rmdir(marker, dir_fd=dir_fd)
    except FileNotFoundError:
        pass


def _mark_parent_unsynced(cur_fd: int, marker: str) -> None:
    """Persist empty private marker directory ``marker`` in ``cur_fd`` before ``os.mkdir``."""
    try:
        os.mkdir(marker, 0o700, dir_fd=cur_fd)
    except FileExistsError:
        pass
    if not _has_unsynced_marker(cur_fd, marker):
        raise OSError(f"gate ledger marker {marker!r} vanished before sync")
    os.fsync(cur_fd)


def _sync_child_entry(cur_fd: int, part: str, child_fd: int) -> None:
    """Sync ``cur_fd`` while kernel-watching it so even equal-timestamp ABA re-syncs."""
    child_stat, ifd = os.fstat(child_fd), _watch_dir(cur_fd)
    try:
        for _attempt in range(_OPEN_TRIES):
            _drain_inotify(ifd)
            before_dir, before_child = os.fstat(cur_fd), os.fstat(child_fd)
            if not os.path.samestat(os.lstat(part, dir_fd=cur_fd), child_stat):
                raise OSError(f"gate ledger directory component {part!r} changed before sync")
            os.fsync(cur_fd)
            after_dir, after_child = os.fstat(cur_fd), os.fstat(child_fd)
            if not os.path.samestat(os.lstat(part, dir_fd=cur_fd), child_stat):
                raise OSError(f"gate ledger directory component {part!r} changed during sync")
            if (not _drain_inotify(ifd)
                    and (after_dir.st_mtime_ns, after_dir.st_ctime_ns, after_child.st_ctime_ns)
                    == (before_dir.st_mtime_ns, before_dir.st_ctime_ns, before_child.st_ctime_ns)):
                return
    finally:
        os.close(ifd)
    raise OSError(f"gate ledger parent directory changed repeatedly while syncing {part!r}")


def _create_child_dir(cur_fd: int, part: str, marker: str, *, clear_marker: bool) -> Opened:
    """Create ``part`` in ``cur_fd`` atomically with durable parent tracking."""
    _mark_parent_unsynced(cur_fd, marker)
    try:
        os.mkdir(part, dir_fd=cur_fd)
    except FileExistsError:
        pass
    child_fd, listable = open_part(cur_fd, part, last=True)
    try:
        _sync_child_entry(cur_fd, part, child_fd)
        if clear_marker:
            _clear_unsynced_marker(cur_fd, marker)
        return child_fd, listable
    except BaseException:
        os.close(child_fd)
        raise


def _step_below_unlistable(cur_fd: int, part: str, last: bool) -> Opened:
    """Open ``part`` of a parent that can be entered but not listed, so not locked or synced.

    Nothing is made there, and a child whose maker has not synced it yet is refused. Its
    marker is older than the child and goes after the sync, so the child is opened first."""
    opened = open_part(cur_fd, part, last=last)
    try:
        if _has_unsynced_marker(cur_fd, _marker_name(part)):
            raise OSError(f"gate ledger directory component {part!r} is not synced yet")
        return opened
    except BaseException:
        os.close(opened[0])
        raise


def _step_dir_nofollow(cur_fd: int, listable: bool, part: str, last: bool, directory: str,
                       *, create: bool, strict: bool) -> Opened:
    """Advance one ``O_NOFOLLOW`` component from ``cur_fd``, syncing unsynced parents.

    ``listable`` says whether ``cur_fd`` can be locked and synced; the answer says the same
    of the descriptor it returns."""
    if not listable:
        return _step_below_unlistable(cur_fd, part, last)
    marker, needs_sync, next_fd = _marker_name(part), False, -1
    try:
        shared = _dir_lock(cur_fd, exclusive=False, strict=strict)
        try:
            if _has_unsynced_marker(cur_fd, marker):
                needs_sync = True
            else:
                try:
                    next_fd, listable = open_part(cur_fd, part, last=last)
                except FileNotFoundError:
                    next_fd = -1
        finally:
            if shared:
                _unlock_fd(cur_fd)
        if next_fd >= 0:
            if not shared and create:
                _sync_child_entry(cur_fd, part, next_fd)
            result_fd, next_fd = next_fd, -1
            return result_fd, listable
        if not needs_sync and not create:
            raise FileNotFoundError(directory)
        excl = _dir_lock(cur_fd, exclusive=True, strict=strict)
        try:
            has_marker = _has_unsynced_marker(cur_fd, marker)
            try:
                next_fd, listable = open_part(cur_fd, part, last=last)
            except FileNotFoundError as exc:
                if not create:
                    raise FileNotFoundError(directory) from exc
                next_fd, listable = _create_child_dir(cur_fd, part, marker, clear_marker=excl)
            else:
                if has_marker or (not excl and create):
                    _sync_child_entry(cur_fd, part, next_fd)
                    if has_marker and excl:
                        _clear_unsynced_marker(cur_fd, marker)
        finally:
            if excl:
                _unlock_fd(cur_fd)
        result_fd, next_fd = next_fd, -1
        return result_fd, listable
    except BaseException:
        if next_fd >= 0:
            os.close(next_fd)
        raise


def _open_dir_nofollow(directory: str, *, create: bool, strict: bool = False) -> int:
    """Open ``directory`` component-by-component with ``O_NOFOLLOW`` and durable creation."""
    return walk(directory, lambda fd, listable, part, last: _step_dir_nofollow(
        fd, listable, part, last, directory, create=create, strict=strict))


def _open_dir_readonly_nofollow(directory: str) -> int:
    """Open existing ``directory`` component-by-component with ``O_NOFOLLOW`` and no locks.

    A reader syncs nothing, so it has to be allowed into each folder, never to list one."""
    return walk(directory, lambda fd, _listable, part, _last: pass_through(fd, part))


def fsync_directory(directory: str) -> None:
    """Persist a new name in ``directory``; raises OSError when it cannot."""
    held = _ACTIVE_SYNC_DIR.get()
    if held is not None and held[0] == directory:
        os.fsync(held[1])
        return
    directory_fd = _open_dir_nofollow(directory or ".", create=False)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _still_named(path: str, handle: IO[bytes], expected_dir_stat: os.stat_result | None = None,
                 *, strict: bool = False) -> bool:
    """Whether ``path`` still names ``handle`` through a symlink-free directory chain."""
    directory, basename = os.path.dirname(path) or ".", os.path.basename(path)
    try:
        _validate_basename(basename)
        check_dir_fd = _open_dir_nofollow(directory, create=False, strict=strict)
    except OSError:
        return False
    try:
        if expected_dir_stat is not None and not os.path.samestat(os.fstat(check_dir_fd), expected_dir_stat):
            return False
        path_stat = os.lstat(basename, dir_fd=check_dir_fd)
        return stat.S_ISREG(path_stat.st_mode) and os.path.samestat(path_stat, os.fstat(handle.fileno()))
    except OSError:
        return False
    finally:
        os.close(check_dir_fd)


def _open_nofollow_reg(dir_fd: int, basename: str, path: str,
                       flags: int, fd_mode: str, perm: int = 0) -> IO[bytes]:
    _validate_basename(basename)
    try:
        fd = os.open(basename, flags, perm, dir_fd=dir_fd) if perm else os.open(basename, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise OSError(errno.ELOOP, f"the gate ledger {basename!r} is a link, not a file") from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"gate ledger at {path!r} is not a regular file")
        return os.fdopen(fd, fd_mode)
    except BaseException:
        os.close(fd)
        raise


def _open_nofollow_append(dir_fd: int, basename: str, path: str) -> IO[bytes]:
    return _open_nofollow_reg(
        dir_fd, basename, path, os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), "r+b", 0o666)


def _open_nofollow_read(dir_fd: int, basename: str, path: str) -> IO[bytes]:
    return _open_nofollow_reg(
        dir_fd, basename, path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), "rb")


def _open_locked(path: str, *, strict: bool) -> tuple[IO[bytes], bool, int, os.stat_result]:
    """Open and lock ``path`` for append, returning ``(handle, locked, dir_fd, dir_stat)``."""
    directory, basename = os.path.dirname(path) or ".", os.path.basename(path)
    for _attempt in range(_OPEN_TRIES):
        dir_fd = _open_dir_nofollow(directory, create=True, strict=strict)
        try:
            dir_stat = os.fstat(dir_fd)
            handle = _open_nofollow_append(dir_fd, basename, path)
            try:
                # One advisory lock covers each record; strict RETESTING fails without it.
                locked = _lock(handle, True, strict=strict)
                if _still_named(path, handle, dir_stat, strict=strict):
                    return handle, locked, dir_fd, dir_stat
                if locked:
                    _unlock(handle)
            except BaseException:
                handle.close()
                raise
            handle.close()
        except BaseException:
            os.close(dir_fd)
            raise
        os.close(dir_fd)
    raise OSError(f"the gate ledger at {path!r} was replaced {_OPEN_TRIES} times while its "
                  "writer took the lock; the row was not written")


def append_row(path: str, entry: dict[str, Any], *, strict_lock: bool) -> None:
    """Append one strict-JSON row durably, or raise OSError (``NameNotDurable`` if visible)."""
    payload = (json.dumps(replace_nonfinite(entry), separators=(",", ":"),
                          allow_nan=False) + "\n").encode()
    directory = os.path.dirname(path)
    handle, locked, dir_fd, dir_stat = _open_locked(path, strict=strict_lock)
    try:
        with handle:
            try:
                handle.seek(0, os.SEEK_END)
                if handle.tell() != 0:
                    handle.seek(-1, os.SEEK_END)
                    if handle.read(1) != b"\n":
                        handle.write(b"\n")  # terminate a torn tail before appending
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
                sync_token = _ACTIVE_SYNC_DIR.set((directory, dir_fd))
                try:
                    fsync_directory(directory)
                except OSError as exc:
                    if _still_named(path, handle, dir_stat, strict=strict_lock):
                        raise NameNotDurable(*exc.args) from exc
                    raise OSError(f"gate ledger path {path!r} changed before directory sync") from exc
                finally:
                    _ACTIVE_SYNC_DIR.reset(sync_token)
                if not _still_named(path, handle, dir_stat, strict=strict_lock):
                    raise OSError(f"gate ledger path {path!r} changed during append")
            finally:
                if locked:
                    _unlock(handle)
    finally:
        os.close(dir_fd)


def _shared_lock_within(handle: IO[bytes], deadline_s: float) -> bool:
    """Take the shared lock without blocking, polled until ``deadline_s``; True when held."""
    try:
        import fcntl
        return _flock_within(handle.fileno(), fcntl.LOCK_SH, deadline_s)
    except (ImportError, OSError):
        return False


def read_lines(path: str) -> list[bytes]:
    """Read every ledger line under the bounded shared lock (FileNotFoundError passes)."""
    directory, basename = os.path.dirname(path) or ".", os.path.basename(path)
    dir_fd = _open_dir_readonly_nofollow(directory)
    try:
        handle = _open_nofollow_read(dir_fd, basename, path)
    finally:
        os.close(dir_fd)
    with handle:
        locked = _shared_lock_within(handle, READ_LOCK_DEADLINE_S)
        try:
            return handle.readlines()
        finally:
            if locked:
                _unlock(handle)
