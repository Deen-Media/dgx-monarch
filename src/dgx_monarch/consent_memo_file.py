"""The consent memo's file on disk: strict reads, atomic writes, and setting bad bytes aside.

``consent_store`` owns the memo's shape, its locks and its log lines; this module
only reads and writes the file at the path it is given, so the store's callers
and tests keep patching ``consent_store.MEMO_PATH`` alone. Of the package it
imports the lock wait alone: the store stays a stdlib-light driver module.

A read tells three things apart. A missing file is an empty memo. A file the OS
will not let us read (``ConsentStoreError``) says nothing about its bytes, so a
write must not replace it. A file read whole whose bytes are not a memo object
(``MemoUndecodableError``) holds no grant anyone can honor, so the store sets it
aside and starts empty, which drops every grant and fails safe.
"""
from __future__ import annotations

import errno
import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from . import file_lock


class ConsentStoreError(OSError):
    """A consent could not be durably persisted or removed."""


class MemoUndecodableError(ConsentStoreError):
    """The memo was read whole and its bytes are not a memo (not JSON, not an object)."""


class MemoSyncError(ConsentStoreError):
    """The replacement landed on disk, but syncing its parent directory failed."""

    def __init__(self, message: str, *, outcome: Any = None) -> None:
        super().__init__(message)
        self.outcome = outcome


class MemoTimeoutError(ConsentStoreError):
    """Waiting for the memo lock or write deadline expired before commit."""


_FLOCK_POLL_S = 0.02
_WRITE_DEADLINE = threading.local()


@contextmanager
def write_deadline(deadline: float | None) -> Iterator[None]:
    """Bound memo lock waits and pre-replace publication on the calling thread."""
    previous = getattr(_WRITE_DEADLINE, "value", None)
    _WRITE_DEADLINE.value = deadline
    try:
        yield
    finally:
        _WRITE_DEADLINE.value = previous


def current_deadline() -> float | None:
    """Monotonic write deadline active on this thread, or None."""
    return getattr(_WRITE_DEADLINE, "value", None)


def deadline_exceeded(deadline: float | None) -> bool:
    """Whether ``deadline`` has already passed on ``time.monotonic``."""
    return deadline is not None and time.monotonic() >= deadline


def acquire_thread_lock(lock: threading.Lock, deadline: float | None, path: str) -> None:
    """Acquire the process memo lock within ``deadline`` or raise ``MemoTimeoutError``."""
    if deadline is None:
        lock.acquire()
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not lock.acquire(timeout=remaining):
        raise MemoTimeoutError(f"consent memo {path!r} lock timed out before writing")


def acquire_file_lock(fcntl_mod: Any, lock_fd: int, deadline: float | None, path: str) -> None:
    """Acquire the cross-process memo flock within ``deadline`` or raise ``MemoTimeoutError``.

    A caller without a deadline waits ``file_lock.WRITE_DEADLINE_S``: it holds the process
    lock meanwhile, which every render takes to look a consent up.
    """
    if deadline is None:
        if not file_lock.flock_within(lock_fd, fcntl_mod.LOCK_EX, file_lock.WRITE_DEADLINE_S,
                                      path=f"{path}.lock"):
            raise MemoTimeoutError(f"consent memo {path!r} was not written: "
                                   + file_lock.missed(f"{path}.lock", file_lock.WRITE_DEADLINE_S))
        return
    while True:
        if deadline_exceeded(deadline):
            raise MemoTimeoutError(f"consent memo {path!r} file lock timed out before writing")
        try:
            fcntl_mod.flock(lock_fd, fcntl_mod.LOCK_EX | fcntl_mod.LOCK_NB)
            break
        except OSError as exc:
            if not isinstance(exc, BlockingIOError) and exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MemoTimeoutError(f"consent memo {path!r} file lock timed out before writing") from exc
            time.sleep(min(_FLOCK_POLL_S, remaining))
    if deadline_exceeded(deadline):
        raise MemoTimeoutError(f"consent memo {path!r} file lock timed out before writing")


def unreadable_text(path: str, exc: OSError) -> str:
    """The refusal for a memo the OS will not let us read: the file and the step."""
    return (f"consent memo {path!r} could not be read ({exc}), so nothing was changed. Make it "
            "readable by the account ComfyUI runs as, or move it aside (every consent in it is then "
            "gone), then try again")


def load_object(path: str, schema: int) -> dict[str, Any] | None:
    """The memo's decoded object, or None for a missing file.

    Raises ``ConsentStoreError`` when the file cannot be read and
    ``MemoUndecodableError`` when its bytes do not decode to an object (a current
    schema's ``consents`` that is not an object included). A foreign schema is
    returned as read; the store decides what it means.
    """
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ConsentStoreError(unreadable_text(path, exc)) from exc
    try:
        raw = json.loads(data)
    except ValueError as exc:  # UnicodeDecodeError included
        raise MemoUndecodableError(f"consent memo {path!r} does not decode ({exc})") from exc
    if not isinstance(raw, dict) or (raw.get("schema") == schema and "consents" in raw
                                     and not isinstance(raw.get("consents"), dict)):
        raise MemoUndecodableError(f"consent memo {path!r} is not a memo object")
    return raw


def file_state(path: str) -> object:
    """What identifies these bytes on disk for a report made once, or None."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def set_aside(path: str) -> str:
    """Keep the file under the first free ``<path>.corrupt-<n>`` name and return it.

    The memo's name is free afterwards. An earlier set-aside file is never
    replaced. The caller holds the store's locks, so no writer races the name,
    and it syncs the directory once it has said where the bytes went.
    """
    for number in range(1, 10_000):
        aside = f"{path}.corrupt-{number}"
        try:
            os.link(path, aside)  # fails on an existing name, where a rename would replace it
        except FileExistsError:
            continue
        except OSError:
            # A file system without hard links: every writer holds the lock, so a name
            # free now stays free for the rename.
            if os.path.lexists(aside):
                continue
            os.rename(path, aside)
            break
        os.unlink(path)
        break
    else:
        raise ConsentStoreError(f"consent memo {path!r} could not be set aside: every "
                                f"{path}.corrupt-<n> name is taken; move them away")
    return aside


def write_atomic(path: str, memo: dict[str, Any]) -> None:
    """Replace the file with ``memo`` through a private temp file, then sync the directory."""
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        # A previous process died between create and replace. The name is
        # pid-scoped, so this one is ours and stale by definition.
        os.unlink(tmp)
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    replaced = False
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(memo, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if deadline_exceeded(current_deadline()):
            raise MemoTimeoutError(f"consent memo {path!r} timed out before replace")
        os.replace(tmp, path)
        replaced = True
    except BaseException:
        if not replaced:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise
    try:
        fsync_parent(path)
    except OSError as exc:
        raise MemoSyncError(
            f"consent memo {path!r} was saved, but its parent directory could not be synced: {exc}"
        ) from exc


def fsync_parent(path: str) -> None:
    """Persist the rename itself, not only the replacement file's contents.

    A successful ``replace`` without a directory sync can disappear after a
    power failure, restoring a consent the operator had just revoked.  A
    failure here does not undo the ``replace``: the new memo is in place and
    every reader sees it.  Only its survival across a power cut is unknown.
    """
    parent = os.path.dirname(path) or "."
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_fd = os.open(parent, flags)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
