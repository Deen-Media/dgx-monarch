"""One writer of the actor ledger at a time.

A ledger write is a read, a decision and a replace. The decision keeps the
loop record with the first live loop, so two loops that start together must
not both read before either writes: each would find no holder, and the later
replace would take the record from a loop that is alive. Every writer
therefore holds an exclusive ``flock`` on a lock file beside the ledger from
before its read until after its replace.

The lock file is ``<ledger>.lock``, mode 0600. It holds nothing and is never
removed: removing it would let one writer lock the old file while the next
locks a new one. A writer unlocks the file when it is done, and the kernel
drops the lock of a writer that dies, so a killed writer cannot block the
next. The wait is bounded, and
a writer that cannot take the lock in time changes nothing. Readers take no
lock: the ledger is replaced whole, so a reader sees one write or the next.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import time
from collections.abc import Callable, Iterator

from ..log import get_logger
from .private_group import make_private_directories

log = get_logger(__name__)

# The ledgers whose lock this process last failed to take, so each says so once.
_MISSED: set[str] = set()
LOCK_SUFFIX = ".lock"
# A holder keeps the lock for one small read and one small write. A wait this
# long means a holder is stopped or the folder is unusable.
LOCK_WAIT_S = 3.0
_LOCK_TRY_S = 0.05
_FILE_MODE = 0o600


def lock_path(target: str) -> str:
    """The lock file of the ledger at ``target``."""
    return target + LOCK_SUFFIX


def _open(target: str) -> int | None:
    try:
        make_private_directories(os.path.dirname(target) or ".")
        return os.open(lock_path(target),
                       os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0), _FILE_MODE)
    except OSError:
        return None


def _take(fd: int, wait_s: float, sleeper: Callable[[float], None], clock: Callable[[], float]) -> bool:
    deadline = clock() + wait_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            if clock() >= deadline:
                return False
        sleeper(_LOCK_TRY_S)


@contextlib.contextmanager
def writer_lock(
    target: str, *, wait_s: float | None = None, only_existing: bool = False,
    sleeper: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
) -> Iterator[bool]:
    """Hold the ledger's writer lock for the block. Yields whether it is held.

    ``only_existing`` is for a writer that only edits a ledger, as a prune
    does: with no ledger at ``target`` it yields False at once, creates no
    folder and no lock file, and says nothing.

    False means the lock file could not be opened or another writer kept the
    lock for the whole wait (``LOCK_WAIT_S`` by default): the caller then
    writes nothing. Leaving the block unlocks the file and closes it. Never
    raises on its own account.
    """
    if only_existing and not os.path.lexists(target):
        yield False
        return
    fd = _open(target)
    try:
        held = fd is not None and _take(fd, LOCK_WAIT_S if wait_s is None else wait_s, sleeper, clock)
        if held:
            _MISSED.discard(target)
        elif target not in _MISSED:  # once, until a later write takes the lock again
            _MISSED.add(target)
            log.warning("actor ledger: the writer lock %s could not be taken (%s); this write is "
                        "skipped and the ledger is unchanged", lock_path(target),
                        "the lock file does not open" if fd is None else "another writer holds it")
        yield held
    finally:
        if fd is not None:
            # Unlock before the close: a process forked while the lock was held
            # shares this open file, and a close alone would leave the lock
            # with that child for as long as it lives.
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
