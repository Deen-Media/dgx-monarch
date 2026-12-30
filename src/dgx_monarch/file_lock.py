"""Wait for another process's advisory file lock, but never without end.

A process that is stopped while it holds a lock (Ctrl-Z, a frozen cgroup, a disk that does
not answer) never lets it go, and a render that needs the lock must not wait with it. The
caller decides what a missed lock means; this module waits, says what for, and names the
command that shows the holder.
"""
from __future__ import annotations

import shlex
import time

from .log import get_logger

log = get_logger(__name__)

# How long a writer waits for its turn. A holder writes one row or one small file, which
# takes well under a second on a disk that answers.
WRITE_DEADLINE_S = 30.0
_TOLD_AFTER_S = 2.0
_POLL_S = 0.01


def flock_within(fd: int, op: int, deadline_s: float, *, path: str | None = None) -> bool:
    """Try nonblocking ``flock`` until ``deadline_s``; True when held, False on timeout.

    With ``path``, one log line after two seconds names the file whose lock it waits for.
    """
    import fcntl

    started = time.monotonic()
    told = path is None
    while True:
        try:
            fcntl.flock(fd, op | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            waited = time.monotonic() - started
            if waited >= deadline_s:
                return False
            if not told and waited >= _TOLD_AFTER_S:
                told = True
                log.warning("waiting up to %.3g s for the lock on %s, which another process holds; "
                            "`%s` shows which one", deadline_s, path, holder_command(str(path)))
            time.sleep(min(_POLL_S, deadline_s - waited))


def holder_command(path: str) -> str:
    """The shell command that names the processes that have ``path`` open."""
    return f"fuser -v {shlex.quote(path)}"


def missed(path: str, waited_s: float) -> str:
    """What a caller says when the time was up: the file, the wait, and how to end it."""
    return (f"another process held the lock on {path!r} for more than {waited_s:g} s; "
            f"`{holder_command(path)}` shows which one: let it go on (`fg` in its terminal) "
            "or end it, then try again")
