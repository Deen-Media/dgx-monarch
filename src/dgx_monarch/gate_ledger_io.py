"""The gate ledger's file halves: the ComfyUI commit it stamps, its locked append and read.

Kept out of ``gate_ledger`` for that module's line limit; ``gate_ledger`` calls
these and re-exports nothing else from here.

Every append takes the advisory exclusive lock, and every read the shared one
for at most ``READ_LOCK_DEADLINE_S``, so a reader never sees a row a live writer
is still writing and never blocks behind a stopped one; a row a crashed writer
left torn still reads as damage. Every append syncs the ledger's directory
after its row, before its writer lets go of the lock, and a sync that fails
fails the append (``NameNotDurable``: the row is in the file all the same). The
process remembers nothing about a ledger between appends and holds no
descriptor of one, so a file deleted, moved or linked away and back is synced
like any other. A writer that finds, once it holds the lock, that the path names
another file than the one it locked opens the path again, and gives up rather
than write a row no reader of the path would see.
"""
from __future__ import annotations

import json
import os
import time
from typing import IO, Any

from .finite_json import replace_nonfinite

# A reader waits at most this long for a writer to let go of the ledger.
READ_LOCK_DEADLINE_S = 1.5
READ_LOCK_POLL_S = 0.01
# How many times one append opens a path that keeps naming another file than the
# one it locked, before it fails.
_OPEN_TRIES = 3


class NameNotDurable(OSError):
    """The row is written and fsynced; the directory sync that follows it failed.

    A reader of the file reads the row. A power cut could still lose the file's
    name, and the row with it, so the append is not reported durable.
    """


def _git_dirs(checkout: str) -> tuple[str, str] | None:
    """(the git dir that holds HEAD, the common dir that holds shared refs), or None.

    ``.git`` is a directory in a plain clone. In a linked worktree or a
    submodule it is a file naming the git dir, and a worktree's git dir names
    the shared one in its ``commondir`` file.
    """
    dot_git = os.path.join(checkout, ".git")
    if os.path.isdir(dot_git):
        return dot_git, dot_git
    if not os.path.isfile(dot_git):
        return None
    line = _first_line(dot_git)
    if not line.startswith("gitdir:"):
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
        dirs = _git_dirs(checkout)
        if dirs is None:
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


def _unlock(handle: IO[bytes]) -> None:
    try:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass


def fsync_directory(directory: str) -> None:
    """Persist a new name in ``directory``; raises OSError when it cannot."""
    directory_fd = os.open(directory or ".", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _still_named(path: str, handle: IO[bytes]) -> bool:
    """Whether ``path`` names the open file; a path that names nothing does not."""
    try:
        return os.path.samestat(os.stat(path), os.fstat(handle.fileno()))
    except FileNotFoundError:
        return False


def _open_locked(path: str, *, strict: bool) -> tuple[IO[bytes], bool]:
    """The ledger at ``path``, opened for append and locked, and whether the lock is held.

    The lock is taken on the file the open found, and the wait for it can be
    long. A ledger deleted, moved aside or replaced in that time leaves the
    writer holding a file the path no longer names: a row written there would
    reach no reader and still be reported durable. So the path is read again
    under the lock, and another file there means open again.
    """
    for _attempt in range(_OPEN_TRIES):
        handle = open(path, "a+b")
        try:
            # One advisory lock covers the complete JSONL record across ComfyUI
            # processes sharing an output directory. A trust-critical RETESTING
            # transaction refuses to proceed without that lock.
            locked = _lock(handle, True, strict=strict)
            if _still_named(path, handle):
                return handle, locked
            if locked:
                _unlock(handle)
        except BaseException:
            handle.close()
            raise
        handle.close()
    raise OSError(f"the gate ledger at {path!r} was replaced {_OPEN_TRIES} times while its "
                  "writer took the lock; the row was not written")


def append_row(path: str, entry: dict[str, Any], *, strict_lock: bool) -> None:
    """Append one JSONL row durably, or raise OSError.

    A non-finite number is written as null, so every row is strict JSON and
    still writable. The row is serialized before the file is opened, so a row
    that cannot be serialized writes nothing. ``NameNotDurable`` is the one
    failure known to leave the row in the file. A failed fsync of the file
    itself raises a plain OSError, though the row may be in it and a new reader
    may read it.
    """
    payload = (json.dumps(replace_nonfinite(entry), separators=(",", ":"),
                          allow_nan=False) + "\n").encode()
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    handle, locked = _open_locked(path, strict=strict_lock)
    with handle:
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() != 0:
                # A process killed mid-record left a torn tail: end that line
                # first, or this row would be glued to it and both lost.
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    handle.write(b"\n")
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            # The bytes are durable; the name that reaches them is durable only
            # once its directory is synced, and nothing this process saw earlier
            # proves it still is (the file may be new, or deleted, moved or
            # linked away and back since). So every append syncs, under the
            # lock: the consent memo syncs its own parent and consent_routes
            # writes this audit row first, so the name must be on disk before
            # anyone returns.
            try:
                fsync_directory(directory)
            except OSError as exc:
                raise NameNotDurable(*exc.args) from exc
        finally:
            if locked:
                _unlock(handle)


def _shared_lock_within(handle: IO[bytes], deadline_s: float) -> bool:
    """Take the shared lock without blocking, polled until ``deadline_s``; True when held."""
    try:
        import fcntl
    except ImportError:
        return False
    stop = time.monotonic() + deadline_s
    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= stop:
                return False
            time.sleep(READ_LOCK_POLL_S)
        except OSError:
            return False


def read_lines(path: str) -> list[bytes]:
    """Every line of the ledger (FileNotFoundError passes).

    Read under the shared lock when a writer lets go of it within
    ``READ_LOCK_DEADLINE_S``, so a live writer's row is never read half written.
    A writer that holds it longer (stopped, frozen, stalled in fsync) is not
    waited for: the read goes on without the lock, as before 1.5, and a torn row
    then reads as damage once. The render path reads here, so it never blocks
    past that bound.
    """
    with open(path, "rb") as handle:
        locked = _shared_lock_within(handle, READ_LOCK_DEADLINE_S)
        try:
            return handle.readlines()
        finally:
            if locked:
                _unlock(handle)
