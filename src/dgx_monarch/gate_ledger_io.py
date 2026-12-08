"""The gate ledger's file halves: the ComfyUI commit it stamps, its locked append and read.

Kept out of ``gate_ledger`` for that module's line limit; ``gate_ledger`` calls
these and re-exports nothing else from here.

Every append takes the advisory exclusive lock, and every read the shared one
for at most ``READ_LOCK_DEADLINE_S``, so a reader never sees a row a live writer
is still writing and never blocks behind a stopped one; a row a crashed writer
left torn still reads as damage. Until a directory sync has succeeded in this
process for the very file a ledger path names (its first row, a retry after a
failed sync, or a file made again at the path after a delete or a move), every
append syncs the directory before its writer lets go of the lock, so no writer
returns before the file's name is on disk, and a sync that fails fails the
append.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import IO, Any

from .finite_json import replace_nonfinite

# A reader waits at most this long for a writer to let go of the ledger.
READ_LOCK_DEADLINE_S = 1.5
READ_LOCK_POLL_S = 0.01
# Process lifetime, at most _SYNCED_MAX: a ledger path, and a read-only descriptor
# of the very file whose name a directory sync made durable. The open descriptor
# keeps that file's inode allocated, so a file made later at the path can never
# read as the same one, a reused inode number included. Forgetting an entry at
# the bound costs its path one more directory sync and nothing else.
_SYNCED_FILE: dict[str, int] = {}
_SYNCED_MAX = 8
_SYNCED_LOCK = threading.Lock()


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


def _same_file(held: int, handle: IO[bytes]) -> bool:
    """Whether the held descriptor and the open ledger are one file."""
    return os.path.samestat(os.fstat(held), os.fstat(handle.fileno()))


def _close_quietly(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _name_is_synced(path: str, handle: IO[bytes]) -> bool:
    """Whether the open ledger is the file whose name this process made durable.

    Any other answer forgets the path: no entry, an empty file (a new name,
    whatever its identity reads), or another file than the one synced (the
    ledger deleted or moved aside and made again, by this process or another).
    """
    with _SYNCED_LOCK:
        held = _SYNCED_FILE.get(path)
        if held is None:
            return False
        try:
            same = os.fstat(handle.fileno()).st_size != 0 and _same_file(held, handle)
        except OSError:
            same = False
        if not same:
            _close_quietly(_SYNCED_FILE.pop(path))
        return same


def _remember_synced(path: str, handle: IO[bytes]) -> None:
    """After a directory sync succeeded: hold the file it made durable.

    The descriptor is opened anew (a duplicate of the writer's would share its
    advisory lock), without blocking should the path now name a pipe, and kept
    only when it is the writer's own file; a path swapped in between stays
    unremembered, and its next append syncs again.
    """
    try:
        held = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                       | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        return
    with _SYNCED_LOCK:
        try:
            same = _same_file(held, handle)
        except OSError:
            same = False
        if not same:
            _close_quietly(held)
            return
        stale = _SYNCED_FILE.pop(path, None)
        if stale is not None:
            _close_quietly(stale)
        while len(_SYNCED_FILE) >= _SYNCED_MAX:
            _close_quietly(_SYNCED_FILE.pop(next(iter(_SYNCED_FILE))))
        _SYNCED_FILE[path] = held


def append_row(path: str, entry: dict[str, Any], *, strict_lock: bool) -> None:
    """Append one JSONL row durably, or raise OSError.

    A non-finite number is written as null, so every row is strict JSON and
    still writable. The row is serialized before the file is opened, so a row
    that cannot be serialized writes nothing.
    """
    payload = (json.dumps(replace_nonfinite(entry), separators=(",", ":"),
                          allow_nan=False) + "\n").encode()
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    with open(path, "a+b") as handle:
        # One advisory lock covers the complete JSONL record across ComfyUI
        # processes sharing an output directory. A trust-critical RETESTING
        # transaction refuses to proceed without that lock.
        locked = _lock(handle, True, strict=strict_lock)
        try:
            handle.seek(0, os.SEEK_END)
            # Decided, and a stale entry forgotten, before anything is written: a
            # sync that fails below then leaves nothing for the retry to trust.
            synced = _name_is_synced(path, handle)
            if handle.tell() != 0:
                # A process killed mid-record left a torn tail: end that line
                # first, or this row would be glued to it and both lost.
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    handle.write(b"\n")
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            if not synced:
                # The bytes are durable, the file's name maybe not yet: a new or
                # recreated file, or one whose first sync failed. The consent memo syncs its parent
                # and consent_routes writes this audit row first, so the name must
                # be on disk before anyone returns; until one sync has made it so,
                # every append syncs again and fails when the sync fails.
                fsync_directory(directory)
                _remember_synced(path, handle)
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
