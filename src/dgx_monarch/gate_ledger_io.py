"""The gate ledger's file halves: the ComfyUI commit it stamps, its locked append and read.

Kept out of ``gate_ledger`` for that module's line limit; ``gate_ledger`` calls
these and re-exports nothing else from here.

Every append takes the advisory exclusive lock, and every read the shared one,
so a reader never sees a row a live writer is still writing; a row a crashed
writer left torn still reads as damage. The first row of a new file syncs the
directory before its writer lets go of the lock, so no other writer can return
before the file's name is on disk, and a sync that fails fails the append.
"""
from __future__ import annotations

import json
import os
from typing import IO, Any

from .finite_json import replace_nonfinite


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
            first = handle.tell() == 0
            if not first:
                # A process killed mid-record left a torn tail: end that line
                # first, or this row would be glued to it and both lost.
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    handle.write(b"\n")
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            if first:
                # The bytes are durable, the new file's name not yet. The consent
                # memo syncs its parent and consent_routes writes this audit row
                # first, so the name must be on disk before anyone returns.
                fsync_directory(directory)
        finally:
            if locked:
                _unlock(handle)


def read_lines(path: str) -> list[bytes]:
    """Every line of the ledger, read under the shared lock (FileNotFoundError passes)."""
    with open(path, "rb") as handle:
        locked = _lock(handle, False, strict=False)
        try:
            return handle.readlines()
        finally:
            if locked:
                _unlock(handle)
