"""The consent memo's file on disk: strict reads, atomic writes, and setting bad bytes aside.

``consent_store`` owns the memo's shape, its locks and its log lines; this module
only reads and writes the file at the path it is given, so the store's callers
and tests keep patching ``consent_store.MEMO_PATH`` alone. It imports nothing of
the package: the store stays a stdlib-light driver module.

A read tells three things apart. A missing file is an empty memo. A file the OS
will not let us read (``ConsentStoreError``) says nothing about its bytes, so a
write must not replace it. A file read whole whose bytes are not a memo object
(``MemoUndecodableError``) holds no grant anyone can honor, so the store sets it
aside and starts empty, which drops every grant and fails safe.
"""
from __future__ import annotations

import json
import os
from typing import Any


class ConsentStoreError(OSError):
    """A consent could not be durably persisted or removed."""


class MemoUndecodableError(ConsentStoreError):
    """The memo was read whole and its bytes are not a memo (not JSON, not an object)."""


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
    replaced. The caller holds the store's locks, so no writer races the name.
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
    fsync_parent(path)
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
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(memo, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        fsync_parent(path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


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
