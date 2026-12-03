"""What the companion wrote at a --token-file path, so it replaces only its own earlier file.

A path the user names may hold anything, a key with a token's shape
included, so a token's shape proves nothing there. Before it writes the
token, the companion records in its state directory the path and the
SHA-256 of each content it may leave at that path: the new token, and the
earlier token file when the record already named it. It replaces an existing
file only when the record names that path and that exact content. The record
is written before the file, so a start stopped between the two leaves a
record that still names the earlier file and no file it did not write. At
exit the companion removes only the file this run wrote, then the record,
unless a file the record names is still there, as after a failed write.
Standard library only, so the aiohttp-free CLI can import it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import suppress
from pathlib import Path

from . import sign_in

RECORD_FILE = "token-file.json"
_LIMIT = 4096
# Matches no text at all: a file the record does not name is never replaced.
NOTHING = re.compile(r"(?!)")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_record(state: Path) -> dict[str, object] | None:
    try:
        found = sign_in.read_private_file(state / RECORD_FILE, _LIMIT)
        record = json.loads(found[0]) if found is not None else None
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _entry_digests(entry: object, path: Path) -> list[str]:
    if not isinstance(entry, dict) or entry.get("path") != str(path):
        return []
    digests = entry.get("sha256")
    return [value for value in digests if isinstance(value, str)] if isinstance(digests, list) else []


def _recorded(state: Path, path: Path) -> list[str]:
    """The digests the record keeps for path (current or retained prior); none if absent or unreadable."""
    record = _load_record(state)
    if record is None:
        return []
    digests = _entry_digests(record, path)
    previous = _entry_digests(record.get("previous"), path)
    return list(dict.fromkeys([*digests, *previous]))


def _has_recorded_file(path: Path, digests: list[str]) -> bool:
    if not digests:
        return False
    try:
        found = sign_in.read_private_file(path, _LIMIT)
        return found is not None and _digest(found[0].decode("ascii")) in digests
    except (OSError, ValueError):
        return False


def _retained_entry(entry: object, exclude: Path) -> dict[str, object] | None:
    if not isinstance(entry, dict):
        return None
    entry_path = entry.get("path")
    if not isinstance(entry_path, str) or entry_path == str(exclude):
        return None
    digests = _entry_digests(entry, Path(entry_path))
    if _has_recorded_file(Path(entry_path), digests):
        return {"path": entry_path, "sha256": digests}
    return None


def claim(state: Path, path: Path, text: str) -> re.Pattern[str]:
    """Record that text goes to path, before it is written; the pattern of the file it may replace.

    The pattern matches only the content the record already named for path,
    read now, so a file Studio did not write there is refused as taken. A
    path the writer refuses anyway, or a file there the record does not name,
    leaves the record as it was, so an earlier start's file at another path
    stays replaceable. When switching to a new path while an earlier path's
    file is still recorded, keep the earlier path under ``previous`` so a
    failed write or interruption never strands it.
    """
    sign_in.check_target(path, state)
    try:
        found = sign_in.read_private_file(path, _LIMIT)
        old = found[0].decode("ascii") if found is not None else None
    except (OSError, ValueError):
        return NOTHING
    existing = _load_record(state)
    earlier, keep = NOTHING, []
    if old is not None:
        if _digest(old) not in _recorded(state, path):
            return NOTHING
        earlier, keep = re.compile(re.escape(old)), [_digest(old)]
    record: dict[str, object] = {"path": str(path), "sha256": [*keep, _digest(text)]}
    if existing is not None:
        for candidate in (existing, existing.get("previous")):
            retained = _retained_entry(candidate, path)
            if retained is not None:
                record["previous"] = retained
                break
    sign_in.replace_private(state / RECORD_FILE, json.dumps(record).encode("ascii"))
    return earlier


def forget(state: Path, path: Path) -> None:
    """Remove the record of path once no file it names is left there; called at exit.

    When this run's write failed (a full disk, say), an earlier start's file
    the record names is still at path, so the record stays and the next start
    can replace that file. When switching to a new path failed, restore any
    retained prior path's record whose file still sits on disk.
    """
    record = _load_record(state)
    if record is None:
        return
    digests = _entry_digests(record, path)
    if not digests:
        return
    if _has_recorded_file(path, digests):
        return
    previous = record.get("previous")
    if isinstance(previous, dict) and isinstance(previous.get("path"), str):
        prev_path = Path(previous["path"])
        prev_digests = _entry_digests(previous, prev_path)
        if _has_recorded_file(prev_path, prev_digests):
            with suppress(OSError):
                sign_in.replace_private(
                    state / RECORD_FILE,
                    json.dumps({"path": str(prev_path), "sha256": prev_digests}).encode("ascii"),
                )
            return
    with suppress(OSError):
        os.unlink(state / RECORD_FILE)
