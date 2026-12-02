"""Write a sweep record whole, and read one that may have been cut short.

The runner, the report and tools/campaign_stats.py read the same files, so they
read them through this one reader: a record that does not read is no answer,
never a traceback. Standard library only, so a tool can load this file by path.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def write_json(path: Path, data: object) -> None:
    """Write ``data`` as JSON under ``path`` whole or not at all.

    The text goes to a hidden sibling, reaches the disk, then takes the name
    in one rename, so a kill or a power cut mid-write leaves the old file or
    the new one, never a cut one. The sibling's name ends in ``.tmp``, so no
    reader's ``*.json`` glob takes it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.tmp")
    with open(partial, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(data, indent=2, default=str))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def read_record(path: Path) -> dict | None:
    """A record's contents, {} when there is none, None when it cannot be read.

    An unreadable record was cut short before writes were whole, or edited by
    hand. It is not settled, so every reader treats it as no answer.
    """
    if not path.is_file():
        return {}
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        return None
    return record if isinstance(record, dict) else None
