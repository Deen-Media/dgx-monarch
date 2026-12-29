"""Write a sweep record whole, and read one that may have been cut short.

The runner, the report and tools/campaign_stats.py read the same files, so they
read them through this one reader: a record that does not read is no answer,
never a traceback. What a file made from records may be shared under goes
through one place too: the stand-ins for an operator's own LoRA names. Standard
library only, so a tool can load this file by path.
"""
from __future__ import annotations

import json
import os
import re
import secrets
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from itertools import count
from pathlib import Path


def write_json(path: Path, data: object) -> None:
    """Write ``data`` as JSON under ``path`` whole or not at all.

    The text goes to a unique O_EXCL hidden sibling, reaches the disk, then takes
    the name in one rename, so a kill or a power cut mid-write leaves the old file
    or the new one, never a cut one. The sibling's name ends in ``.tmp``, so no
    reader's ``*.json`` glob takes it. The file gets the mode a plain ``open``
    would give it (0o666 less the umask). A writer killed outright leaves its
    sibling behind, and nothing sweeps those.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    fd = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(data, indent=2, default=str))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(partial)
        raise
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
    return record if isinstance(record, dict) and not _misshapen(record) else None


def _misshapen(record: dict) -> str:
    """The first field whose shape no reader of a record could take, or "".

    The runner, the resume plan and the report read ``cell``, ``pin`` and
    ``fidelity`` as tables, ``fidelity.audio`` as a table whose ``candidate``
    and ``reference`` entries are lists of tables, ``legs`` as a table of
    tables, and ``findings`` and ``notes`` as lists. A record edited by hand
    into another shape would end a report or a resume in a traceback, so it
    reads as unreadable instead, and its neighbours are still read. A field
    that is absent or null has no shape to be wrong.
    """
    for key in ("cell", "pin", "fidelity", "legs"):
        if record.get(key) is not None and not isinstance(record[key], dict):
            return key
    if any(not isinstance(leg, dict) for leg in (record.get("legs") or {}).values()):
        return "legs"
    fidelity = record.get("fidelity") or {}
    audio = fidelity.get("audio")
    if audio is not None:
        if not isinstance(audio, dict):
            return "fidelity.audio"
        for side in ("candidate", "reference"):
            shapes = audio.get(side)
            if shapes is not None and (not isinstance(shapes, list)
                                       or any(not isinstance(item, dict) for item in shapes)):
                return f"fidelity.audio.{side}"
    for key in ("findings", "notes"):
        if record.get(key) is not None and not isinstance(record[key], list):
            return key
    return ""


def whole_name(name: str) -> re.Pattern:
    """``name`` as a whole name, as the RDMA qualifier's disclosure guard reads one.

    A dot may follow, so a qualified host name matches its host too; a letter,
    digit, underscore or hyphen on either side makes it part of another word,
    such as a short host name inside a template's name. Case does not count.
    """
    return re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])", re.IGNORECASE)


def lora_forms(name: str) -> list[str]:
    """Every way a text can name this file: its path, its file name, and either without suffix."""
    path = name.replace("\\", "/")
    leaf = path.rsplit("/", 1)[-1]
    forms = [form for whole in (name, path, leaf)
             for form in (whole, re.sub(r"\.(?:safetensors|sft|ckpt|pt|pth|bin)$", "", whole, flags=re.IGNORECASE))]
    return list(dict.fromkeys(form for form in forms if form))


def lora_stand_ins(names: Iterable[str]) -> dict[str, str]:
    """``lora_N`` for each file, in the order given; every form of its name maps to it.

    A number that would make the name of one of these files is left out.
    """
    files = list(dict.fromkeys(str(name) for name in names if name))
    taken = {form.lower() for name in files for form in lora_forms(name)}
    free = (name for index in count(1) if (name := f"lora_{index}") not in taken)
    found: dict[str, str] = {}
    for name, stand_in in zip(files, free, strict=False):
        for form in lora_forms(name):
            found.setdefault(form, stand_in)
    return found


def names_replacer(stand_ins: Mapping[str, str]) -> Callable[[str], str]:
    """A function that replaces every name in ``stand_ins`` in a text, the longest first."""
    if not stand_ins:
        return lambda text: text
    by_name = {name.lower(): stand_in for name, stand_in in stand_ins.items()}
    either = "|".join(re.escape(name) for name in sorted(by_name, key=lambda form: (-len(form), form)))
    pattern = re.compile(rf"(?<![A-Za-z0-9_-])(?:{either})(?![A-Za-z0-9_-])", re.IGNORECASE)
    return lambda text: pattern.sub(lambda match: by_name[match.group(0).lower()], text)


def surviving_names(text: str, stand_ins: Mapping[str, str]) -> list[str]:
    """The names in ``stand_ins`` that ``text`` still holds."""
    return [name for name in stand_ins if whole_name(name).search(text)]
