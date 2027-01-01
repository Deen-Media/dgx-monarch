"""The record of a job on the drive: whole at every moment, also when the power goes.

The folder of a job holds ``steps`` with the saved steps, the record of each
rank, and the film at the end. A record that still says ``running`` while no
job runs belongs to one that was killed.
"""
from __future__ import annotations

import logging
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..api.codec import from_json, to_json
from ..api.jobs import JobState
from ..output.mp4 import UNFINISHED
from .record import RankRecord, StepRecord

FILM = "clip.mp4"
_log = logging.getLogger(__name__)


def steps_folder(folder: Path) -> Path:
    """Return the folder of the saved steps."""
    return folder / "steps"


def record_path(folder: Path, rank: int) -> Path:
    """Return the file of one rank's record."""
    return folder / f"record-rank{rank}.json"


def read_record(folder: Path, rank: int) -> RankRecord | None:
    """Return the record of an earlier run in this folder, or None when there is none that can be read."""
    path = record_path(folder, rank)
    if not path.exists():
        return None
    try:
        return from_json(path.read_bytes(), RankRecord)
    except ValueError as error:
        _log.warning("the record %s of an earlier run cannot be read (%s), so the times of its steps are lost",
                     path.name, error)
        return None


def finished_before(folder: Path, rank: int) -> bool:
    """Whether the folder holds a finished job with its film."""
    return (folder / FILM).exists() and (old := read_record(folder, rank)) is not None and old.state is JobState.FINISHED


class Journal:
    """Writes the record again after each thing that happened. ``record`` is what was written last."""

    def __init__(self, folder: Path, record: RankRecord) -> None:
        """Keep the record of an earlier run under another name, clear away what a killed run left, and write the first one.

        The earlier record also keeps its own name until the new one takes it, so a kill in between loses nothing.
        """
        self._path = record_path(folder, record.rank)
        folder.mkdir(parents=True, exist_ok=True)
        for left in folder.glob(f"{UNFINISHED}*"):  # an unfinished film. Its maker held the lock that we hold now
            shutil.rmtree(left)
        if self._path.exists():
            _write_whole(_free_name(self._path), self._path.read_bytes())
        self.record = record
        self._write()

    def change(self, **changes: Any) -> RankRecord:
        """Replace fields of the record and write it."""
        self.record = replace(self.record, **changes)
        self._write()
        return self.record

    def step(self, row: StepRecord) -> RankRecord:
        """Add a finished step."""
        return self.change(steps=(*self.record.steps, row))

    def _write(self) -> None:
        _write_whole(self._path, to_json(self.record).encode())


def _write_whole(path: Path, data: bytes) -> None:
    """Write beside ``path`` and rename, so that the name never shows half a file."""
    unfinished = path.with_suffix(".part")
    with open(unfinished, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(unfinished, path)
    entry = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(entry)
    finally:
        os.close(entry)


def _free_name(path: Path) -> Path:
    """The next name with a number: record-rank0.1.json is the oldest."""
    number = 1
    while (found := path.with_suffix(f".{number}.json")).exists():
        number += 1
    return found
