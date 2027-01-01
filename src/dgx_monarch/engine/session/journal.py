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
        """Set the record of an earlier run aside, clear away what a killed run left, and write the first one."""
        self._path = record_path(folder, record.rank)
        folder.mkdir(parents=True, exist_ok=True)
        for left in folder.glob(f".{Path(FILM).stem}-*"):  # an unfinished film. Its maker held the lock that we hold now
            shutil.rmtree(left)
        if self._path.exists():
            os.replace(self._path, _free_name(self._path))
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
        text, unfinished = to_json(self.record), self._path.with_suffix(".part")
        with open(unfinished, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(unfinished, self._path)
        entry = os.open(self._path.parent, os.O_RDONLY)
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
