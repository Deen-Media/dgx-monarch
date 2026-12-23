"""How far the clock that dates the state directory's files is behind this host's.

A file server dates the files on a network home with its own clock. A time
that this host recorded, such as a service's start, compares with a file's
only after that difference. Standard library only, like ``unit_state``.
"""
from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path


def written_ns(directory: Path) -> int:
    """The time the file system gives a file written now; the file is private and gone when this returns."""
    with tempfile.TemporaryFile(dir=directory) as stream:
        stream.write(b"\n")
        stream.flush()
        os.fsync(stream.fileno())  # the server's own time, not one this host keeps for it
        return os.fstat(stream.fileno()).st_mtime_ns


class FilesBehind:
    """The difference in nanoseconds, measured at the first call only; 0 when the files' clock is not behind."""

    def __init__(self, directory: Path, now: Callable[[], float]) -> None:
        self._directory, self._now = directory, now
        self._behind: int | None = None

    def __call__(self) -> int:
        if self._behind is None:
            before = int(self._now() * 1_000_000_000)
            try:
                self._behind = max(0, before - written_ns(self._directory))
            except OSError:
                self._behind = 0
        return self._behind
