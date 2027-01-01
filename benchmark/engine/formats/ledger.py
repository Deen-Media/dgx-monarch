"""The count of every byte the sample tool has read, shared by all its users.

One JSON file under one file lock. A download is booked before it starts and
closed with what really came, so workers that run side by side cannot pass the
limit together. A booking whose program died stays booked: the count may be
too high, never too low.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

LIMIT_BYTES = 4_800_000_000


class OverBudgetError(RuntimeError):
    """The download would take the shared total above the limit."""


class DamagedLedgerError(RuntimeError):
    """The ledger cannot be read, so nobody knows how much was spent."""


def write_whole(path: Path, data: bytes) -> None:
    """Write a file so that a reader sees the old or the new one, never a part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    with part.open("wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    part.replace(path)


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``path`` while the block runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


class Ledger:
    """``ledger.json`` in ``root``: bookings, bytes received, and their origin."""

    def __init__(self, root: Path, limit: int = LIMIT_BYTES) -> None:
        self.path = root / "ledger.json"
        self._lock = root / "ledger.lock"
        self.limit = min(limit, LIMIT_BYTES)

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"limit_bytes": LIMIT_BYTES, "total_bytes": 0, "next": 1, "entries": {}}
        try:
            book = json.loads(self.path.read_text())
            if not isinstance(book["entries"], dict) or not isinstance(book["next"], int):
                raise TypeError("entries or next has the wrong type")
            self._sum(book)
        except (ValueError, KeyError, TypeError) as error:
            raise DamagedLedgerError(f"{self.path} cannot be read ({error}). Nothing was fetched.") from error
        return book

    @staticmethod
    def _sum(book: dict[str, Any]) -> int:
        return sum(int(entry["bytes"]) for entry in book["entries"].values())

    def _write(self, book: dict[str, Any]) -> None:
        book["total_bytes"] = self._sum(book)
        write_whole(self.path, json.dumps(book, indent=1).encode())

    def _room(self, book: dict[str, Any], more: int, what: str) -> None:
        spent = self._sum(book)
        if more < 0 or spent + more > self.limit:
            raise OverBudgetError(
                f"{what}: {more / 1e6:.1f} MB more would pass the limit of {self.limit / 1e6:.0f} MB. "
                f"{spent / 1e6:.1f} MB are already booked. Nothing was fetched.")

    def book(self, size: int, origin: dict[str, Any]) -> str:
        """Book ``size`` bytes before a download. Returns the booking number."""
        with file_lock(self._lock):
            book = self._read()
            self._room(book, size, str(origin.get("file", origin.get("url", "download"))))
            number = str(book["next"])
            book["next"] += 1
            book["entries"][number] = {"state": "open", "bytes": size, "at": _now(), **origin}
            self._write(book)
        return number

    def grow(self, number: str, more: int) -> None:
        """Book again what a failed attempt already used."""
        with file_lock(self._lock):
            book = self._read()
            self._room(book, more, "a retry")
            book["entries"][number]["bytes"] += more
            self._write(book)

    def close(self, number: str, received: int, **result: Any) -> None:
        """Replace the booking by the bytes that came, wasted attempts included."""
        with file_lock(self._lock):
            book = self._read()
            book["entries"][number].update({"state": "done", **result, "bytes": received})
            self._write(book)

    def total(self) -> int:
        """Bytes spent and booked until now."""
        with file_lock(self._lock):
            return self._sum(self._read())

    def record_of(self, saved: str) -> dict[str, Any] | None:
        """The newest good entry for a saved piece, by its path under the root."""
        with file_lock(self._lock):
            entries = self._read()["entries"]
        good = [entry for entry in entries.values() if entry.get("saved") == saved and entry.get("sha256")]
        return good[-1] if good else None


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
