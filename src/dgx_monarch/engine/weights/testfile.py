"""Make, check and remove a large random file for measuring the drive.

Nothing in the file repeats: every block comes from the system's random source. A
small record beside it holds one checksum per block. The record also marks the file
as ours: nothing without one is ever removed or written over. It is there, marked
as incomplete, before the first byte of the file, so that what a killed run leaves
can be told from somebody else's download.

    python -m dgx_monarch.engine.weights.testfile make   --path FILE [--gib N]
    python -m dgx_monarch.engine.weights.testfile check  --path FILE [--every N]
    python -m dgx_monarch.engine.weights.testfile remove --path FILE
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import tempfile
import threading
import time
import zlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from .buffers import ALIGN, BufferMemoryError, HostBuffer, round_up
from .reader import DirectFile, ReadError, ThreadReader

GIB = 1 << 30
MARK = "dgx-monarch engine test file"
COMPLETE, INCOMPLETE = "complete", "incomplete"
DEFAULT_BLOCK = 4 << 20
DEFAULT_BYTES = 200_886_190_080  # 187.1 GiB: 31 pieces of 6,480,199,680 bytes
KEEP_FREE = 150 * GIB
SPACE_CHECK_EVERY = 256  # blocks between two looks at the free space


class TestFileError(RuntimeError):
    """The file could not be made, is damaged, or is not ours."""

    __test__ = False  # the name starts with Test, and pytest would collect it


@dataclass(frozen=True)
class FileRecord:
    """What the record beside the file says. Without checksums the file was never finished."""

    nbytes: int
    block: int
    checksums: tuple[int, ...]

    @property
    def complete(self) -> bool:
        """Whether the file was written to its end."""
        return bool(self.checksums)


def record_path(path: Path) -> Path:
    """Return where the record of a file lies."""
    return path.with_name(path.name + ".record.json")


def partial_path(path: Path) -> Path:
    """Return the name a file has while it is being written."""
    return path.with_name(path.name + ".partial")


def free_bytes(folder: Path) -> int:
    """Return how many bytes an ordinary user may still write in ``folder``."""
    state = os.statvfs(folder)
    return state.f_bavail * state.f_frsize


def check_space(free: int, wanted: int, keep: int) -> None:
    """Refuse a file that would leave less than ``keep`` bytes free."""
    if free - wanted < keep:
        raise TestFileError(
            f"{free / GIB:.1f} GiB are free. The file needs {wanted / GIB:.1f} and {keep / GIB:.1f} must stay free, "
            f"so {(wanted + keep - free) / GIB:.1f} GiB are missing")


def make(path: Path, nbytes: int = DEFAULT_BYTES, *, block: int = DEFAULT_BLOCK, keep: int = KEEP_FREE,
         threads: int = 8, free: Callable[[Path], int] = free_bytes,
         progress: Callable[[int], None] | None = None) -> FileRecord:
    """Write the file with direct writes, flush it, and give it its name only when it is whole.

    The name is given by a hard link, which fails if somebody else took the name meanwhile.
    """
    if block < ALIGN or block % ALIGN:
        raise ValueError(f"a block is a multiple of {ALIGN} bytes")
    if nbytes <= 0 or threads < 1:
        raise ValueError("a test file needs a size and at least one thread")
    for name in (path, record_path(path), partial_path(path)):
        if name.exists():
            raise TestFileError(f"{name.name} already exists; remove it first")
    nbytes = round_up(nbytes, block)
    check_space(free(path.parent), nbytes, keep)
    partial, ours = partial_path(path), []  # only what this call made is removed after an error
    try:
        _write_record(path, FileRecord(nbytes, block, ()))
        ours.append(record_path(path))
        try:
            fd = os.open(partial, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_DIRECT | os.O_CLOEXEC, 0o600)
        except OSError as error:
            raise TestFileError(f"{partial.name} cannot be made for direct writes: {error.strerror}") from error
        ours.append(partial)
        try:
            os.posix_fallocate(fd, 0, nbytes)
            writer = _Writer(fd, nbytes // block, block, lambda: free(path.parent) >= keep, progress)
            checksums = writer.run(threads)
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(partial, path)
        except FileExistsError as error:
            raise TestFileError(f"{path.name} appeared while the test file was written; it was left alone") from error
        record = FileRecord(nbytes, block, tuple(checksums))
        _replace_record(path, record)
    except BaseException:
        if partial in ours and path.exists() and os.path.samefile(partial, path):
            path.unlink()
        for name in reversed(ours):  # the record last, because it marks the others as ours
            name.unlink(missing_ok=True)
        raise
    partial.unlink()  # stopped before this, the file is whole and has two names; remove knows both
    return record


class _Writer:
    """Threads that each fill and write the next block until all are done or one fails."""

    def __init__(self, fd: int, count: int, block: int, room: Callable[[], bool],
                 progress: Callable[[int], None] | None) -> None:
        self._fd, self._count, self._block = fd, count, block
        self._room, self._progress = room, progress
        self._lock = threading.Lock()
        self._next = 0
        self._errors: list[BaseException] = []
        self._checksums = [0] * count

    def run(self, threads: int) -> list[int]:
        workers = [threading.Thread(target=self._work, name=f"test-file-{i}") for i in range(threads)]
        try:
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
        except BaseException as error:  # a signal, or no more threads: let none write into a closed file
            self._errors.append(error)
            self._wait_for(workers)
            raise
        if self._errors:
            raise self._errors[0]
        return self._checksums

    @staticmethod
    def _wait_for(workers: Sequence[threading.Thread]) -> None:
        """Wait until no thread runs any more, also when further signals arrive."""
        while any(worker.is_alive() for worker in workers):
            try:
                for worker in workers:
                    if worker.is_alive():
                        worker.join()
            except BaseException:
                continue  # the first reason to stop is already on its way

    def _claim(self) -> int | None:
        with self._lock:
            if self._errors or self._next >= self._count:
                return None
            index = self._next
            self._next += 1
        if index % SPACE_CHECK_EVERY == 0 and not self._room():
            raise TestFileError("another program is filling the drive; the space that must stay free is gone")
        return index

    def _work(self) -> None:
        buffer: HostBuffer | None = None
        try:
            buffer = HostBuffer(self._block, "system")  # inside, because a file without one writer is no file
            view = buffer.view()
            while (index := self._claim()) is not None:
                ctypes.memmove(buffer.address, os.urandom(self._block), self._block)
                self._checksums[index] = zlib.crc32(view)
                done = 0
                while done < self._block:
                    done += os.pwritev(self._fd, [view[done:]], index * self._block + done)
                if self._progress is not None:
                    self._progress(self._block)
        except BaseException as error:
            self._errors.append(error)
        finally:
            if buffer is not None:
                buffer.free()


def _dump_record(record: FileRecord, out: TextIO) -> None:
    json.dump({"mark": MARK, "version": 1, "state": COMPLETE if record.complete else INCOMPLETE,
               "checksum": "crc32", "nbytes": record.nbytes, "block": record.block,
               "checksums": list(record.checksums)}, out)
    out.flush()
    os.fsync(out.fileno())


def _write_record(path: Path, record: FileRecord) -> None:
    """Write a first record; fail if there is one."""
    name = record_path(path)
    try:
        with open(name, "x", encoding="utf-8") as out:
            _dump_record(record, out)
    except FileExistsError as error:
        raise TestFileError(f"{name.name} already exists; remove it first") from error
    except BaseException:
        name.unlink(missing_ok=True)
        raise


def _replace_record(path: Path, record: FileRecord) -> None:
    """Put another record in the place of our own, in one step."""
    handle, name = tempfile.mkstemp(prefix=record_path(path).name + ".", dir=path.parent)
    try:
        with open(handle, "w", encoding="utf-8") as out:
            _dump_record(record, out)
        os.replace(name, record_path(path))
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _read_mark(path: Path) -> FileRecord:
    """Read the record of a finished or unfinished file; refuse one that this module did not write."""
    try:
        data: Any = json.loads(record_path(path).read_text(encoding="utf-8"))
        if data["mark"] != MARK or data["version"] != 1 or data["state"] not in (COMPLETE, INCOMPLETE):
            raise ValueError("another mark")
        record = FileRecord(int(data["nbytes"]), int(data["block"]), tuple(data["checksums"]))
        if record.complete != (data["state"] == COMPLETE):
            raise ValueError("the state and the checksums do not agree")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise TestFileError(f"{path.name} has no readable record, so it is not taken for a test file") from error
    return record


def read_record(path: Path) -> FileRecord:
    """Read the record of a whole file; refuse a foreign or unfinished one."""
    record = _read_mark(path)
    if not record.complete:
        raise TestFileError(f"{path.name} was never finished; remove it and make it again")
    if len(record.checksums) * record.block != record.nbytes:
        raise TestFileError(f"the record of {path.name} contradicts itself")
    return record


def damaged_blocks(record: FileRecord, offset: int, data: memoryview) -> list[int]:
    """Return the numbers of the whole blocks in ``data`` whose checksum is wrong; ``offset`` is its place."""
    if offset % record.block or len(data) % record.block:
        raise ValueError("checksums cover whole blocks only")
    first = offset // record.block
    return [first + i for i in range(len(data) // record.block)
            if zlib.crc32(data[i * record.block:(i + 1) * record.block]) != record.checksums[first + i]]


def check(path: Path, every: int = 1) -> int:
    """Read every ``every``-th block and compare its checksum. Returns how many were read."""
    record = read_record(path)
    buffer, backend = HostBuffer(record.block, "system"), ThreadReader(1, record.block)
    numbers = range(0, len(record.checksums), max(1, every))
    try:
        with DirectFile(path) as file:
            if file.nbytes != record.nbytes:
                raise TestFileError(f"{path.name} has {file.nbytes} bytes, its record says {record.nbytes}")
            for number in numbers:
                backend.read(file, number * record.block, buffer.address, record.block)
                if damaged_blocks(record, number * record.block, buffer.view()):
                    raise TestFileError(f"block {number} of {path.name} is damaged")
    finally:
        backend.close()
        buffer.free()
    return len(numbers)


def remove(path: Path) -> list[str]:
    """Remove the file, its record, and what an interrupted run left. Returns the names that were removed.

    Nothing is touched without our own record. Of a finished file the name belongs to us, of an
    unfinished one the partial name; the other name only if it leads to the same file.
    """
    partial, mark = partial_path(path), record_path(path)
    if not any(os.path.lexists(name) for name in (path, partial, mark)):
        return []
    record = _read_mark(path)
    first, second = (path, partial) if record.complete else (partial, path)
    if record.complete and path.exists() and path.stat().st_size != record.nbytes:
        raise TestFileError(f"{path.name} has another size than its record says, so it is not taken for a test file")
    doomed = [first] if first.exists() else []
    if second.exists() and first.exists() and os.path.samefile(first, second):
        doomed.append(second)
    for name in (*doomed, mark):  # the record last, so that an interrupted removal can be repeated
        name.unlink()
    return [name.name for name in (path, partial, mark) if name in (*doomed, mark)]


@contextmanager
def signals_raise() -> Iterator[None]:
    """Turn a polite stop into an exception, so that a half-written file is removed."""
    def stop(number: int, frame: object) -> None:
        raise SystemExit(128 + number)

    names = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    before = [(name, signal.signal(name, stop)) for name in names]
    try:
        yield
    finally:
        for name, handler in before:
            signal.signal(name, handler)


def _report(nbytes: int) -> Callable[[int], None]:
    started, lock, seen = time.monotonic(), threading.Lock(), [0, 0]

    def progress(count: int) -> None:
        with lock:
            seen[0] += count
            if seen[0] - seen[1] >= 5 * GIB or seen[0] >= nbytes:
                seen[1] = seen[0]
                rate = seen[0] / 1e9 / max(1e-9, time.monotonic() - started)
                print(f"{seen[0] / GIB:.1f} of {nbytes / GIB:.1f} GiB written, {rate:.2f} GB/s", flush=True)
    return progress


def main(argv: Sequence[str] | None = None) -> int:
    """Run one of the three commands."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("make", "check", "remove"))
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--gib", type=float, default=DEFAULT_BYTES / GIB, help="size of the file")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--every", type=int, default=1, help="check: read every N-th block only")
    args = parser.parse_args(argv)
    try:
        with signals_raise():
            if args.command == "make":
                wanted = round_up(int(args.gib * GIB), DEFAULT_BLOCK)
                made = make(args.path, wanted, threads=args.threads, progress=_report(wanted))
                print(f"made {args.path.name}: {made.nbytes} bytes in {len(made.checksums)} blocks")
            elif args.command == "check":
                print(f"{check(args.path, args.every)} blocks of {args.path.name} are whole")
            else:
                print("removed: " + (", ".join(remove(args.path)) or "nothing was there"))
    except (TestFileError, ReadError, BufferMemoryError, OSError, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
