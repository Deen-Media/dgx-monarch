"""Direct reads from the drive into slots that the GPU can address.

Reads use O_DIRECT only. The page cache would take memory that the clip needs,
and buffered reads slow down badly once memory is short. Two backends do the
same work: several threads with one read each, or one thread with many queued
reads. Which is quicker depends on the drive, so it is measured.
"""
from __future__ import annotations

import ctypes
import itertools
import os
import threading
import time
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol

from .aio import ReadQueue
from .buffers import ALIGN, HostBuffer
from .slots import Lease, SlotError, SlotPool

DEFAULT_CHUNK = 4 << 20


class ReadError(RuntimeError):
    """A read failed, came up short, or broke the rules of direct reads."""


class ReadStopped(ReadError):
    """The read was told to stop before it was complete."""


def _never() -> bool:
    return False


class DirectFile:
    """A file opened for direct reads. It refuses a file system that does not take them."""

    def __init__(self, path: str | Path) -> None:
        try:
            self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
        except OSError as error:
            raise ReadError(f"{Path(path).name} cannot be opened for direct reads: {error.strerror}") from error
        self.nbytes = os.fstat(self.fd).st_size

    def close(self) -> None:
        """Close the file."""
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> DirectFile:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        self.close()


class Backend(Protocol):
    """One way to fill memory from a file."""

    name: str

    def read(self, file: DirectFile, offset: int, address: int, nbytes: int,
             stopped: Callable[[], bool] = _never) -> None:
        """Fill ``nbytes`` at ``address``. When it returns or raises, no read is in flight any more."""
        ...

    def close(self) -> None:
        """Give back threads and queues."""
        ...


def _check(file: DirectFile, offset: int, address: int, nbytes: int) -> None:
    for name, value in (("offset", offset), ("address", address), ("length", nbytes)):
        if value % ALIGN:
            raise ReadError(f"direct reads need a {name} on a {ALIGN} byte boundary, not {value}")
    if offset < 0 or nbytes <= 0 or offset + nbytes > file.nbytes:
        raise ReadError(f"bytes {offset} to {offset + nbytes} do not lie in a file of {file.nbytes}")


def _check_chunk(chunk: int) -> None:
    if chunk < ALIGN or chunk % ALIGN:
        raise ValueError(f"a chunk is a multiple of {ALIGN} bytes, not {chunk}")


class ThreadReader:
    """Several threads, each with one read at a time."""

    def __init__(self, threads: int, chunk: int = DEFAULT_CHUNK) -> None:
        _check_chunk(chunk)
        self.name, self.threads, self.chunk = f"threads-{threads}", threads, chunk
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="engine-read")

    def read(self, file: DirectFile, offset: int, address: int, nbytes: int,
             stopped: Callable[[], bool] = _never) -> None:
        """Fill the memory; the threads take the next chunk as they become idle."""
        _check(file, offset, address, nbytes)
        starts, lock, broken = itertools.count(0, self.chunk), threading.Lock(), threading.Event()

        def work() -> None:
            try:
                while not broken.is_set():
                    with lock:
                        start = next(starts)
                    if start >= nbytes:
                        return
                    if stopped():
                        raise ReadStopped("the read was stopped")
                    _read_chunk(file.fd, offset + start, address + start, min(self.chunk, nbytes - start))
            except BaseException:
                broken.set()
                raise

        tasks = []
        try:
            for _ in range(self.threads):
                tasks.append(self._pool.submit(work))
        except BaseException:  # no further thread could be started; those that run must end first
            broken.set()
            raise
        finally:
            wait(tasks)  # all of them, so that no thread writes into the slot after an error
        for task in tasks:
            task.result()

    def close(self) -> None:
        """End the threads."""
        self._pool.shutdown()


def _read_chunk(fd: int, offset: int, address: int, nbytes: int) -> None:
    target = memoryview((ctypes.c_ubyte * nbytes).from_address(address)).cast("B")
    done = 0
    while done < nbytes:
        count = os.preadv(fd, [target[done:]], offset + done)
        done += _checked(count, nbytes - done, offset + done)


def _checked(count: int, wanted: int, offset: int) -> int:
    if count < 0:
        raise ReadError(f"the read at {offset} failed: {os.strerror(-count)}")
    if count == 0 or (count < wanted and count % ALIGN):
        raise ReadError(f"the file ended {wanted - count} bytes early at {offset + count}")
    return count


def read_last_block(file: DirectFile, address: int) -> int:
    """Read the piece of a block that a file ends with. A direct read asks for the whole block and gets that piece."""
    wanted = file.nbytes % ALIGN
    target = memoryview((ctypes.c_ubyte * ALIGN).from_address(address)).cast("B")
    count = os.preadv(file.fd, [target], file.nbytes - wanted)
    if count != wanted:
        raise ReadError(f"{count} bytes came from the end of the file instead of {wanted}")
    return count


class QueueReader:
    """One thread with many reads queued at the drive."""

    def __init__(self, depth: int, chunk: int = DEFAULT_CHUNK) -> None:
        _check_chunk(chunk)
        self.name, self.depth, self.chunk = f"queue-{depth}", depth, chunk
        self._queue = ReadQueue(depth)

    def read(self, file: DirectFile, offset: int, address: int, nbytes: int,
             stopped: Callable[[], bool] = _never) -> None:
        """Fill the memory, keeping the queue as full as the kernel allows."""
        _check(file, offset, address, nbytes)
        todo = [(start, min(self.chunk, nbytes - start)) for start in range(0, nbytes, self.chunk)]
        todo.reverse()
        running: dict[int, tuple[int, int]] = {}
        try:
            while todo or running:
                if stopped():
                    raise ReadStopped("the read was stopped")
                while todo and not self._queue.full:
                    start, length = todo[-1]
                    tag = self._queue.submit(file.fd, offset + start, address + start, length)
                    if tag is None:
                        break
                    running[tag] = todo.pop()
                for tag, count in self._queue.collect():
                    start, length = running.pop(tag)
                    done = _checked(count, length, offset + start)
                    if done < length:
                        todo.append((start + done, length - done))
        finally:
            while self._queue.in_flight:  # the kernel must not write into the slot after an error
                self._queue.collect()

    def close(self) -> None:
        """Give the queue back to the kernel."""
        self._queue.close()


def make_backend(name: str, chunk: int = DEFAULT_CHUNK) -> ThreadReader | QueueReader:
    """Build a backend from its name: ``threads-8`` or ``queue-32``."""
    kind, _, count = name.partition("-")
    if kind not in ("threads", "queue") or not count.isdigit() or int(count) < 1:
        raise ValueError(f"a backend is threads-N or queue-N, not {name!r}")
    return ThreadReader(int(count), chunk) if kind == "threads" else QueueReader(int(count), chunk)


@dataclass(frozen=True)
class Piece:
    """One filling of a slot: a name and where it lies in the file."""

    key: Hashable
    offset: int
    nbytes: int


@dataclass(frozen=True)
class ReadSample:
    """One finished filling. ``waited_s`` is how long the drive stood still for want of a free slot."""

    key: Hashable
    ended_at: float
    seconds: float
    waited_s: float
    checked_s: float
    nbytes: int


class LayerStream:
    """Reads pieces in order into the slots, from the last one on to the first one again.

    One thread reads ahead as far as the slots allow. The caller takes each
    piece in the same order, queues its kernels, and releases it with the
    streams those kernels run on.
    """

    def __init__(self, file: DirectFile, backend: Backend, pool: SlotPool, pieces: Sequence[Piece],
                 check: Callable[[Piece, memoryview], None] | None = None) -> None:
        if not pieces:
            raise ValueError("there is nothing to read")
        self.samples: list[ReadSample] = []
        self._file, self._backend, self._pool, self._pieces, self._check = file, backend, pool, pieces, check
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="engine-read-ahead", daemon=True)

    def start(self) -> None:
        """Begin to read ahead."""
        self._thread.start()

    def take(self, key: Hashable, timeout: float | None = None) -> Lease:
        """Wait for a piece and claim its slot."""
        return self._pool.take(key, timeout)

    def buffer(self, lease: Lease) -> Any:
        """Return the buffer of a claimed slot."""
        return self._pool.buffer(lease)

    def release(self, lease: Lease, *streams: Any) -> None:
        """Hand a slot back once its last kernel is queued."""
        self._pool.release(lease, *streams)

    def raise_error(self) -> None:
        """Raise what ended the reading early, also when nobody has asked for the piece that failed."""
        self._pool.raise_error()

    def stop(self) -> None:
        """End the reading. When this returns, nothing writes into the slots any more."""
        self._stop.set()
        self._pool.close()
        if self._thread.ident is not None:
            self._thread.join()

    def _run(self) -> None:
        try:
            for piece in itertools.cycle(self._pieces):
                before = time.perf_counter()
                lease = self._pool.begin_read(piece.key)
                started = time.perf_counter()
                buffer: HostBuffer = self._pool.buffer(lease)
                if buffer.nbytes < piece.nbytes:
                    raise ReadError(f"{piece.key!r} has {piece.nbytes} bytes and the slot {buffer.nbytes}")
                self._backend.read(self._file, piece.offset, buffer.address, piece.nbytes, self._stop.is_set)
                read = time.perf_counter()
                if self._check is not None:
                    self._check(piece, buffer.view()[:piece.nbytes])
                ended = time.perf_counter()
                self.samples.append(ReadSample(piece.key, ended, read - started, started - before, ended - read,
                                               piece.nbytes))
                self._pool.finish_read(lease)
        except BaseException as error:
            if not self._stop.is_set():
                self._pool.fail(error if not isinstance(error, SlotError) else SlotError(str(error)))
