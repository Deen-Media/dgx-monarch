"""Small weight files with odd starts, a drive that can be held up or broken, and a GPU that finishes late."""
from __future__ import annotations

import random
import threading
import time
from collections import deque
from pathlib import Path

import pytest

from dgx_monarch.engine.weights.buffers import HostBuffer
from dgx_monarch.engine.weights.fill_stream import FillStream
from dgx_monarch.engine.weights.fills import Fill, fill_of
from dgx_monarch.engine.weights.reader import DirectFile, ReadError, make_backend
from dgx_monarch.engine.weights.slots import SlotPool

NOTHING: frozenset[tuple[int, int]] = frozenset()
CHUNK = 2 * 4096
# Bytes of one head in each plane, in the order of a file: scales first, smaller than a block, then the codes.
HEAD_BYTES = (700, 1400, 9000, 4096 * 5 + 11)
# What lies in front of each plane. Nothing in front of the second and the last: they touch their neighbours.
GAPS = (1003, 0, 77, 0)


class WeightSet:
    """One file for each layer. The last plane ends with the file, and no file is a multiple of a block."""

    def __init__(self, folder: Path, layers: int, heads: int, gaps: tuple[int, ...] = GAPS) -> None:
        self.heads, self.files, self.starts = heads, [], []
        size = 0
        for gap, each in zip(gaps, HEAD_BYTES, strict=True):
            self.starts.append(size + gap)
            size += gap + heads * each
        assert size % 4096
        for layer in range(layers):
            self.files.append(folder / f"layer-{layer}.bin")
            self.files[-1].write_bytes(random.Random(layer).randbytes(size))  # noqa: S311 - only filling
        self.data = [path.read_bytes() for path in self.files]

    def fill(self, layer: int, part: int, heads: range) -> Fill:
        return fill_of(layer, part, [(self.files[layer], start + heads.start * each, len(heads) * each)
                                     for start, each in zip(self.starts, HEAD_BYTES, strict=True)])

    def one(self, layer: int, part: int = 0) -> Fill:
        """Part ``part`` of a layer whose parts are single heads."""
        return self.fill(layer, part, range(part, part + 1))

    def check(self, fill: Fill, slot: memoryview) -> None:
        for cut in fill.cuts:
            assert slot[cut.at:cut.at + cut.nbytes] == self.data[fill.layer][cut.start:cut.start + cut.nbytes], cut


class Drive:
    """A backend that writes down what it reads, can be held up, and can fail once."""

    def __init__(self, name: str = "threads-2") -> None:
        self.reads: list[tuple[int, int]] = []  # first byte and length
        self.open = threading.Event()
        self.open.set()
        self.reading = threading.Event()
        self.fail_at: int | None = None
        self.before = lambda: None
        self.name, self._real = name, make_backend(name, CHUNK)

    def read(self, file: DirectFile, offset: int, address: int, nbytes: int, stopped) -> None:
        self.reading.set()
        while not self.open.wait(0.002):
            if stopped():
                raise ReadError("the read was stopped")
        self.before()
        self.reads.append((offset, nbytes))
        if self.fail_at == len(self.reads):
            raise OSError(5, "Input/output error")
        self._real.read(file, offset, address, nbytes, stopped)

    def close(self) -> None:
        self._real.close()


class Event:
    """The end of everything that was queued on a stream when it was recorded."""

    def __init__(self) -> None:
        self.passed = False

    def query(self) -> bool:
        return self.passed


class LateGpu:
    """Runs kernels long after they were queued. Each stream keeps its own order, and no stream waits for another.

    A kernel looks at its slot only when it ends, so a slot that is filled too early fails the look.
    """

    def __init__(self, seed: int) -> None:
        self._random, self._lock = random.Random(seed), threading.Lock()  # noqa: S311 - only the order
        self._streams: dict[str, deque] = {"maths": deque(), "side": deque()}
        self.wrong, self.looked = [], 0
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._run, name="late-gpu", daemon=True)
        self._thread.start()

    def queue(self, look) -> str:
        """Queue a kernel on one of the streams and return the stream."""
        with self._lock:
            stream = self._random.choice(list(self._streams))
            self._streams[stream].append(look)
        return stream

    def event(self, stream: str) -> Event:
        made = Event()
        with self._lock:
            self._streams[stream].append(made)
        return made

    def _run(self) -> None:
        while True:
            over = self._over.is_set()
            with self._lock:
                full = [queued for queued in self._streams.values() if queued]
                some = self._random.choice(full).popleft() if full else None
                pause = self._random.random() * 0.002
            if some is None:
                if over:
                    return
                time.sleep(0.0002)
            elif isinstance(some, Event):
                some.passed = True
            else:
                time.sleep(pause)
                try:
                    some()
                    self.looked += 1
                except AssertionError as error:
                    self.wrong.append(str(error))

    def finish(self) -> None:
        self._over.set()
        self._thread.join(30)
        assert not self._thread.is_alive()


class Rig:
    """A stream with everything it needs, and a check that it leaves nothing behind."""

    def __init__(self, slots: int, slot_bytes: int, events=None, backend: str = "threads-2") -> None:
        self.events: list[Event] = []  # of every release, for the test to let pass by hand
        self.drive = Drive(backend)
        self.buffers = [HostBuffer(slot_bytes, "system") for _ in range(slots)]
        self.pool = SlotPool(self.buffers, events or self._event)
        self.stream = FillStream(self.drive, self.pool)
        self.stream.wait_limit_s = 30.0

    def _event(self, stream) -> Event:
        self.events.append(Event())
        return self.events[-1]

    def use(self, fill: Fill, weights: WeightSet, passed: bool = True) -> None:
        """Take a fill, look at every plane, and release it."""
        lease = self.stream.take(fill.layer, fill.part)
        weights.check(fill, self.pool.buffer(lease).view())
        before = len(self.events)
        self.stream.release(lease, "stream")
        for event in self.events[before:]:
            event.passed = passed

    def until(self, look) -> None:
        """Wait for something that the reading thread does."""
        ends = time.monotonic() + 30
        while not look():
            assert time.monotonic() < ends, "the reading thread did not get there"
            time.sleep(0.001)

    def close(self) -> None:
        self.drive.open.set()
        self.stream.stop()
        for buffer in self.buffers:
            buffer.free()
        assert not [thread.name for thread in threading.enumerate() if thread.name.startswith("engine-")]


@pytest.fixture(name="weights")
def weight_set(tmp_path):
    made = WeightSet(tmp_path, layers=6, heads=4)
    try:
        DirectFile(made.files[0]).close()
    except ReadError:
        pytest.skip("this file system has no direct reads")
    return made


@pytest.fixture(name="rigs")
def rig_maker(weights):
    made = []

    def make(slots: int, **options) -> Rig:
        made.append(Rig(slots, options.pop("slot_bytes", weights.fill(0, 0, range(4)).slot_bytes), **options))
        return made[-1]

    yield make
    for rig in made:
        rig.close()
