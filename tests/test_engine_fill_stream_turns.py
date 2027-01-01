"""Whole clips on a stream of fills under thousands of orders of the threads, with cancels, faults and a late GPU."""
from __future__ import annotations

import ctypes
import os
import random
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.engine.weights import fill_stream, slots
from dgx_monarch.engine.weights.buffers import ALIGN, HostBuffer
from dgx_monarch.engine.weights.fills import Fill, fill_of
from dgx_monarch.engine.weights.reader import DirectFile, ReadError
from dgx_monarch.engine.weights.slots import SlotError, SlotState
from engine_turns import Turns

LAYERS = 5
ROUNDS = int(os.environ.get("ENGINE_TURNS", "200"))  # a check of a change to the stream takes 2000 and more
Key = tuple[int, int]


class Files:
    """A file for each layer with four planes of any size. ``cut`` gives one part of its heads."""

    def __init__(self, folder: Path, chance: random.Random) -> None:
        self.heads = chance.randint(2, 4)
        self.paths, self.data, self.planes = [], [], []
        for layer in range(LAYERS):
            planes, size = [], chance.randrange(3000)
            for _ in range(4):
                each = chance.choice((chance.randint(1, 900), chance.randint(900, 9000), ALIGN))
                planes.append((size, each))
                size += self.heads * each + chance.choice((0, 0, chance.randrange(5000)))
            size = planes[-1][0] + self.heads * planes[-1][1]
            self.paths.append(folder / f"layer-{layer}.bin")
            self.data.append(chance.randbytes(size))
            self.paths[-1].write_bytes(self.data[-1])
            self.planes.append(planes)

    def cut(self, layer: int, part: int, heads: range) -> Fill:
        return fill_of(layer, part, [(self.paths[layer], start + heads.start * each, len(heads) * each)
                                     for start, each in self.planes[layer]])

    def same(self, fill: Fill, slot: memoryview) -> bool:
        return all(slot[cut.at:cut.at + cut.nbytes] == self.data[fill.layer][cut.start:cut.start + cut.nbytes]
                   for cut in fill.cuts)


class Gpu:
    """Runs what was queued whenever it gets the turn: streams in any order, each one in its own."""

    def __init__(self, turns: Turns) -> None:
        self.turns, self.queues, self.wrong = turns, {name: deque() for name in ("maths", "side")}, []
        self.looked, self.busy, self.over = 0, False, False
        self.slow, self.pauses = turns.random.random(), turns.random.choice((2, 6, 40))  # chance of "side"; a kernel's length
        turns.threading.Thread(target=self._run, name="gpu").start()

    @property
    def idle(self) -> bool:
        return not self.busy and not any(self.queues.values())

    def event(self, stream: str) -> SimpleNamespace:
        made = SimpleNamespace(passed=False)
        made.query = lambda: made.passed
        self.queues[stream].append(made)
        return made

    def _run(self) -> None:
        while True:
            self.turns.wait(lambda: self.over or any(self.queues.values()))
            if not any(self.queues.values()):
                return
            first, second = self.queues["maths"], self.queues["side"]
            if not first or (second and self.turns.random.random() < self.slow):
                first = second
            self.busy = True
            some = first.popleft()
            for _ in range(self.turns.random.randrange(self.pauses)):
                self.turns.pause()
            if isinstance(some, SimpleNamespace):
                some.passed = True
            else:
                self.looked += 1
                self.wrong += some()
            self.busy = False


class Drive:
    """Brings the bytes of the file piece by piece over rubbish, and breaks when it is told to."""

    name = "turns"

    def __init__(self, turns: Turns) -> None:
        self.turns, self.break_at, self.reads, self.closing, self.closed = turns, -1, 0, False, False

    def read(self, file: DirectFile, offset: int, address: int, nbytes: int, stopped) -> None:
        assert not self.closed
        self.reads += 1
        ctypes.memset(address, 0xEE, nbytes)
        target = memoryview((ctypes.c_ubyte * nbytes).from_address(address)).cast("B")
        for at in range(0, nbytes, 2 * ALIGN):
            self.turns.pause()
            if stopped():
                raise ReadError("the read was stopped")
            if self.reads == self.break_at:
                raise OSError(5, "Input/output error")
            os.preadv(file.fd, [target[at:at + 2 * ALIGN]], offset + at)

    def close(self) -> None:
        assert not self.closing, "two threads close the drive together"
        self.closing = True
        self.turns.pause()
        self.closing, self.closed = False, True


class Round:
    """Some clips one after the other on one stream, and what must be true of each."""

    def __init__(self, number: int, files: Files, turns: Turns) -> None:
        self.chance, self.files, self.turns = random.Random(number), files, turns  # noqa: S311 - only the order
        chance = self.chance
        self.parts = chance.choice((1, 2))
        self.borders = self._borders()
        whole = max(files.cut(layer, 0, range(files.heads)).slot_bytes for layer in range(LAYERS))
        self.gpu, self.drive = Gpu(turns), Drive(turns)
        self.buffers = [HostBuffer(whole, "system") for _ in range(chance.randint(1, 6))]
        self.pool = slots.SlotPool(self.buffers, self.gpu.event)
        self.stream = fill_stream.FillStream(self.drive, self.pool)
        self.there: dict[Key, Fill] = {}  # kept fills that arrived and were kept ever since
        self.queued = 0
        self.stopping = False

    def _borders(self) -> list[int]:
        middle = self.chance.randint(1, self.files.heads - 1)
        return [0, middle, self.files.heads] if self.parts == 2 else [0, self.chance.randint(1, self.files.heads)]

    def _plan(self) -> tuple[list[Key], frozenset[Key], int]:
        """The fills of a step, those that stay, and the number of steps, all such that the pool can do it."""
        fills = [(layer, part) for layer in range(LAYERS) for part in range(self.parts)]
        while True:
            kept = self.chance.sample(range(LAYERS), self.chance.randint(0, LAYERS))
            stay = frozenset(each for each in fills if each[0] in kept)
            room, others = len(self.buffers) - len(stay), len(fills) - len(stay)
            if (room >= 0 and not others) or 1 <= room <= others:
                return fills, stay, self.chance.randint(1, 3)

    def clip(self) -> None:
        chance = self.chance
        if chance.random() < 0.2:
            self.borders = self._borders()  # the heads moved
        step, kept, steps = self._plan()
        fills = {key: self.files.cut(*key, range(self.borders[key[1]], self.borders[key[1] + 1])) for key in step}
        order, room = step * steps, len(self.buffers) - len(kept)
        reads_before, broken = self.drive.reads, chance.random() < 0.15
        self.drive.break_at = reads_before + chance.randint(1, 20) if broken else -1
        self.there = {key: fill for key, fill in self.there.items() if key in kept and fill == fills[key]}
        new = [key for key in sorted(kept) if key not in self.there]
        stop = chance.choice(("before", "after")) if chance.random() < 0.08 else None
        if stop == "before":
            self._stop()
        try:
            self.stream.start((fills[key] for key in order), kept)
        except SlotError as error:
            assert self.stopping and "stopped for good" in str(error), error
            return
        if stop == "after":
            self._stop()
        until = chance.choice((len(order), len(order), chance.randint(0, len(order))))
        held: list[tuple] = []
        try:
            for key in order[:until]:
                while len([each for each in held if each[0] not in kept]) >= room > 0 or (held and chance.random() < 0.7):
                    self._release(*held.pop(chance.randrange(len(held))))
                for each in [each for each in held if each[0] == key]:
                    held.remove(each)
                    self._release(*each)
                lease = self.stream.take(*key)
                held.append((key, lease, fills[key]))
                assert self.files.same(fills[key], self.pool.buffer(lease).view()), f"wrong bytes of {key}"
                if key in kept:
                    self.there[key] = fills[key]
        except ReadError as error:
            assert broken and "Input/output error" in str(error), error
            until = -1
        except SlotError as error:
            assert self.stopping and ("was ended" in str(error) or "no clip runs" in str(error)), error
            until = -1
        finally:
            if chance.random() < 0.3:  # the reader gets as far as it can, and nothing is open on the GPU
                self.turns.wait(lambda: self.gpu.idle)
                for _ in range(100):
                    self.turns.pause()
            while held:  # as a caller does that leaves every bank, also after an error of its own
                self._release(*held.pop())
        if until == len(order):
            counts = self.stream.counts
            assert counts.fills_read == len([key for key in order if key not in kept]) + len(new)
            assert self.drive.reads - reads_before <= 4 * counts.fills_read
            if not self.stopping and chance.random() < 0.2:
                with pytest.raises(SlotError, match="after the last of"):
                    self.stream.take(0, 0)
        else:
            self._find_what_arrived(kept)

    def _stop(self) -> None:
        self.stopping = True
        self.turns.threading.Thread(target=self.stream.stop, name="stopper").start()

    def _find_what_arrived(self, kept: frozenset[Key]) -> None:
        """After a cancel only the stream knows which kept fills are complete. They must hold the bytes of their cuts."""
        self.stream._end_clip()
        self.there = {}
        for key, each in self.stream._kept.items():
            assert key in kept
            if each.cuts is not None:
                self.there[key] = Fill(*key, each.cuts)
                view = self.pool._slots[each.lease.slot].buffer.view()
                assert self.files.same(self.there[key], view), f"wrong bytes stay of {key}"

    def _release(self, key: Key, lease: slots.Lease, fill: Fill) -> None:
        """Queue kernels that look at the slot only when they run, on one stream or both, and give the slot back."""
        view = self.pool.buffer(lease).view()
        streams = self.chance.choice((("maths",), ("side",), ("maths", "side")))
        for stream in streams:
            self.queued += 1
            self.gpu.queues[stream].append(
                lambda: [] if self.files.same(fill, view) else [f"{key} was filled under a kernel"])
        self.stream.release(lease, *streams)

    def end(self) -> None:
        if not self.stopping:
            self.stream.start(iter(()), frozenset())
            self.turns.wait(lambda: self.gpu.idle)
            assert set(self.pool.states()) == {SlotState.FREE}, "a slot is lost"
        self.stream.stop()
        self.gpu.over = True
        self.turns.wait(lambda: len(self.turns.threads) == 1)
        assert self.drive.closed and self.gpu.wrong == [] and self.gpu.looked == self.queued
        assert self.turns.broken == []
        assert self.turns.clock < 10, "somebody waited to the limit, because nobody woke him"
        for buffer in self.buffers:
            buffer.free()


@pytest.fixture(name="files", scope="module")
def many_files(tmp_path_factory):
    chance, made = random.Random(1), []  # noqa: S311 - only filling
    for _ in range(20):
        made.append(Files(tmp_path_factory.mktemp("weights"), chance))
    try:
        DirectFile(made[0].paths[0]).close()
    except ReadError:
        pytest.skip("this file system has no direct reads")
    return made


@pytest.mark.parametrize("group", range(4))
def test_no_order_of_the_threads_gives_a_wrong_byte_a_lost_slot_or_a_wait_without_end(files, monkeypatch, group):
    for number in range(group, ROUNDS, 4):
        turns = Turns(number, (0.02, 0.1, 0.4)[number % 3], fill_stream, slots)
        for module in (fill_stream, slots):
            monkeypatch.setattr(module, "threading", turns.threading)
            monkeypatch.setattr(module, "time", turns.time)
        try:
            with turns:
                each = Round(number, files[number % len(files)], turns)
                for _ in range(each.chance.randint(1, 4)):
                    if not each.stopping:
                        each.clip()
                each.end()
        except BaseException as error:
            raise AssertionError(f"round {number}: {type(error).__name__}: {error}") from error
