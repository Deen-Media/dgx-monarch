"""Fills in step with a clip: right bytes, right order, no slot filled under a running kernel, one clear error."""
from __future__ import annotations

import os
import threading
import time
from itertools import chain, cycle, repeat
from pathlib import Path

import pytest

from dgx_monarch.engine.api import MachinePlan
from dgx_monarch.engine.planner.reading import fill_order, kept_fills
from dgx_monarch.engine.planner.shares import spread
from dgx_monarch.engine.weights.reader import ReadError
from dgx_monarch.engine.weights.slots import SlotError, SlotState
from engine_fill_helpers import (  # noqa: F401 - the fixtures rigs and weights
    NOTHING,
    LateGpu,
    Rig,
    WeightSet,
    rig_maker,
    weight_set,
)


def bytes_read(fill, weights) -> int:
    """Whole blocks, but nothing from behind the end of the file."""
    size = len(weights.data[fill.layer])
    return sum(min(size, start + nbytes) - start for start, _, nbytes in (cut.blocks for cut in fill.cuts))


# The whole way: plan, order, drive, slots and a GPU that is late

@pytest.mark.parametrize("backend", ["threads-4", "queue-8"])
@pytest.mark.parametrize(("first", "heads", "keep"), [
    (0, 4, 2),  # one machine: a layer is two fills
    (0, 2, 2), (2, 2, 2),  # two machines
    (0, 3, 1), (3, 1, 0),  # two machines with unequal shares
    (0, 4, 6),  # everything stays
])
def test_a_clip_gets_the_bytes_of_the_files_while_the_gpu_is_late(weights, rigs, first, heads, keep, backend):
    steps, slots = 3, 3
    resident = spread(range(6), keep)
    plan = MachinePlan("m", 0, 128, first, heads, 10**9, (), resident, tuple(sorted(set(range(6)) - set(resident))), 100, slots,
                       (), (), (), parts_per_read=2)
    kept, mine = kept_fills(plan), range(first, first + heads)
    fills = {(layer, part): weights.fill(layer, part, mine[2 * part:2 * part + 2])
             for layer, part in set(fill_order(plan, 1))}
    gpu = LateGpu(seed=first + keep)
    rig = rigs(slots + len(kept), events=gpu.event, backend=backend)
    for clip in range(2):
        rig.stream.start((fills[key] for key in fill_order(plan, steps)), kept)
        for key in fill_order(plan, steps):
            lease = rig.stream.take(*key)
            view = rig.pool.buffer(lease).view()
            weights.check(fills[key], view)
            rig.stream.release(lease, gpu.queue(lambda fill=fills[key], view=view: weights.check(fill, view)))
        with pytest.raises(SlotError, match="after the last of"):
            rig.stream.take(0, 0)
        read = [key for key in fill_order(plan, steps) if key not in kept] + ([] if clip else sorted(kept))
        assert rig.stream.counts.fills_read == len(read)
        assert rig.stream.counts.bytes_read == sum(bytes_read(fills[key], weights) for key in read)
    gpu.finish()
    assert gpu.wrong == [] and gpu.looked == 2 * steps * len(fills)


def test_a_released_slot_is_filled_only_after_its_event(weights, rigs):
    rig = rigs(2)
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)
    rig.use(weights.one(0), weights, passed=False)
    rig.use(weights.one(1), weights, passed=False)
    before = [bytes(buffer.view()) for buffer in rig.buffers]
    time.sleep(0.05)
    assert [bytes(buffer.view()) for buffer in rig.buffers] == before
    rig.events[1].passed = True  # the later kernel ends first
    rig.use(weights.one(2), weights, passed=False)
    assert bytes(rig.buffers[0].view()) == before[0]
    rig.events[0].passed = True
    rig.use(weights.one(3), weights)


def test_the_reader_is_as_far_ahead_as_the_slots_allow_and_not_further(weights, rigs):
    rig, asked = rigs(3), []

    def order():
        for fill in cycle([weights.one(layer) for layer in range(5)]):
            asked.append(fill.layer)
            yield fill

    rig.stream.start(order(), NOTHING)
    rig.until(lambda: rig.pool.states() == (SlotState.READY,) * 3)
    rig.use(weights.one(0), weights)
    rig.until(lambda: rig.stream.counts.fills_read == 4)
    time.sleep(0.02)
    assert rig.stream.counts.fills_read == 4 and len(asked) <= 5


def test_an_endless_order_of_kept_fills_is_not_walked_through_in_advance(weights, rigs):
    rig, asked = rigs(2), []

    def order():
        for each in cycle((0, 1)):
            asked.append(each)
            yield weights.one(each)

    rig.stream.start(order(), frozenset({(0, 0), (1, 0)}))
    for each in (0, 1, 0, 1, 0):
        rig.use(weights.one(each), weights)
    time.sleep(0.02)
    assert len(asked) <= 5 + 3 and rig.stream.counts.fills_read == 2


# Orders that cannot work

def test_fills_are_taken_in_the_order_that_was_promised(weights, rigs):
    rig = rigs(3)
    rig.stream.start(iter([weights.one(0), weights.one(1)]), NOTHING)
    with pytest.raises(SlotError, match="layer 1 part 0 was asked for, but layer 0 part 0 is next"):
        rig.stream.take(1, 0)
    with pytest.raises(SlotError, match="layer 0 part 0 is next"):  # the clip is over, whoever asks
        rig.stream.take(0, 0)


@pytest.mark.parametrize(("slots", "layers", "kept"), [(3, (0, 1, 0), ()), (2, (0, 0), ()), (4, (1, 0, 2, 0), ((1, 0),))])
def test_an_order_that_comes_back_to_a_fill_too_soon_fails_each_time(weights, rigs, slots, layers, kept):
    rig = rigs(slots)
    rig.stream.start((weights.one(layer) for layer in layers), frozenset(kept))
    with pytest.raises(SlotError, match="names layer 0 part 0 again before it can be released"):
        for layer in layers:
            rig.use(weights.one(layer), weights)


def test_a_fill_that_is_still_held_cannot_be_taken_again(weights, rigs):
    rig = rigs(1)
    rig.stream.start(repeat(weights.one(0), 2), NOTHING)
    rig.stream.take(0, 0)
    with pytest.raises(SlotError, match="asked for again before it was released"):
        rig.stream.take(0, 0)


def test_a_caller_that_holds_every_slot_is_told_so_at_once(weights, rigs):
    rig = rigs(3)
    rig.stream.start((weights.one(layer) for layer in range(5)), frozenset({(0, 0)}))
    rig.use(weights.one(0), weights)
    rig.stream.take(1, 0)
    rig.stream.take(2, 0)
    with pytest.raises(SlotError, match=r"1 of 3 slots keep their fills and the caller holds layer 1 part 0, layer 2"):
        rig.stream.take(3, 0)


def test_a_pool_without_a_slot_for_the_others_is_refused(weights, rigs):
    rig = rigs(2)
    rig.stream.start((weights.one(layer) for layer in range(3)), frozenset({(0, 0), (1, 0)}))
    with pytest.raises(SlotError, match="no slot is left for layer 2 part 0: all 2 keep their fills"):
        for layer in range(3):
            rig.use(weights.one(layer), weights)
    with pytest.raises(SlotError, match="3 fills cannot stay in 2 slots"):
        rig.stream.start(iter(()), frozenset({(0, 0), (1, 0), (2, 0)}))


def test_an_order_that_breaks_reaches_the_caller(weights, rigs):
    rig = rigs(2)
    rig.stream.start(chain([weights.one(0)], (1 // 0 for _ in range(1))), NOTHING)
    with pytest.raises(SlotError, match="order of the clip failed behind 1 fills") as caught:
        rig.use(weights.one(0), weights)
        rig.stream.take(1, 0)
    assert isinstance(caught.value.__cause__, ZeroDivisionError)


def test_a_fill_that_stays_cannot_have_two_contents(weights, rigs):
    rig = rigs(2)
    rig.stream.start(iter([weights.fill(0, 0, range(1)), weights.fill(0, 0, range(2))]), frozenset({(0, 0)}))
    with pytest.raises(SlotError, match="twice with other bytes"):
        rig.use(weights.fill(0, 0, range(1)), weights)
        rig.stream.take(0, 0)


# Faults of the drive and of the files

def fails(rig: Rig, weights: WeightSet, kind: type, words: str) -> BaseException:
    """Use fills until the clip ends; every later call says the same, and the next clip starts."""
    with pytest.raises(kind, match=words) as caught:
        for layer in range(4):
            rig.use(weights.one(layer), weights)
    with pytest.raises(kind, match=words):
        rig.stream.take(5, 0)
    return caught.value


def test_a_read_that_fails_once_ends_the_clip_and_is_not_tried_again(weights, rigs):
    rig = rigs(2)
    rig.drive.fail_at = 2 * len(weights.one(0).cuts)
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)
    error = fails(rig, weights, ReadError, "layer 1 part 0 could not be read: .*Input/output error")
    assert isinstance(error.__cause__, OSError)
    assert len(rig.drive.reads) == rig.drive.fail_at
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)  # the slot of the broken read is free again
    for layer in range(4):
        rig.use(weights.one(layer), weights)


@pytest.mark.parametrize("missing", [1, 4096, 100_000])
def test_a_file_that_is_too_short_is_named(weights, rigs, missing):
    path = weights.files[1]
    os.truncate(path, path.stat().st_size - missing)
    rig = rigs(2)
    rig.stream.start((weights.fill(layer, 0, range(4)) for layer in range(4)), NOTHING)
    with pytest.raises(ReadError, match=r"layer 1 part 0 could not be read: layer-1.bin ends at byte .* get it again"):
        for layer in range(4):
            rig.use(weights.fill(layer, 0, range(4)), weights)


def test_a_missing_file_is_named(weights, rigs):
    weights.files[1].unlink()
    rig = rigs(2)
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)
    fails(rig, weights, ReadError, "layer-1.bin cannot be opened")


def rewrite(path: Path) -> None:
    path.write_bytes(path.read_bytes())


def rewrite_and_set_the_time_back(path: Path) -> None:
    times = path.stat()
    rewrite(path)
    os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))


def replace_file(path: Path) -> None:
    times = path.stat()
    new = path.with_suffix(".new")
    new.write_bytes(path.read_bytes())
    os.utime(new, ns=(times.st_atime_ns, times.st_mtime_ns))
    new.replace(path)


def longer(path: Path) -> None:
    times = path.stat()
    with path.open("ab") as file:
        file.write(b"more")
    os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))


CHANGES = [rewrite, rewrite_and_set_the_time_back, replace_file, longer, lambda path: os.truncate(path, 5000), Path.unlink]


@pytest.mark.parametrize("change", CHANGES)
def test_a_file_that_changes_while_it_is_read_ends_the_clip(weights, rigs, change):
    rig = rigs(2)
    rig.stream.start((weights.one(layer, part) for part in range(2) for layer in range(4)), NOTHING)
    done = []

    def before() -> None:
        if len(rig.drive.reads) == 6 and not done:
            done.append(change(weights.files[1]))

    rig.drive.before = before
    fails(rig, weights, ReadError, "layer-1.bin was changed while the model was in use")


@pytest.mark.parametrize("change", CHANGES[:-1])
def test_a_file_that_changes_between_two_of_its_reads_ends_the_clip(weights, rigs, change):
    rig = rigs(1)
    rig.stream.start((weights.one(layer, part) for part in range(2) for layer in range(2)), NOTHING)
    rig.use(weights.one(0), weights)
    lease = rig.stream.take(1, 0)
    change(weights.files[0])
    rig.stream.release(lease, "stream")
    rig.events[-1].passed = True
    with pytest.raises(ReadError, match=r"layer-0.bin was changed"):
        rig.stream.take(0, 1)


def test_a_file_that_changes_before_its_first_read_ends_the_clip(weights, rigs):
    rig = rigs(1)
    rig.stream.start((weights.one(layer) for layer in range(2)), NOTHING)
    lease = rig.stream.take(0, 0)
    rewrite(weights.files[1])
    rig.stream.release(lease, "stream")
    rig.events[-1].passed = True
    with pytest.raises(ReadError, match=r"layer-1.bin was changed"):
        rig.stream.take(1, 0)


def test_a_file_that_changes_right_after_the_start_ends_the_clip(weights, tmp_path):
    """The clock that stamps files moves every few milliseconds only, so a stamp can be older than the change."""
    for number in range(20):
        path, go_on = tmp_path / f"new-{number}.bin", threading.Event()
        path.write_bytes(weights.data[0])
        fill = weights.one(0)
        fill = fill._replace(cuts=tuple(cut._replace(file=path) for cut in fill.cuts))
        rig = Rig(1, fill.slot_bytes)
        try:
            time.sleep(0.005)
            rig.stream.start((fill for _ in range(1) if go_on.wait(20)), NOTHING)
            with path.open("r+b") as file:  # without a cut to nothing first, which would stamp it twice
                file.write(weights.data[1])
            go_on.set()
            with pytest.raises(ReadError, match=r"bin was changed"):
                rig.stream.take(0, 0)
                pytest.fail(f"start {number} took the changed file for the one that it began with")
        finally:
            go_on.set()
            rig.close()


def test_a_file_that_is_written_right_before_the_start_is_good(weights):
    for _ in range(20):
        rewrite(weights.files[0])
        rig = Rig(1, weights.one(0).slot_bytes)
        try:
            rig.stream.start(iter([weights.one(0)]), NOTHING)
            rig.use(weights.one(0), weights)
        finally:
            rig.close()


def test_a_kept_fill_of_a_file_that_changed_since_is_not_used_again(weights, rigs):
    rig = rigs(2)
    for clip in range(2):
        rig.stream.start(iter([weights.one(0)]), frozenset({(0, 0)}))
        if clip:
            with pytest.raises(ReadError, match=r"layer-0.bin was changed"):
                rig.stream.take(0, 0)
        else:
            rig.use(weights.one(0), weights)
            rewrite(weights.files[0])


def test_a_slot_that_is_too_small_is_never_written(weights, rigs):
    fill = weights.one(0)
    rig = rigs(1, slot_bytes=fill.slot_bytes - 1)
    rig.stream.start(iter([fill]), NOTHING)
    with pytest.raises(ReadError, match=f"needs a slot of {fill.slot_bytes} bytes"):
        rig.stream.take(0, 0)
    assert rig.drive.reads == [] and set(bytes(rig.buffers[0].view())) == {0}


def test_a_shift_that_is_off_by_one_is_refused(weights, rigs):
    fill = weights.one(0)
    first = fill.cuts[0]
    rig = rigs(1)
    rig.stream.start(iter([fill._replace(cuts=(first._replace(at=first.at + 1), *fill.cuts[1:]))]), NOTHING)
    with pytest.raises(ReadError, match=r"layer 0 part 0 could not be read: .* on a 4096 byte boundary"):
        rig.stream.take(0, 0)


# Waits

def test_a_drive_that_stands_still_is_named_with_the_fill(weights, rigs):
    rig = rigs(2)
    rig.stream.wait_limit_s = 0.05
    rig.drive.open.clear()
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)
    fails(rig, weights, ReadError, "waited 0.05 s for layer 0 part 0: the drive has not delivered it")
    rig.drive.open.set()


def test_a_gpu_that_stands_still_is_not_blamed_on_the_drive(weights, rigs):
    rig = rigs(1)
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)
    rig.use(weights.one(0), weights, passed=False)
    rig.stream.wait_limit_s = 0.05
    with pytest.raises(SlotError, match=r"waited 0.05 s for layer 1 part 0: no slot came free, because the GPU"):
        rig.stream.take(1, 0)


def test_an_order_that_stands_still_is_named(weights, rigs):
    rig, go_on = rigs(1), threading.Event()
    rig.stream.wait_limit_s = 0.05
    rig.stream.start((weights.one(0) for _ in range(1) if go_on.wait(20)), NOTHING)
    with pytest.raises(SlotError, match="the order of the clip does not say what comes next"):
        rig.stream.take(0, 0)
    go_on.set()


def test_the_counters_say_who_held_up_the_caller(weights, rigs):
    rig = rigs(1)
    rig.drive.open.clear()
    rig.stream.start((weights.one(layer) for layer in range(3)), NOTHING)
    threading.Timer(0.1, rig.drive.open.set).start()
    rig.use(weights.one(0), weights)
    first = rig.stream.counts
    assert first.longest_wait_for == (0, 0) and first.longest_wait_s == first.waited_s >= 0.09
    assert first.waited_for_slot_s < 0.05
    rig.use(weights.one(1), weights, passed=False)
    threading.Timer(0.3, setattr, (rig.events[-1], "passed", True)).start()
    rig.use(weights.one(2), weights)
    last = rig.stream.counts
    assert last.longest_wait_for == (2, 0) and last.waited_for_slot_s >= 0.25
    assert last.waited_s >= last.waited_for_slot_s + first.waited_s - first.waited_for_slot_s
    rig.stream.start(iter(()), NOTHING)
    assert rig.stream.counts.waited_s == 0 and rig.stream.counts.longest_wait_for is None
