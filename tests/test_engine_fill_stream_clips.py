"""One clip after the other on one stream of fills: what stays, what is dropped, and the end. Then a published file."""
from __future__ import annotations

import os
import pwd
import random
import threading
import time
from itertools import repeat
from pathlib import Path

import pytest

from dgx_monarch.engine.weights.fills import fill_of
from dgx_monarch.engine.weights.slots import SlotError, SlotState
from dgx_monarch.safetensors_header import read_safetensors_header
from engine_fill_helpers import (  # noqa: F401 - the fixtures rigs and weights
    NOTHING,
    LateGpu,
    Rig,
    rig_maker,
    weight_set,
)

REAL = Path(pwd.getpwuid(os.getuid()).pw_dir, "engine-samples", "real")  # the tests run with a home of their own


def test_a_cancelled_clip_leaves_nothing_but_the_kept_fills(weights, rigs):
    kept = frozenset({(1, 0), (4, 0)})
    rig = rigs(4)
    rig.stream.start((weights.one(layer) for layer in range(6)), kept)
    rig.use(weights.one(0), weights)
    rig.use(weights.one(1), weights)
    rig.until(lambda: rig.stream.counts.fills_read >= 3)
    rig.stream.start((weights.one(layer, 1 if layer in (2, 3) else 0) for layer in (1, 2, 3, 4)), kept)
    for layer, part in ((1, 0), (2, 1), (3, 1), (4, 0)):
        rig.use(weights.one(layer, part), weights)
    assert rig.stream.counts.fills_read in (2, 3)  # layer 1 was there; layer 4 only if the first clip got so far


def test_a_clip_that_is_cancelled_in_the_middle_of_a_read_waits_for_it_and_drops_it(weights, rigs):
    rig = rigs(2)
    rig.drive.open.clear()
    rig.stream.start((weights.one(layer) for layer in range(4)), frozenset({(0, 0)}))
    assert rig.drive.reading.wait(20)
    rig.stream.start(iter(()), frozenset({(0, 0)}))  # the kept fill had not arrived, so it is no kept fill yet
    rig.until(lambda: SlotState.FREE in rig.pool.states())
    rig.drive.open.set()
    rig.stream.start(iter([weights.one(0), weights.one(3)]), frozenset({(0, 0)}))
    rig.use(weights.one(0), weights)
    rig.use(weights.one(3), weights)
    assert rig.stream.counts.fills_read == 2


def test_a_lease_of_the_clip_before_stops_the_next_one(weights, rigs):
    rig = rigs(2)
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)
    lease = rig.stream.take(0, 0)
    with pytest.raises(SlotError, match="the clip before still holds layer 0 part 0"):
        rig.stream.start(iter([weights.one(1)]), NOTHING)
    with pytest.raises(SlotError, match="no clip runs"):
        rig.stream.take(1, 0)
    rig.stream.release(lease, "stream")
    rig.stream.start(iter([weights.one(1)]), NOTHING)
    rig.use(weights.one(1), weights)


def test_a_kept_fill_that_is_not_named_any_more_gives_its_slot_back_after_its_last_kernel(weights, rigs):
    rig = rigs(1)
    rig.stream.start(repeat(weights.one(0), 2), frozenset({(0, 0)}))
    for stream in ("maths", "copies"):
        rig.stream.release(rig.stream.take(0, 0), stream)
    assert rig.events == []  # it stays, so nobody needs to know when its kernels end
    rig.stream.start(iter([weights.one(1)]), NOTHING)
    assert len(rig.events) == 2
    rig.events[0].passed = True
    time.sleep(0.02)
    assert rig.pool.states() == (SlotState.IN_USE,)
    rig.events[1].passed = True
    rig.use(weights.one(1), weights)


def test_a_kept_fill_gives_its_slot_back_only_when_its_streams_are_known(weights, rigs):
    rig = rigs(1)
    rig.stream.start(iter([weights.one(0)]), frozenset({(0, 0)}))
    lease = rig.stream.take(0, 0)
    with pytest.raises(SlotError, match="name the streams"):
        rig.stream.release(lease)
    rig.stream.start(iter([weights.one(0)]), frozenset({(0, 0)}))  # as long as it stays, nothing is missing
    assert rig.stream.take(0, 0) == lease
    with pytest.raises(SlotError, match="layer 0 part 0 no longer stays, but it was taken and not released"):
        rig.stream.start(iter([weights.one(1)]), NOTHING)
    for _ in range(2):
        rig.stream.release(lease, "stream")
    rig.stream.start(iter([weights.one(1)]), NOTHING)
    rig.events[-1].passed = True
    rig.use(weights.one(1), weights)


def test_a_kept_fill_with_other_heads_in_the_next_clip_is_read_again(weights, rigs):
    rig = rigs(1)
    for heads, read in ((range(2), 1), (range(2), 0), (range(1, 4), 1)):
        fill = weights.fill(0, 0, heads)
        rig.stream.start(iter([fill]), frozenset({(0, 0)}))
        for event in rig.events:
            event.passed = True
        rig.until(lambda read=read: rig.stream.counts.fills_read == read or rig.events)
        for event in rig.events:
            event.passed = True
        rig.use(fill, weights)
        assert rig.stream.counts.fills_read == read


def test_stop_ends_every_wait_and_leaves_no_thread(weights, rigs):
    rig = rigs(2)
    with pytest.raises(SlotError, match="call start first"):
        rig.stream.take(0, 0)
    rig.drive.open.clear()
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)
    threading.Timer(0.05, rig.stream.stop).start()
    with pytest.raises(SlotError, match="the clip was ended while layer 0 part 0 was asked for"):
        rig.stream.take(0, 0)
    rig.stream.stop()
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("engine-")]
    for call in (lambda: rig.stream.start(iter(()), NOTHING), lambda: rig.stream.take(0, 0)):
        with pytest.raises(SlotError, match=r"stopped for good|no clip runs"):
            call()


def test_a_lease_can_be_released_after_the_end(weights, rigs):
    rig = rigs(2)
    rig.stream.start((weights.one(layer) for layer in range(4)), NOTHING)
    lease = rig.stream.take(0, 0)
    rig.stream.stop()
    rig.stream.release(lease, "stream")


def test_many_clips_cancelled_anywhere_never_give_a_wrong_byte(weights, rigs):
    chance, gpu = random.Random(7), LateGpu(seed=7)  # noqa: S311 - only the order
    rig = rigs(5, events=gpu.event)
    for _ in range(25):
        kept = frozenset(chance.sample([(layer, 0) for layer in range(6)], chance.randrange(3)))
        layers = list(range(6)) * 2
        rig.stream.start((weights.one(layer) for layer in layers), kept)
        for layer in layers[:chance.randrange(len(layers) + 1)]:
            lease = rig.stream.take(layer, 0)
            fill, view = weights.one(layer), rig.pool.buffer(lease).view()
            weights.check(fill, view)
            rig.stream.release(lease, gpu.queue(lambda fill=fill, view=view: weights.check(fill, view)))
    rig.stream.stop()
    gpu.finish()
    assert gpu.wrong == []


# A published file

def test_a_piece_of_a_published_file_arrives_as_it_is():
    """Some experts of one head of every packed plane, and the end of the file. About 60 MB, each byte read twice."""
    path = next(iter(sorted(REAL.glob("nvfp4/model-00020-of-*.safetensors"))), None)
    if path is None:
        pytest.skip("the published files are not on this machine")
    planes = []
    for plane in read_safetensors_header(path).tensors.values():
        if len(plane.shape) == 3:
            expert = plane.nbytes // plane.shape[0]
            planes.append((path, plane.start + 5 * 256 * expert, 32 * expert))  # the first 32 experts of head 5
    size = path.stat().st_size
    planes.append((path, size - 1_000_001, 1_000_001))
    assert len(planes) == 5 and size % 4096 and {start % 4 for _, start, _ in planes} > {0}
    fill = fill_of(0, 0, planes)
    assert fill.slot_bytes < 100_000_000
    rig = Rig(1, fill.slot_bytes, backend="threads-8")
    try:
        rig.stream.start(iter([fill]), NOTHING)
        view = rig.pool.buffer(rig.stream.take(0, 0)).view()
        with path.open("rb") as file:
            for cut in fill.cuts:
                file.seek(cut.start)
                assert view[cut.at:cut.at + cut.nbytes] == file.read(cut.nbytes)
    finally:
        rig.close()
