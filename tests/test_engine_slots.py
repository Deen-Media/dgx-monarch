"""Read slots: a slot is refilled only after the GPU events of its last kernels have passed."""
from __future__ import annotations

import threading
import time

import pytest

from dgx_monarch.engine.weights.slots import SlotError, SlotPool, SlotState, SlotTimeout

SHORT = 0.05


class Event:
    """An event the test lets pass by hand."""

    def __init__(self, stream):
        self.stream, self.passed = stream, False

    def query(self):
        return self.passed


class Source:
    """Records which events the pool asked for."""

    def __init__(self):
        self.events = []

    def __call__(self, stream):
        self.events.append(Event(stream))
        return self.events[-1]


def _pool(count=1):
    source = Source()
    return SlotPool([f"buffer-{i}" for i in range(count)], source), source


def _used(pool, key="a", *streams):
    pool.finish_read(pool.begin_read(key, SHORT))
    lease = pool.take(key, SHORT)
    pool.release(lease, *(streams or ("stream",)))
    return lease


def test_a_slot_goes_through_its_four_states_in_order():
    pool, source = _pool()
    assert pool.states() == (SlotState.FREE,)
    filling = pool.begin_read("a", SHORT)
    assert pool.states() == (SlotState.READING,)
    pool.finish_read(filling)
    assert pool.states() == (SlotState.READY,)
    lease = pool.take("a", SHORT)
    assert pool.states() == (SlotState.IN_USE,)
    pool.release(lease, "stream")
    assert pool.states() == (SlotState.IN_USE,)
    source.events[0].passed = True
    assert pool.states() == (SlotState.FREE,)


def test_a_released_slot_is_not_refilled_while_its_kernel_runs():
    pool, source = _pool()
    _used(pool)
    with pytest.raises(SlotTimeout):
        pool.begin_read("b", SHORT)
    source.events[0].passed = True
    assert pool.begin_read("b", SHORT).slot == 0


def test_every_stream_that_used_the_slot_must_have_passed():
    pool, source = _pool()
    _used(pool, "a", "maths", "copies")
    assert [event.stream for event in source.events] == ["maths", "copies"]
    source.events[1].passed = True
    with pytest.raises(SlotTimeout):
        pool.begin_read("b", SHORT)
    source.events[0].passed = True
    pool.begin_read("b", SHORT)


def test_release_without_a_stream_is_refused_and_frees_nothing():
    pool, source = _pool()
    pool.finish_read(pool.begin_read("a", SHORT))
    lease = pool.take("a", SHORT)
    with pytest.raises(SlotError, match="name the streams"):
        pool.release(lease)
    assert pool.states() == (SlotState.IN_USE,)
    assert source.events == []


def test_the_event_is_recorded_at_the_release_and_not_before():
    pool, source = _pool()
    pool.finish_read(pool.begin_read("a", SHORT))
    lease = pool.take("a", SHORT)
    assert source.events == []
    pool.release(lease, "stream")
    assert len(source.events) == 1


def test_an_event_source_that_fails_leaves_the_slot_in_use():
    def broken(stream):
        raise RuntimeError("no event")

    pool = SlotPool(["buffer"], broken)
    pool.finish_read(pool.begin_read("a", SHORT))
    lease = pool.take("a", SHORT)
    with pytest.raises(RuntimeError, match="no event"):
        pool.release(lease, "stream")
    assert pool.states() == (SlotState.IN_USE,)
    with pytest.raises(SlotTimeout):
        pool.begin_read("b", SHORT)


def test_a_lease_is_dead_after_its_release():
    pool, source = _pool()
    old = _used(pool)
    for use in (lambda: pool.buffer(old), lambda: pool.release(old, "stream"), lambda: pool.finish_read(old)):
        with pytest.raises(SlotError, match="no longer belongs"):
            use()
    source.events[0].passed = True
    new = pool.begin_read("a", SHORT)
    pool.finish_read(new)
    pool.take("a", SHORT)
    # The same slot, the same key and the same state as before, but another filling.
    with pytest.raises(SlotError, match="no longer belongs"):
        pool.release(old, "stream")
    assert len(source.events) == 1


def test_a_slot_that_is_still_being_read_cannot_be_taken():
    pool, _ = _pool()
    filling = pool.begin_read("a", SHORT)
    with pytest.raises(SlotTimeout):
        pool.take("a", SHORT)
    with pytest.raises(SlotError):
        pool.release(filling, "stream")


def test_a_taken_slot_is_taken_once():
    pool, _ = _pool()
    pool.finish_read(pool.begin_read("a", SHORT))
    pool.take("a", SHORT)
    with pytest.raises(SlotTimeout):
        pool.take("a", SHORT)


def test_the_oldest_filling_of_a_key_is_taken_first():
    pool, _ = _pool(2)
    first, second = pool.begin_read("a", SHORT), pool.begin_read("a", SHORT)
    pool.finish_read(second)
    pool.finish_read(first)
    assert pool.take("a", SHORT).filling == first.filling


def test_a_failed_read_reaches_the_one_who_waits():
    pool, _ = _pool()
    pool.begin_read("a", SHORT)
    threading.Timer(0.02, pool.fail, [OSError("the drive is gone")]).start()
    with pytest.raises(SlotError) as caught:
        pool.take("a", 5)
    assert isinstance(caught.value.__cause__, OSError)


def test_closing_wakes_everyone_who_waits():
    pool, _ = _pool()
    threading.Timer(0.02, pool.close).start()
    started = time.monotonic()
    with pytest.raises(SlotError, match="closed"):
        pool.take("a", 5)
    assert time.monotonic() - started < 4


def test_two_threads_never_hold_one_slot_together():
    """A fake GPU finishes each kernel late; the buffer must keep its content until then."""
    buffers = [[None], [None]]
    queue, lock, wrong = [], threading.Lock(), []

    def source(stream):
        event = Event(stream)
        with lock:
            queue.append(event)
        return event

    pool = SlotPool(buffers, source)
    rounds = 200

    def read():
        for number in range(rounds):
            lease = pool.begin_read(number, 20)
            pool.buffer(lease)[0] = number
            pool.finish_read(lease)

    reader = threading.Thread(target=read)
    reader.start()
    running = []
    for number in range(rounds):
        lease = pool.take(number, 20)
        buffer = pool.buffer(lease)
        pool.release(lease, "stream")
        running.append((buffer, number, queue[-1]))
        if len(running) == 2:  # the oldest kernel ends only now
            buffer, expected, event = running.pop(0)
            if buffer[0] != expected:
                wrong.append((expected, buffer[0]))
            event.passed = True
    for _, _, event in running:
        event.passed = True
    reader.join(20)
    assert not reader.is_alive()
    assert wrong == []


def test_a_filling_that_nobody_takes_gives_its_slot_back():
    pool, source = _pool()
    half = pool.begin_read("a", SHORT)
    pool.drop(half)
    whole = pool.begin_read("b", SHORT)
    pool.finish_read(whole)
    pool.drop(whole)
    assert pool.states() == (SlotState.FREE,) and source.events == []
    for lease in (half, whole):
        with pytest.raises(SlotError, match="no longer belongs"):
            pool.drop(lease)


def test_a_slot_that_the_gpu_got_cannot_be_dropped():
    pool, _ = _pool()
    pool.finish_read(pool.begin_read("a", SHORT))
    lease = pool.take("a", SHORT)
    with pytest.raises(SlotError, match="no longer belongs"):
        pool.drop(lease)
    pool.release(lease, "stream")
    with pytest.raises(SlotError, match="no longer belongs"):
        pool.drop(lease)
    assert pool.states() == (SlotState.IN_USE,)


def test_one_wait_can_be_ended_without_ending_the_pool():
    pool, _ = _pool()
    lease = pool.begin_read("a", SHORT)
    stopped = threading.Event()
    threading.Timer(0.02, lambda: (stopped.set(), pool.wake())).start()
    with pytest.raises(SlotError, match="told to stop"):
        pool.begin_read("b", 20, stopped.is_set)
    pool.finish_read(lease)
    assert pool.take("a", SHORT) == lease
