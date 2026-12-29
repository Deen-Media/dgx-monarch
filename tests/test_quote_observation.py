"""Exercise quote observation with scheduled callbacks and a virtual clock."""

from asyncio import CancelledError
from collections import deque
from types import SimpleNamespace as NS

import pytest

from dgx_monarch import box_names, mesh_helpers, mesh_runtime, quote_wait
from dgx_monarch import capacity_agreement as ca
from dgx_monarch import delivery_faults as faults
from dgx_monarch import restart_reattach as restart
from dgx_monarch.nodes import gate_retest
from dgx_monarch.worker_loss import WorkerLostError

LIMIT = 0.5
ADDRESSES = ("192.0.2.1", "192.0.2.2")


@pytest.fixture
def schedule(monkeypatch):
    """A slot holds its job until run, including across calls that already returned."""
    clock = NS(now=0.0, slots=[], waits=[], publications=[], pauses=[], steps=deque())
    clock.monotonic = lambda: clock.now
    for module in (ca, quote_wait, restart, faults):
        monkeypatch.setattr(module, "time", clock)

    def launch():
        slot = object()
        clock.slots.append(slot)
        return slot

    def pause(batch, seconds):
        assert 0 < seconds <= clock.cutoff - clock.now
        clock.pauses.append(seconds)
        if clock.steps:
            clock.steps.popleft()()
        else:
            clock.now += seconds

    pool = quote_wait._Readers(3)
    monkeypatch.setattr(pool, "_start", launch)
    monkeypatch.setattr(quote_wait, "_READERS", pool)
    monkeypatch.setattr(quote_wait._Batch, "_pause", pause)
    clock.run = lambda i: pool._run(clock.slots[i])
    monkeypatch.setattr(mesh_runtime, "run_blocking_off_loop", lambda fn, *_: fn())
    monkeypatch.setattr(mesh_helpers, "mark_defunct_preserving_primary",
                        lambda _, exc: clock.publications.append(exc))
    monkeypatch.setattr(faults, "_SEEN", deque(maxlen=8))
    monkeypatch.setattr(box_names, "fleet_boxes", lambda *_: [("a", None), ("b", None)])
    monkeypatch.setattr(box_names, "address_words", lambda _: dict(zip(ADDRESSES, ("a", "b"), strict=True)))
    return clock


def _fleet(clock, outcomes, *, watched=False, delay=0.0):
    def result(index):
        def get(*, timeout):
            assert 0 < timeout <= clock.cutoff - clock.now
            clock.waits.append((index, clock.now, timeout))
            value = outcomes[index]() if callable(outcomes[index]) else outcomes[index]
            if isinstance(value, BaseException):
                raise value
            return value

        return NS(get=get)

    sent = []

    def send(index):
        assert clock.now < clock.cutoff
        sent.append(index)
        clock.now += delay
        return result(index)

    def select(*, hosts, gpus):
        return NS(capacity_quote=NS(call_one=lambda _: send(hosts)))

    clock.cutoff = clock.now + LIMIT
    workers = NS(extent=NS(labels=["hosts", "gpus"]), slice=select, _name=result(None))
    reports = [{"rank": i, "world": 2, "host": h} for i, h in enumerate(("a", "b"))]
    config = NS(hosts=[NS(address=a) for a in ADDRESSES]) if watched else None
    handle = NS(workers=workers, config=config, world=2, setup_generation=1,
                setup_key=(2, 1, 1, 1, False, 2, "auto", True), worker_capabilities=reports)
    handle.collect = lambda indices=None: ca.collect(
        handle, {"specs": [{"slot": "cond"}]}, 2, actor_indices=indices, deadline_s=LIMIT)
    handle.sent = sent
    return handle


def _stall(world=2):
    return {"rank": 1, "world": world, "host": "b", "setup": True, "quotes": [],
            "stalled": {"held_by": "artifact identity", "held_s": 31.0}}


@pytest.mark.parametrize("watched", [False, True])
@pytest.mark.parametrize("error,peer", [
    (WorkerLostError, "early"), (RuntimeError, "early"), (TimeoutError, "early"),
    (WorkerLostError, "wrong"), (WorkerLostError, "late"), (WorkerLostError, "undated"),
])
def test_reversed_completion(schedule, watched, error, peer):
    clock = schedule
    first = error("private detail")

    def slow():
        if watched:
            clock.run(2)
        if peer in ("early", "wrong"):
            clock.now += 0.125
            clock.run(1)
        clock.now = LIMIT
        return first

    handle = _fleet(clock, {0: slow, 1: _stall(1 if peer == "wrong" else 2),
                            None: "dgxm_worker-live"}, watched=watched, delay=0.125)

    def step():
        clock.run(0)
        if peer == "late":
            clock.now += 0.125
        if peer in ("late", "undated"):
            clock.run(1)

    clock.steps.append(step)
    answers = handle.collect()
    assert handle.sent == [0, 1]
    assert [a.rank for a in answers] == [0, 1]
    assert clock.waits[0] == (0, 0.25, 0.25)
    assert [i for i, *_ in clock.waits] == [0] + ([None] if watched else []) + (
        [1] if peer in ("early", "wrong") else [])
    assert answers[0].failure is (None if error is TimeoutError else first)
    assert answers[1].stalled is (peer == "early")
    if peer == "wrong":
        assert "another setup" in answers[1].silent
    with pytest.raises(ca.FleetQuoteUnavailableError) as caught:
        ca.decide(answers, 2, deadline_s=LIMIT)
    typed = error is WorkerLostError and peer == "early"
    assert gate_retest.fleet_fault(caught.value) is typed
    assert "private detail" not in str(caught.value)
    if typed:
        assert caught.value.faults == ("WorkerLostError", "IoThreadStalled")


def test_stalled_reads_hold_slots_through_cancellation_and_timeout(schedule):
    clock = schedule

    def interrupt():
        raise CancelledError

    clock.steps.append(interrupt)
    with pytest.raises(CancelledError):
        _fleet(clock, {}).collect()
    assert _fleet(clock, {}).collect((1,))[0].silent
    for _ in range(8):
        assert all(a.silent for a in _fleet(clock, {}).collect())
    assert len(clock.slots) == 3
    for slot in range(3):
        clock.run(slot)
    assert not clock.waits
    clock.steps.append(lambda: clock.run(0))
    answer, = _fleet(clock, {1: _stall()}).collect((1,))
    assert answer.stalled and answer.rank == 1 and answer.box == "b"
    assert len(clock.slots) == 3


def test_late_read_does_not_publish_or_displace_an_earlier_peer(schedule):
    clock = schedule

    def late():
        clock.run(1)
        clock.now = LIMIT + 0.125
        return WorkerLostError()

    clock.steps.append(lambda: clock.run(0))
    first, second = _fleet(clock, {0: late, 1: _stall()}).collect()
    assert first.silent and first.failure is None and second.stalled
    assert not clock.publications


def test_changed_setup_discards_stale_effects_and_stall(schedule):
    clock = schedule
    handle = _fleet(clock, {0: WorkerLostError(), 1: _stall()})

    def step():
        clock.run(1)
        clock.run(0)
        handle.setup_generation += 1

    clock.steps.append(step)
    answers = handle.collect()
    assert all(a.silent and not a.stalled and a.failure is None for a in answers)
    assert not clock.publications


def test_send_spends_the_remaining_budget(schedule):
    handle = _fleet(schedule, {}, delay=LIMIT)
    assert all(a.silent for a in handle.collect())
    assert handle.sent == [0] and not schedule.slots


def test_interrupt_precedes_supervision(schedule, monkeypatch):
    clock = schedule
    monkeypatch.setattr(restart, "_supervised", lambda _: True)
    monkeypatch.setattr(restart, "read_moves", lambda *_a, **_kw: pytest.fail("unexpected probe"))

    def step():
        clock.run(0)
        clock.run(1)

    clock.steps.append(step)
    with pytest.raises(KeyboardInterrupt):
        _fleet(clock, {0: RuntimeError(), 1: KeyboardInterrupt()}, watched=True).collect()
    assert not clock.publications


@pytest.mark.parametrize("late", [False, True])
def test_one_precheck_with_the_original_failure(schedule, monkeypatch, late):
    clock = schedule
    failure = RuntimeError()
    probes = []

    def read(config, *, timeout, cutoff, handle):
        probes.append((timeout, cutoff))
        clock.now = cutoff + (0.125 if late else 0)
        return restart.Moves(moved=ADDRESSES)

    monkeypatch.setattr(restart, "_supervised", lambda _: True)
    monkeypatch.setattr(restart, "read_moves", read)
    clock.steps.append(lambda: clock.run(0))
    handle = _fleet(clock, {0: failure}, watched=True, delay=0.125)
    if late:
        first, second = handle.collect()
        assert first.failure is failure and second.silent
        assert clock.publications == [failure]
    else:
        with pytest.raises(faults.WorkerDeliveryError) as caught:
            handle.collect()
        assert caught.value.__cause__ is failure and restart.heals_unevicted(caught.value)
        assert not clock.publications
    assert probes == [(0.25, LIMIT)]
    assert clock.waits == [(0, 0.25, 0.25)]


@pytest.mark.parametrize("cost,expected", [(0.125, [LIMIT, 0.375]), (LIMIT, [LIMIT])])
def test_each_generation_host_gets_only_remaining_time(schedule, monkeypatch, cost, expected):
    from dgx_monarch import mesh_attach
    from dgx_monarch.cli import lifecycle, listener_generation

    waits = []

    def local(config, host, script, *, timeout):
        waits.append(timeout)
        schedule.now += cost

    def fleet(config, *, runner, timeout):
        for host in config.hosts:
            runner(config, host, "", timeout=timeout)
        return {}

    monkeypatch.setattr(mesh_attach, "last_dialed", lambda _: None)
    monkeypatch.setattr(lifecycle, "run_on_host", local)
    monkeypatch.setattr(listener_generation, "fleet", fleet)
    config = NS(hosts=[NS(address=a) for a in ADDRESSES])
    moves = restart.read_moves(config, timeout=3.0, cutoff=LIMIT)
    assert moves.verdict == restart.UNKNOWN
    assert waits == expected


@pytest.mark.parametrize("uid,when,ends", [("live", 0.125, True), ("other", 0.125, False), ("live", 0.625, False)])
def test_delivery_requires_timely_mesh_and_target(schedule, uid, when, ends):
    clock = schedule
    handle = _fleet(clock, {None: "dgxm_worker-live"}, watched=True)

    def notify():
        clock.now = 0.125
        faults.record(f"undeliverable dgxm_worker<{uid}>@{ADDRESSES[1]}", now=when)
        clock.run(1)

    clock.steps.append(notify)
    if ends:
        with pytest.raises(faults.WorkerDeliveryError):
            handle.collect((1,))
        assert clock.now == 0.125
    else:
        assert handle.collect((1,))[0].silent and clock.now == LIMIT
    assert clock.waits == [(None, 0.125, 0.375)]
