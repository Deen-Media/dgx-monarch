"""Check the shared quote deadline with a virtual transport and clock."""

from collections import deque
from types import SimpleNamespace as NS

import pytest

from dgx_monarch import box_names, mesh_runtime
from dgx_monarch import capacity_agreement as ca
from dgx_monarch import delivery_faults as delivery
from dgx_monarch.nodes import gate_retest
from dgx_monarch.worker_loss import WorkerLostError
from quote_slot_helpers import quote_slots

LIMIT = 0.5


def _future(clock, ready, outcome):
    """Only get is visible to the caller. Record when the bridge actually read the result."""
    waits, observed = [], []

    def get(*, timeout):
        if waits:
            pytest.fail("second get on the same future")
        waits.append((clock.now, timeout))
        clock.now = max(clock.now, min(ready, clock.now + timeout))
        if clock.now < ready:
            raise TimeoutError
        observed.append(clock.now)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return NS(get=get), waits, observed


def _collect(patch, watched, first, peer, *, due=LIMIT, gap=0.0):
    clock = quote_slots(patch, cutoff=LIMIT)
    patch.setattr(delivery, "_SEEN", deque(maxlen=8))
    patch.setattr(box_names, "fleet_boxes", lambda *_: [("a", None), ("b", None)])
    reports = [{"rank": i, "world": 2, "host": h} for i, h in enumerate(("a", "b"))]
    stall = {**reports[1], "setup": True, "quotes": [],
             "stalled": {"held_by": "artifact identity", "held_s": 31.0}}
    if peer == "wrong":
        stall["world"] = 1
    ready = {"early": 0.25, "wrong": 0.25, "late": 0.625, "undated": LIMIT}[peer]
    zero, waits, seen = _future(clock, due, first)
    one, peer_waits, peer_seen = _future(clock, ready, stall)
    name, name_waits, _ = _future(clock, 0.25, "dgxm_worker-live")
    sent = []

    def send(i):
        sent.append(i)
        clock.now += 0.125
        return (zero, one)[i]

    def select(*, hosts, gpus):
        return NS(capacity_quote=NS(call_one=lambda _: send(hosts)))

    def ordinary(future, timeout):
        return mesh_runtime.get_off_loop(future, timeout)

    def read_name():
        assert sent == [0, 1]
        clock.now += gap
        clock.run(2)

    def terminal():
        clock.run(0)
        if peer == "late":
            # Delay the collector after the first failure has been published.
            clock.now = 0.625

    early = peer in ("early", "wrong")
    if watched:
        clock.steps.append(read_name)
    if early:
        clock.steps.append(lambda: clock.run(1))
    clock.steps.append(terminal)

    config = NS(hosts=[NS(address="192.0.2.1"), NS(address="192.0.2.2")]) if watched else None
    workers = NS(extent=NS(labels=["hosts", "gpus"]), slice=select, _name=name)
    handle = NS(world=2, workers=workers, config=config, gpus_per_host=1,
                worker_capabilities=reports, setup_key=(2, 1, 1, 1, False, 2, "auto", True),
                defunct=False, _await_or_evict=ordinary)
    answers = ca.collect(handle, {"specs": [{"slot": "cond"}]}, 2, deadline_s=LIMIT)
    assert sent == [0, 1]
    assert [a.rank for a in answers] == [0, 1]
    assert all(start < LIMIT and start + duration <= LIMIT
               for start, duration in waits + peer_waits)
    assert not clock.steps and not clock.joins
    assert waits == [(0.25 + gap, 0.25 - gap)]
    assert all(start < LIMIT and start + wait <= LIMIT for start, wait in name_waits)
    assert clock.pauses and all(start + wait <= LIMIT for start, wait in clock.pauses)
    assert len(name_waits) == int(watched)
    assert len(waits) == 1 and len(peer_waits) == int(early)
    expected = ([2] if watched else []) + ([1] if early else []) + [0]
    assert [index for index, _, _ in clock.reads] == expected
    if not early:
        clock.run(1)
        assert not peer_waits
    return NS(answers=answers, now=clock.now, joins=clock.joins, waits=waits, seen=seen,
              peer_waits=peer_waits, peer_seen=peer_seen, name_waits=name_waits)


@pytest.mark.parametrize("watched", [False, True])
@pytest.mark.parametrize("error,peer,due", [
    (WorkerLostError, "early", 0.375),
    (WorkerLostError, "wrong", 0.375),
    (TimeoutError, "early", LIMIT),
    (WorkerLostError, "early", LIMIT),
    (RuntimeError, "early", LIMIT),
    (WorkerLostError, "undated", LIMIT),
    (WorkerLostError, "late", LIMIT),
    (TimeoutError, "late", LIMIT),
])
def test_terminal_peer(monkeypatch, watched, error, peer, due):
    first = error("private detail")
    run = _collect(monkeypatch, watched, first, peer, due=due)
    with pytest.raises(ca.FleetQuoteUnavailableError) as caught:
        ca.decide(run.answers, 2, deadline_s=LIMIT)
    assert "private detail" not in str(caught.value)
    assert run.now == (0.625 if peer == "late" else due)
    assert run.seen == [due]
    if error is not TimeoutError and peer != "late":
        assert run.answers[0].failure is first

    # A ready peer must be observed before the budget runs out. A get started
    # after expiry cannot establish when an undated answer became available.
    second = run.answers[1]
    if peer in ("early", "wrong"):
        assert run.peer_seen and run.peer_seen[0] < LIMIT, "missed the ready peer before expiry"
    if peer == "wrong":
        assert "another setup" in second.silent
    assert second.stalled is (peer == "early")
    assert second.silent and not second.quotes
    if second.stalled:
        assert "artifact identity" in second.silent
    typed = error is WorkerLostError and peer == "early"
    expected = ca.FleetQuoteStalledError if typed else ca.FleetQuoteUnavailableError
    assert type(caught.value) is expected
    assert gate_retest.fleet_fault(caught.value) is typed
    if typed:
        assert caught.value.faults == ("WorkerLostError", "IoThreadStalled")


@pytest.mark.parametrize("watched,gap", [(False, 0.0), (True, 0.0), (True, 0.125)])
def test_no_new_budget_for_name_poll_or_join(monkeypatch, watched, gap):
    run = _collect(monkeypatch, watched, TimeoutError(), "undated", gap=gap)
    assert run.answers[0].silent and run.now == LIMIT
    assert run.waits == [(0.25 + gap, 0.25 - gap)]
    assert all(start < LIMIT for start, _ in run.peer_waits)
    assert len(run.name_waits) == int(watched)
    assert all(start + wait <= LIMIT for start, wait in run.name_waits)
    assert not run.joins
