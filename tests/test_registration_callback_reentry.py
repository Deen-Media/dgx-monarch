"""Observe callbacks already attached when a setup lease retires during registration."""

from contextlib import ExitStack, contextmanager

import pytest

import test_session_callback_depth as depth
from dgx_monarch import mesh_setup

rig = depth.rig
case = depth.case


@pytest.fixture(params=[False, True], ids=["plain", "outer"])
def caller(case, request):
    r = case
    r.prior = []
    r.expected = (2, 1) if request.param else (0, 0)
    with ExitStack() as stack:
        if request.param:
            stack.enter_context(r.lock)
            stack.enter_context(r.lock)
            stack.enter_context(r.private)
            r.lock.outer = 2
        assert depth._depths(r) == r.expected
        yield r
        assert depth._depths(r) == r.expected
    r.lock.outer = 0
    assert depth._depths(r) == (0, 0)


def _install_prior(r, during=None):
    def prior():
        r.prior.append((depth._depths(r), r.lease.state, r.lease.readers))
        if during is not None:
            during()

    # Use the lease's real method before observing the session's separate add.
    mesh_setup.SetupBoundFuture.add_finalizer(r.lease, prior)
    assert r.lease.finalizers == [prior] and not r.attempts
    return prior


def _both_delivered(r):
    assert len(r.prior) == len(r.calls) == 1
    assert not r.session._holds and r.lease._pending_completion is None
    # A later close or drain must not deliver either successful callback again.
    r.lease.abandon()
    r.session.close()
    depth._delivered(r, "abandoned", r.expected)
    assert len(r.prior) == 1 and r.prior[0][1:] == ("abandoned", 0)
    assert r.prior[0][0] == r.expected


@contextmanager
def _track_result(r, interrupted):
    if interrupted:
        with pytest.raises(depth.Interrupted) as caught:
            yield
        assert caught.value is r.failure
    else:
        yield


@pytest.mark.parametrize("mode", [
    "unguarded", "guarded", "lost add", "before release", "after release", "reader",
])
def test_live_append_then_reentrant_retirement(caller, monkeypatch, mode):
    r = caller
    prior = _install_prior(r)
    register = r.lease.add_finalizer

    def retire_after_append(callback):
        register(callback)
        assert r.lease.finalizers == [prior, callback]
        assert r.lease.state == "active" and len(r.session._holds) == 1
        r.session.close()
        assert r.session._closing and r.state.owner is r.session._owner
        r.lease.abandon()
        if mode == "lost add":
            raise r.failure
        if mode in ("before release", "after release"):
            # Arm only the guard exit, after the retirement's own lock exits.
            r.lock.failure = r.failure
            r.lock.point = mode

    monkeypatch.setattr(r.lease, "add_finalizer", retire_after_append)
    guard = None if mode == "unguarded" else r.guard
    if mode == "reader":
        with r.lease.read_authority():
            r.session.track(r.lease, guard=guard)
            assert r.lease.readers == 1 and r.lease.retire_to == "abandoned"
            assert not r.calls and not r.prior
            assert r.session._holds == {r.holds[0]} and r.session._closing
    else:
        with _track_result(r, mode not in ("unguarded", "guarded")):
            r.session.track(r.lease, guard=guard)
    assert r.lock.point is None and len(r.attempts) == 1
    _both_delivered(r)


def _lose_add_return(r, monkeypatch):
    register = r.lease.add_finalizer

    def interrupted(callback):
        register(callback)
        if len(r.attempts) == 1:
            raise r.failure

    monkeypatch.setattr(r.lease, "add_finalizer", interrupted)


@pytest.mark.parametrize("lost", [False, True])
def test_active_drain_owns_callback_appended_by_prior(caller, monkeypatch, lost):
    r = caller
    snapshots = []

    def register_in_delivery():
        claim = r.lease._delivery_claim[None]
        with _track_result(r, lost):
            r.session.track(r.lease, guard=r.guard)
        r.session.close()
        snapshots.append((
            r.lease._delivery_claim.get(None) is claim,
            tuple(r.lease._pending_completion[1]), len(r.calls),
            r.session._closing, r.state.owner is r.session._owner,
        ))

    prior = _install_prior(r, register_in_delivery)
    if lost:
        _lose_add_return(r, monkeypatch)
    r.lease.abandon()
    assert len(r.attempts) == (2 if lost else 1)
    assert snapshots == [(True, (prior, r.attempts[0]), 0, True, True)]
    _both_delivered(r)


@pytest.mark.parametrize("fault", ["none", "lost add", "lost drain entry"])
def test_unclaimed_batch_survives_registration_interruption(caller, monkeypatch, fault):
    r = caller
    prior = _install_prior(r)
    drain = r.lease._drain_finalization
    entries = []

    def deliver():
        entries.append(depth._depths(r))
        if fault == "lost drain entry" and len(entries) == 1:
            raise r.failure
        drain()

    def register_at_handoff():
        monkeypatch.setattr(r.lease, "_drain_finalization", deliver)
        assert not r.lease._delivery_claim and r.lease._pending_completion[1] == [prior]
        with _track_result(r, fault != "none"):
            r.session.track(r.lease, guard=r.guard)
        assert not r.lease._delivery_claim and r.lease._pending_completion is None
        assert len(r.calls) == len(r.prior) == 1
        drain()

    if fault == "lost add":
        _lose_add_return(r, monkeypatch)
    monkeypatch.setattr(r.lease, "_drain_finalization", register_at_handoff)
    r.lease.abandon()
    assert len(r.attempts) == (2 if fault == "lost drain entry" else 1)
    assert entries == [r.expected] * len(r.attempts)
    _both_delivered(r)
