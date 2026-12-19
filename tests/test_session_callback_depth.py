"""Observe the session callback itself across setup lease retirement."""

from contextlib import ExitStack

import pytest

import test_dual_session_ownership as ownership
from dgx_monarch import mesh_session, mesh_setup

rig = ownership.rig
Interrupted = ownership.terminal._Interrupted


def _depths(r):
    return r.lock.depth, r.private.depth


@pytest.fixture
def case(rig, monkeypatch):
    r = rig
    r.session = mesh_session.RenderSession(timeout_s=0)
    r.session.bind(r.handle, guard=r.guard)
    r.private = r.session._state_lock
    r.state = ownership._state(r)
    r.lease = mesh_setup.SetupBoundFuture.prepared(r.handle, ownership.terminal.GEN)
    r.holds = []
    r.calls = []
    r.attempts = []
    r.interrupt = None
    r.failure = Interrupted("session callback interrupted")
    finish = r.session._finish_hold
    add = r.lease.add_finalizer

    def observe(hold):
        r.calls.append((_depths(r), hold, hold in r.session._holds, r.lease.state, r.lease.readers))
        if len(r.calls) == 1 and r.interrupt == "before":
            raise r.failure
        finish(hold)
        if len(r.calls) == 1 and r.interrupt == "after":
            raise r.failure

    def register(callback):
        r.attempts.append(callback)
        if len(r.attempts) == 1:
            r.holds.extend(r.session._holds)
        add(callback)

    monkeypatch.setattr(r.session, "_finish_hold", observe)
    monkeypatch.setattr(r.lease, "add_finalizer", register)
    return r


def _paired(r):
    assert len(r.holds) == 1 and r.session._holds == {r.holds[0]}
    assert r.state.owner is r.session._owner and not r.state.condition.notifications
    assert r.session._closing and not r.calls
    assert r.lease.finalizers == [r.attempts[0]]


def _settled(r, state, depths=(0, 0)):
    assert _depths(r) == depths
    assert r.lease.state == state and not r.lease.readers
    assert not r.lease.finalizers and r.lease._pending_completion is None
    assert not r.lease._delivery_claim
    assert not r.session._holds and not r.session._closing
    assert r.state.owner is None and r.state.condition.notifications == 1
    assert r.session._handle_state is None and r.session._handle_id is None
    assert all(callback is r.attempts[0] for callback in r.attempts)
    assert not r.handle.sample_leases and not r.handle.abandoned_sample_leases


def _delivered(r, state, depths=(0, 0)):
    _settled(r, state, depths)
    assert len(r.holds) == 1 and len(r.calls) == 1
    observed, hold, paired, terminal, readers = r.calls[0]
    assert hold is r.holds[0] and paired and terminal == state and readers == 0
    # Preserve caller recursion. Neither registration lock may add a level.
    assert observed == depths


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("outer", [False, True])
@pytest.mark.parametrize("order", ["terminal first", "during registration", "later", "reader"])
def test_session_callback_owns_no_registration_lock(case, monkeypatch, guarded, outer, order):
    r = case
    guard = r.guard if guarded else None
    if order == "terminal first":
        r.lease.release()
    if order == "during registration":
        register = r.lease.add_finalizer

        def retire_then_register(callback):
            r.session.close()
            assert r.session._closing and r.state.owner is r.session._owner
            r.lease.abandon()
            register(callback)

        monkeypatch.setattr(r.lease, "add_finalizer", retire_then_register)

    with ExitStack() as caller:
        if outer:
            caller.enter_context(r.lock)
            caller.enter_context(r.lock)
            caller.enter_context(r.private)
        depths = (2, 1) if outer else (0, 0)
        assert _depths(r) == depths
        if order == "reader":
            with r.lease.read_authority():
                r.lease.abandon()
                assert r.lease.readers == 1 and r.lease.retire_to == "abandoned"
                r.session.track(r.lease, guard=guard)
                r.session.close()
                _paired(r)
        else:
            r.session.track(r.lease, guard=guard)
            r.session.close()
            if order == "later":
                _paired(r)
                r.lease.abandon()
        assert len(r.attempts) == 1
        _delivered(r, "consumed" if order == "terminal first" else "abandoned", depths)
    ownership._empty(r, r.session)


@pytest.mark.parametrize("guarded", [False, True])
def test_pending_delivery_runs_both_callbacks_outside_registration(case, monkeypatch, guarded):
    r = case
    prior = []
    # Install a separate callback before retirement, outside the session probe.
    mesh_setup.SetupBoundFuture.add_finalizer(r.lease, lambda: prior.append(_depths(r)))
    drain = r.lease._drain_finalization

    def register_before_delivery():
        monkeypatch.setattr(r.lease, "_drain_finalization", drain)
        assert r.lease.state == "abandoned" and r.lease._pending_completion is not None
        assert not prior and not r.lease._delivery_claim
        r.session.track(r.lease, guard=r.guard if guarded else None)
        drain()

    monkeypatch.setattr(r.lease, "_drain_finalization", register_before_delivery)
    r.lease.abandon()
    r.session.close()
    _settled(r, "abandoned")
    assert len(r.calls) == len(prior) == 1
    assert r.calls[0][1:] == (r.holds[0], True, "abandoned", 0)
    assert (prior[0], r.calls[0][0]) == ((0, 0), (0, 0))


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("point", ["before", "after"])
def test_immediate_callback_interruption_preserves_hold_identity(case, guarded, point):
    r = case
    r.lease.abandon()
    r.interrupt = point
    with pytest.raises(Interrupted) as caught:
        r.session.track(r.lease, guard=r.guard if guarded else None)
    assert caught.value is r.failure
    assert r.state.owner is r.session._owner and not r.session._holds
    r.session.close()
    _settled(r, "abandoned")
    assert len(r.attempts) == len(r.holds) == 1
    assert [call[1:] for call in r.calls] == [
        (r.holds[0], True, "abandoned", 0),
        (r.holds[0], point == "before", "abandoned", 0),
    ]
    assert [call[0] for call in r.calls] == [(0, 0), (0, 0)]


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("fault", ["lost entry", "lost return", "rejected"])
def test_registration_recovery_pairs_only_the_original_hold(case, monkeypatch, terminal, fault):
    r = case
    if terminal:
        r.lease.abandon()
    register = r.lease.add_finalizer
    attempts = []
    hold = []

    def interrupted(callback):
        attempts.append(callback)
        if len(attempts) == 1:
            hold.extend(r.session._holds)
            r.session.close()
            assert r.session._closing and r.state.owner is r.session._owner
            if fault == "lost return":
                register(callback)
            raise r.failure
        if fault == "rejected":
            raise RuntimeError("no registration")
        register(callback)

    monkeypatch.setattr(r.lease, "add_finalizer", interrupted)
    with pytest.raises(Interrupted) as caught:
        r.session.track(r.lease, guard=r.guard)
    assert caught.value is r.failure and len(hold) == 1
    assert len(attempts) == (1 if terminal and fault == "lost return" else 2)
    assert all(callback is attempts[0] for callback in attempts)
    if fault == "rejected":
        assert any("no registration" in note for note in r.failure.__notes__)
        assert not r.calls and not r.lease.has_finalizer(attempts[0])
        assert not r.session._holds and r.state.owner is None
        r.lease.abandon()
        _settled(r, "abandoned")
        return
    assert r.holds == hold
    if not terminal:
        _paired(r)
        r.lease.abandon()
    _delivered(r, "abandoned")


@pytest.mark.parametrize("target", ["private", "mesh"])
def test_guard_expiry_distinguishes_admission_from_mandatory_repair(case, target):
    r = case
    r.lease.release()
    lock = r.private if target == "private" else r.lock
    lock.on_acquire = lambda: setattr(r.clock, "now", r.guard.deadline)
    with pytest.raises(TimeoutError):
        r.session.track(r.lease, guard=r.guard)
    assert not r.session._holds and r.state.owner is r.session._owner
    r.session.close()
    if target == "private":
        assert not r.attempts and not r.calls
        _settled(r, "consumed")
    else:
        assert len(r.attempts) == 1
        _delivered(r, "consumed")
