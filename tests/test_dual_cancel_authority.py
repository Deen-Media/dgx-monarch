"""Keep the prepared cancellation identity through a priced collective send."""
from __future__ import annotations

import pytest

from test_dual_cancel_identity import (
    _ID,
    _PATHS,
    BINDING,
    ArtifactBindingError,
    CancelledError,
    _admitted,
    _released,
    cancel_landing,
    dual_bake_wait,
)
from test_dual_cancel_identity import rig as rig

_OTHER = "d" * 32
_SIBLING = "c" * 32
_ROUND = [("prequote", 0), ("prequote", 1)]
_BOTH = [*_ROUND, ("parity", 0), ("parity", 1)]


def _sibling(rig):
    sibling = rig.prepare("ordinary", rid=_SIBLING, early=True)
    rig.submit(sibling)
    _admitted(rig, sibling)
    sibling.original = sibling.stamp.attempt
    assert sibling.original.sent and cancel_landing.landing(rig.handle)
    return sibling


def _survived(rig, sibling, *, debt=False):
    h = rig.handle
    assert h.sample_leases == {3: 1}
    assert h.abandoned_sample_leases == ({3: 1} if debt else {})
    assert sibling.lease._registered and sibling.lease._terminal_state() is None
    assert sibling.lease.future is rig.samples[0][1]
    assert sibling.lease._cancel_request is sibling.stamp
    assert sibling.stamp.attempt is sibling.original and sibling.original.sent
    assert not sibling.stamp.retired and sibling.stamp.generation == 3
    assert not h.lock.depth and not any(o.live() for o in h._dual_render_owners)
    assert not rig.warnings
    # Even an admission without a lease can suppress the surviving job's advice.
    assert h._cancel_admissions == {sibling.stamp}
    assert cancel_landing.landing(h)
    sibling.lease.release()
    assert not h.sample_leases and not h._cancel_admissions
    assert h.abandoned_sample_leases == ({3: 1} if debt else {})


def _priced(rig, path, *, parity=True):
    assert rig.sends == (_BOTH if parity else _ROUND)
    ordinary, paired = rig.prices
    assert BINDING not in ordinary
    assert paired["in_place_bake_proven"] is (path == "sealed")
    if path == "sealed":
        assert paired[BINDING] == rig.row.binding
    else:
        assert BINDING not in paired


def _unsent(rig, sibling, job, path, *, marked=False, parity=True):
    _priced(rig, path, parity=parity)
    assert len(rig.samples) == 1 and rig.samples[0][0][_ID] == _SIBLING
    assert rig.cancels == [(_SIBLING, 0), (rig.rid, 0)]
    assert job.lease.future is None and not job.lease._registered
    assert job.lease._enqueue_started is marked
    # No sample call was entered. Even a marked lease with abandoned debt
    # can release these exact original receipts while the budget is live.
    _released(rig, [0, 1] if path == "sealed" else [1])
    _survived(rig, sibling, debt=marked)


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("invalid", ["retired", "wrong_id", "prior_generation"])
def test_prepared_stamp_is_checked_before_prequote(rig, path, invalid):
    sibling = _sibling(rig)
    job = rig.prepare(path)
    if invalid == "retired":
        job.stamp.retired = True
    elif invalid == "wrong_id":
        job.stamp.render_id = _OTHER
    else:
        job.stamp.generation = rig.token.generation
    with pytest.raises(ArtifactBindingError):
        rig.submit(job)
    assert job.lease._cancel_request is job.stamp
    assert not job.lease._registered and not job.lease._enqueue_started
    assert job.lease.future is None and job.stamp.attempt is None
    assert len(rig.samples) == len(rig.prices) == 1
    assert not rig.sends and not rig.releases and not rig.targets
    assert rig.cancels == [(_SIBLING, 0)]
    _survived(rig, sibling)


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("change", ["outgoing_id", "monitor_id", "replacement", "retired", "generation"])
def test_quote_cannot_change_the_outgoing_or_prepared_authority(rig, path, change):
    sibling = _sibling(rig)
    job = rig.prepare(path, early=True)
    original = job.stamp.attempt
    replacement = cancel_landing.Monitor(rig.handle, rig.rid)
    observed = []

    def change_during_price():
        guard = dual_bake_wait._ACTIVE.get()
        assert guard.owner.render_id == guard.request[_ID] == rig.rid
        assert guard.request is not job.request and guard.monitor is job.stamp
        assert not job.lease._registered and guard.lease is None
        observed.append(guard)
        if change == "outgoing_id":
            guard.request[_ID] = _OTHER
        elif change == "monitor_id":
            job.stamp.render_id = _OTHER
        elif change == "replacement":
            replacement.bind(job.lease)
        elif change == "retired":
            job.stamp.retired = True
        else:
            job.stamp.generation = rig.token.generation
        # The release decision owns its validated copies, even on this refusal.
        rig.receipts[1]["nonce"] = "f" * 32

    rig.hooks["price"] = change_during_price
    with pytest.raises(ArtifactBindingError):
        rig.submit(job)
    (guard,) = observed
    assert not guard.issued and not guard.owner.transferred
    assert guard.lease is None and guard.owner.departed and not guard.owner.live()
    assert job.request[_ID] == rig.rid and job.stamp.attempt is original and original.sent
    assert replacement._cancel_request.attempt is None
    if change == "replacement":
        assert replacement._cancel_request is not job.stamp
        assert replacement._cancel_request.retired
    _unsent(rig, sibling, job, path, parity=change != "outgoing_id")


def _after_mark(monkeypatch, rig, job, action):
    """Interrupt between the real lease mark and the paired send closure."""
    lease = job.lease
    mark = lease._mark_enqueue_started_locked
    calls = []
    finalized = []
    lease.add_finalizer(lambda: finalized.append((lease.state, rig.handle.lock.depth)))
    job.finalized = finalized

    def marked():
        assert not calls and rig.handle.lock.depth
        guard = dual_bake_wait._ACTIVE.get()
        assert guard.lease is lease and guard.monitor is job.stamp
        assert guard.owner.transferred and not guard.issued
        assert not lease._enqueue_started and lease._registered
        mark()
        assert lease._enqueue_started and lease._terminal_state() is None
        assert job.stamp in rig.handle._cancel_admissions and job.stamp.generation == 3
        assert cancel_landing.landing(rig.handle)
        calls.append(guard)
        action(guard)

    monkeypatch.setattr(lease, "_mark_enqueue_started_locked", marked)
    return calls


def _retired(calls, job, *, issued=False):
    (guard,) = calls
    assert guard.issued is issued and guard.lease is None
    assert guard.owner.departed and guard.owner.transferred and guard.owner.retired
    assert not guard.owner.live() and dual_bake_wait._ACTIVE.get() is None
    assert job.lease.state == "abandoned" and job.lease._retirement_plan is None
    assert not job.lease.finalizers and job.lease._pending_completion is None
    assert job.finalized == [("abandoned", 0)]


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("change", ["removed", "retired", "generation", "monitor_id", "outgoing_id", "rebound"])
def test_mark_does_not_grant_a_send_after_admission_drift(monkeypatch, rig, path, change):
    sibling = _sibling(rig)
    job = rig.prepare(path, early=True)
    original = job.stamp.attempt
    replacement = cancel_landing.Monitor(rig.handle, rig.rid)

    def drift(guard):
        if change == "removed":
            rig.handle._cancel_admissions.remove(job.stamp)
        elif change == "retired":
            job.stamp.retired = True
        elif change == "generation":
            job.stamp.generation += 1
        elif change == "monitor_id":
            job.stamp.render_id = _OTHER
        elif change == "outgoing_id":
            guard.request[_ID] = _OTHER
        else:
            # Rebinding the same wire ID cannot transfer the table entry.
            replacement.bind(job.lease)
            assert job.lease._cancel_request is replacement._cancel_request
            assert job.stamp in rig.handle._cancel_admissions

    calls = _after_mark(monkeypatch, rig, job, drift)
    with pytest.raises(ArtifactBindingError):
        rig.submit(job)
    _retired(calls, job)
    assert job.stamp.attempt is original and original.sent
    assert replacement._cancel_request.attempt is None
    _unsent(rig, sibling, job, path, marked=True)
    assert job.stamp.retired


@pytest.mark.parametrize("path", _PATHS)
def test_uncommitted_retirement_plan_between_mark_and_send(monkeypatch, rig, path):
    sibling = _sibling(rig)
    job = rig.prepare(path, early=True)
    plans = []

    def stage(guard):
        # Pause a reentrant retirement immediately after the real plan is
        # built. The production cleanup must consume that same plan once.
        lease = job.lease
        with monkeypatch.context() as pending:
            pending.setattr(lease, "_apply_retirement_plan_locked",
                            lambda: plans.append(lease._retirement_plan))
            lease._retire_once("abandoned")
        assert lease._terminal_state() == "abandoned" and lease.state == "active"
        assert lease.retire_to is None and not plans[0].retired
        assert job.stamp in rig.handle._cancel_admissions
        assert guard.owner.live() and not guard.issued

    calls = _after_mark(monkeypatch, rig, job, stage)
    with pytest.raises(ArtifactBindingError):
        rig.submit(job)
    (plan,) = plans
    assert plan.retired and plan.abandoned and job.stamp.retired
    _retired(calls, job)
    _unsent(rig, sibling, job, path, marked=True)


@pytest.mark.parametrize("path", _PATHS)
def test_once_inside_the_call_the_same_debt_no_longer_allows_release(monkeypatch, rig, path):
    sibling = _sibling(rig)
    job = rig.prepare(path, early=True)
    primary = CancelledError("lost sample return")
    calls = _after_mark(monkeypatch, rig, job, lambda guard: None)

    def interrupt():
        assert calls[0].issued and job.lease._enqueue_started
        raise primary

    rig.hooks["sample"] = interrupt
    with pytest.raises(CancelledError) as caught:
        rig.submit(job)
    assert caught.value is primary
    _retired(calls, job, issued=True)
    _priced(rig, path)
    assert len(rig.samples) == 2 and not rig.releases
    payload, _, admissions, counts = rig.samples[1]
    assert payload[_ID] == rig.rid and counts == {3: 2}
    assert admissions == {job.stamp, sibling.stamp}
    assert job.stamp.retired and job.lease.future is None
    assert not job.lease._registered and job.lease._enqueue_started
    assert rig.cancels == [(_SIBLING, 0), (rig.rid, 0)]
    _survived(rig, sibling, debt=True)


@pytest.mark.parametrize("path", _PATHS)
def test_late_reply_for_same_id_cannot_annotate_a_new_paired_admission(rig, path):
    first = rig.prepare("ordinary")
    rig.submit(first)
    _admitted(rig, first)
    successor = rig.prepare(path)
    observed = []

    def replace_while_broadcast_is_in_flight():
        observed.append(first.stamp.attempt)
        first.lease.release()
        rig.submit(successor)

    rig.hooks["broadcast"] = replace_while_broadcast_is_in_flight
    first.monitor()
    (old,) = observed
    assert old.sent and first.stamp.retired and first.stamp.attempt is old
    assert successor.stamp is not first.stamp and successor.stamp.render_id == first.stamp.render_id
    _admitted(rig, successor)
    assert successor.stamp.attempt is None and not cancel_landing.landing(rig.handle)
    successor.monitor()
    current = successor.stamp.attempt
    assert current.sent and current is not old and cancel_landing.landing(rig.handle)
    # A stale cleanup still broadcasts by ID. It cannot renew the new attempt.
    rig.now += cancel_landing.LANDING_S + 1
    cancel_landing.cancel(rig.handle, rig.rid, first.lease)
    assert successor.stamp.attempt is current and not cancel_landing.landing(rig.handle)
    assert rig.cancels == [(rig.rid, 0)] * 3 and not rig.warnings
    assert len(rig.samples) == 2 and not rig.releases
    _priced(rig, path)
    successor.lease.release()
    rig.clean()


@pytest.mark.parametrize("path", _PATHS)
def test_rebound_live_same_id_sibling_keeps_its_own_admission(monkeypatch, rig, path):
    h = rig.handle
    # Bind both progress callbacks before either lease is live. Each early
    # send has its own local attempt, even though the wire addresses one ID.
    sibling = rig.prepare("ordinary", early=True)
    survivor = sibling.lease
    held = set(rig.session._holds)
    assert len(held) == 1
    rig.now += 1
    job = rig.prepare(path, early=True)
    lease = job.lease
    assert len(rig.session._holds) == 2
    rig.submit(sibling)
    _admitted(rig, sibling)
    assert cancel_landing.landing(h)
    first, second = sibling.stamp.attempt, job.stamp.attempt
    assert first is not second and first.sent and second.sent
    assert first.started + 1 == second.started == rig.now
    assert sibling.stamp is not job.stamp
    assert sibling.stamp.render_id == job.stamp.render_id == rig.rid
    assert job.stamp.generation is None
    future = survivor.future
    finished = []
    survivor.add_finalizer(lambda: finished.append((survivor.state, h.lock.depth)))
    callbacks = tuple(survivor.finalizers)
    job.finalized = []
    lease.add_finalizer(lambda: job.finalized.append((lease.state, h.lock.depth)))
    calls = []
    mark = lease._mark_enqueue_started_locked

    def rebind_after_mark():
        assert h.lock.depth and not calls
        guard = dual_bake_wait._ACTIVE.get()
        assert guard.lease is lease and guard.monitor is job.stamp
        assert guard.owner.transferred and not guard.issued
        assert lease._registered and not lease._enqueue_started
        mark()
        assert lease._enqueue_started and lease._terminal_state() is None
        assert lease._cancel_request is job.stamp and job.stamp.generation == 3
        assert h._dual_render_owners == {guard.owner} and guard.owner.live()
        assert survivor._cancel_request is sibling.stamp and sibling.stamp.generation == 3
        assert h.sample_leases == {3: 2} and not h.abandoned_sample_leases
        assert h._cancel_admissions == {job.stamp, sibling.stamp}
        # Two live admissions sharing an ID make cancellation advice ambiguous.
        assert not cancel_landing.landing(h)
        calls.append(guard)
        sibling.monitor.bind(lease)
        assert lease._cancel_request is sibling.stamp and guard.monitor is job.stamp
        assert h._cancel_admissions == {job.stamp, sibling.stamp}

    monkeypatch.setattr(lease, "_mark_enqueue_started_locked", rebind_after_mark)
    with pytest.raises(ArtifactBindingError):
        rig.submit(job)

    _retired(calls, job)
    _priced(rig, path)
    _released(rig, [0, 1] if path == "sealed" else [1])
    assert len(rig.samples) == 1 and rig.samples[0][1] is future
    assert lease.future is None and lease._enqueue_started and not lease._registered
    assert not lease.readers and not lease._delivery_claim
    assert h.abandoned_sample_leases == {3: 1} and h.sample_leases == {3: 1}
    assert h._dual_render_owners == {calls[0].owner}
    assert not h.lock.depth and not any(owner.live() for owner in h._dual_render_owners)
    assert rig.session._holds == held and not finished
    assert h._dgxm_render_session_state.owner is rig.session._owner
    assert survivor.future is future and survivor._registered and survivor._enqueue_started
    assert survivor._terminal_state() is None and not survivor.readers
    assert tuple(survivor.finalizers) == callbacks and survivor._pending_completion is None
    assert survivor._cancel_request is sibling.stamp and sibling.stamp.generation == 3
    assert job.stamp.attempt is second and sibling.stamp.attempt is first
    assert rig.cancels == [(rig.rid, 0)] * 2
    assert h._cancel_admissions == {sibling.stamp}
    assert job.stamp.retired and not sibling.stamp.retired and cancel_landing.landing(h)

    # Stale cleanup can broadcast by ID but cannot refresh the survivor's proof.
    rig.now += cancel_landing.LANDING_S + 1
    cancel_landing.cancel(h, rig.rid, lease)
    job.monitor()
    assert sibling.stamp.attempt is first and job.stamp.attempt is second
    assert not cancel_landing.landing(h)
    sibling.monitor()
    renewed = sibling.stamp.attempt
    assert renewed is not first and renewed.sent and renewed.started == rig.now
    assert cancel_landing.landing(h) and rig.cancels == [(rig.rid, 0)] * 5
    assert h._cancel_admissions == {sibling.stamp} and not rig.warnings
    survivor.release()
    assert finished == [("consumed", 0)] and job.finalized == [("abandoned", 0)]
    assert sibling.stamp.retired and not h._cancel_admissions and not h.sample_leases
    assert not rig.session._holds and not survivor.finalizers and not survivor._delivery_claim
    assert survivor.state == "consumed" and survivor._pending_completion is None
    assert h.abandoned_sample_leases == {3: 1} and not cancel_landing.landing(h)
    _released(rig, [0, 1] if path == "sealed" else [1])


@pytest.mark.parametrize("owner", ["lease", "monitor"])
@pytest.mark.parametrize("peer_id", ["distinct", "same"])
def test_foreign_broadcast_cannot_refresh_either_mesh(rig, monkeypatch, peer_id, owner):
    job = rig.prepare("sealed", early=True)
    rig.submit(job)
    _admitted(rig, job)
    first = job.stamp.attempt
    assert first.sent and cancel_landing.landing(rig.handle)
    rig.now += cancel_landing.LANDING_S + 1
    assert not cancel_landing.landing(rig.handle)

    # Scope the second rig's providers to its own submission and broadcast.
    with monkeypatch.context() as patch:
        peer = type(rig)(patch)
        peer.now = rig.now
        try:
            rid = rig.rid if peer_id == "same" else _SIBLING
            sibling = peer.prepare("ordinary", rid=rid)
            peer.submit(sibling)
            _admitted(peer, sibling)
            assert sibling.stamp is not job.stamp and sibling.stamp.attempt is None
            cancel_landing.cancel(peer.handle, rig.rid, getattr(job, owner))
            assert peer.cancels == [(rig.rid, 0)] and not peer.warnings
            assert sibling.stamp.attempt is None and not cancel_landing.landing(peer.handle)
            _admitted(peer, sibling)
        finally:
            for lease in peer.leases:
                if lease.state == "active":
                    lease.release()
            peer.session.close()
        peer.clean()
    assert rig.cancels == [(rig.rid, 0)] and not rig.warnings
    assert job.stamp.attempt is first and not cancel_landing.landing(rig.handle)
    _admitted(rig, job)
    job.monitor()
    assert rig.cancels == [(rig.rid, 0)] * 2 and cancel_landing.landing(rig.handle)
    assert job.stamp.attempt is not first and job.stamp.attempt.started == rig.now


@pytest.mark.parametrize("owner", ["lease", "monitor"])
def test_missing_live_entry_is_not_an_early_monitor(rig, owner):
    h = rig.handle
    job = rig.prepare("sealed", early=True)
    rig.submit(job)
    _admitted(rig, job)
    first = job.stamp.attempt
    assert first.sent and cancel_landing.landing(h)
    rig.now += cancel_landing.LANDING_S + 1
    # Inject loss of the entry alone. Normal retirement also marks it retired.
    with h.lock:
        h._cancel_admissions.remove(job.stamp)
    try:
        cancel_landing.cancel(h, rig.rid, getattr(job, owner))
        assert rig.cancels == [(rig.rid, 0)] * 2 and not rig.warnings
        assert not h._cancel_admissions and not job.stamp.retired
        assert job.lease._cancel_admission is job.stamp and h.sample_leases == {3: 1}
    finally:
        with h.lock:
            h._cancel_admissions.add(job.stamp)
    assert job.stamp.attempt is first and not cancel_landing.landing(h)


@pytest.mark.parametrize("target", ["own", "foreign"])
def test_only_own_mesh_can_credit_a_monitor_before_admission(rig, monkeypatch, target):
    job = rig.prepare("sealed", early=target == "own")
    if target == "foreign":
        with monkeypatch.context() as patch:
            peer = type(rig)(patch)
            try:
                cancel_landing.cancel(peer.handle, rig.rid, job.monitor)
                assert peer.cancels == [(rig.rid, 0)] and not peer.warnings
            finally:
                peer.session.close()
            peer.clean()
    early = job.stamp.attempt
    assert job.stamp.generation is None and not cancel_landing.landing(rig.handle)
    assert rig.cancels == ([(rig.rid, 0)] if target == "own" else [])
    rig.submit(job)
    _admitted(rig, job)
    assert job.stamp.attempt is early
    assert cancel_landing.landing(rig.handle) is (target == "own")
    if target == "own":
        assert early.sent and early.started == rig.now
    else:
        assert early is None
