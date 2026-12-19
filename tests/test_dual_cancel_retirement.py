"""Retirement interleavings inside the sample lease's locked dispatch window."""
from asyncio import CancelledError
from types import SimpleNamespace as NS

import pytest

import test_dual_cancel_landing as landing
from dgx_monarch import cancel_landing, dual_bake_wait, mesh_session, mesh_setup
from dgx_monarch.dual_bake_binding import BINDING

_PATHS = ["sealed", "partial", "ordinary"]
_POINTS = ["registered", "adding", "inserted", "admitted", "binding"]


@pytest.fixture
def pair(monkeypatch):
    # _case replaces the reader pool, clock and both session lock factories
    # before building the rig. The direct sample path also creates a candidate.
    originals = [(module, name, getattr(module, name)) for module, name in (
        (landing.rig, "_virtual_readers"), (mesh_session, "threading"), (mesh_session, "env_seconds"),
        (mesh_session, "_handle_state"), (cancel_landing, "admit_locked"),
        (dual_bake_wait._Reservation, "retire"), (landing.quote_wait, "_READERS"),
        (landing.quote_wait, "threading"), (mesh_setup, "time"), (cancel_landing, "time"),
    )]
    with monkeypatch.context() as patch:
        patch.setattr(mesh_session, "env_seconds", NS(seconds=lambda key, default: default))
        state = landing._case(patch)
        with landing.order._pipeline(patch, state) as (session, shared):
            first = landing._sibling(state, session)
            key = object()
            first._begin_read_token(key)
            try:
                yield NS(state=state, patch=patch, session=session, shared=shared, first=first,
                         prior=first._cancel_request, attempt=first._cancel_request.attempt,
                         result=first.future, holds=session._holds.copy(), key=key)
            finally:
                first.release()
                first.end_read(key)
    for module, name, value in originals:
        assert getattr(module, name) is value


def _prepare(pair, path, monitored):
    s = pair.state
    if path == "partial":
        s.receipts[0] = None
    if monitored:
        lease, monitor = landing._prepare(s, pair.session, s.request[landing._ID])
    else:
        lease = mesh_setup.SetupBoundFuture.prepared(s.handle, s.token.generation)
        monitor = None
        pair.session.track(lease)
    assert pair.shared.owner is pair.session._owner
    assert len(pair.holds) == 1 and pair.holds < pair.session._holds and len(pair.session._holds) == 2
    history = NS(lease=lease, monitor=monitor, path=path, key=object(), entered=[], stores=[],
                 removals=[], callbacks=[], retired=[], binds=[], cleanup=[], plans=[])

    def finalized():
        history.callbacks.append((lease.state, lease.readers, s.lock.depth))

    lease.add_finalizer(finalized)
    retire = dual_bake_wait._Reservation.retire

    def retired(owner):
        history.retired.append((owner, s.lock.depth))
        retire(owner)

    pair.patch.setattr(dual_bake_wait._Reservation, "retire", retired)
    return history


def _retire(history, mode):
    lease = history.lease
    assert lease._registered and lease._terminal_state() is None
    assert lease.handle.lock.depth and not lease.readers
    if mode == "plan":
        lease._retirement_plan = lease._build_retirement_plan_locked("abandoned")
        history.plans.append(lease._retirement_plan)
        assert lease.state == "active" and lease.retire_to is None
    elif mode == "committed":
        # Commit under the dispatch lock. Only the outer unwinder drains
        # callbacks, so none can run inside an artificially nested drain.
        lease._finalize_locked("abandoned")
        assert lease.state == "abandoned" and lease._pending_completion is not None
    else:
        assert mode == "deferred"
        lease._begin_read_token(history.key)
        lease._retire_once("abandoned")
        assert lease.state == "active" and lease.retire_to == "abandoned"
    assert lease._terminal_state() == "abandoned" and not history.callbacks


def _inject(pair, history, point, mode, *, primary=None, cleanup=None):
    lease = history.lease
    register = lease._register_locked
    admit = cancel_landing.admit_locked
    bind = lease._bind_future_locked
    handle = lease.handle

    def visit(at):
        if at == point:
            assert not history.entered
            history.entered.append(at)
            _retire(history, mode)
            if primary is not None:
                raise primary

    def registered():
        register()
        assert handle.sample_leases == {3: 2}
        visit("registered")

    class Admissions(set):
        def add(self, stamp):
            assert stamp is lease._cancel_request and stamp is not pair.prior
            visit("adding")
            super().add(stamp)
            # Instrumented stores under the same lock do not establish
            # that a concurrent observer could have read this entry.
            history.stores.append((stamp, lease._terminal_state(), stamp.retired))
            visit("inserted")

        def discard(self, stamp):
            present = stamp in self
            super().discard(stamp)
            if present and stamp is lease._cancel_request:
                history.removals.append(stamp)
                if cleanup is not None and not history.cleanup:
                    history.cleanup.append(cleanup)
                    raise cleanup

    def admitted(current, render_id):
        assert current is lease
        admit(current, render_id)
        visit("admitted")

    def binding(future):
        assert future is pair.state.endpoint_result and len(pair.state.samples) == 1
        assert lease.future is None and lease._enqueue_started
        history.binds.append(future)
        visit("binding")
        bind(future)

    handle._cancel_admissions = Admissions(handle._cancel_admissions)
    pair.patch.setattr(lease, "_register_locked", registered)
    pair.patch.setattr(cancel_landing, "admit_locked", admitted)
    pair.patch.setattr(lease, "_bind_future_locked", binding)


def _dispatch(pair, history):
    s = pair.state
    lease, handle = history.lease, s.handle
    render_id = s.request[landing._ID]

    def endpoint(payload, *, progress_port):
        assert progress_port is None and s.lock.depth
        assert not history.entered and not s.samples and lease.future is None
        assert lease._registered and lease._enqueue_started and lease._terminal_state() is None
        stamp = lease._cancel_request
        assert stamp.generation == lease.generation == 3 and not stamp.retired
        assert stamp.render_id == payload[landing._ID] == render_id
        assert handle._cancel_admissions == {pair.prior, stamp}
        if history.monitor:
            assert stamp is history.monitor._cancel_request
        if history.path != "ordinary":
            owner, = handle._dual_render_owners
            assert owner.transferred and owner.live()
            assert payload.get(BINDING) == (s.row.binding if history.path == "sealed" else None)
        s.samples.append(render_id)
        return s.endpoint_result

    if history.path == "ordinary":
        return mesh_setup.dispatch_sample(
            handle, lambda: endpoint({landing._ID: render_id}, progress_port=None),
            setup_token=s.token, authority=lease, render_id=render_id)
    pair.patch.setattr(handle.workers.sample, "call", endpoint)
    return mesh_setup.dispatch_collective_sample(handle, s.request, None, s.token, lease)


def _ownership(pair, history, point, mode):
    s = pair.state
    handle, lease = s.handle, history.lease
    issued = point == "binding"
    assert history.entered == [point] and not s.lock.depth
    assert lease._enqueue_started is issued
    assert s.samples == ([s.request[landing._ID]] if issued else [])
    assert history.binds == ([s.endpoint_result] if issued else [])
    if history.path == "ordinary":
        assert not s.prices and not s.sent and not s.releases and not history.retired
        assert not getattr(handle, "_dual_render_owners", ())
    else:
        price, = s.prices
        assert price["in_place_bake_proven"] is (history.path == "sealed")
        assert price.get(BINDING) == (s.row.binding if history.path == "sealed" else None)
        ranks = (0, 1) if history.path == "sealed" else (1,)
        landing.order._released(s, *(() if issued else ranks))
        owner, = handle._dual_render_owners
        assert owner.departed and owner.transferred is issued
    if mode == "deferred":
        assert lease._reader_tokens == {history.key} and lease.retire_to == "abandoned"
        assert handle.sample_leases == {3: 2} and not handle.abandoned_sample_leases
        assert pair.holds < pair.session._holds and len(pair.session._holds) == 2
        assert not history.callbacks and not history.retired
        if history.path != "ordinary":
            assert owner.live() is issued
        lease.end_read(history.key)
    assert lease.state == "abandoned" and not lease.readers and not lease._registered
    assert lease.retire_to is None and lease._retirement_plan is None
    assert lease._pending_completion is None and not lease._delivery_claim and not lease.finalizers
    assert history.callbacks == [("abandoned", 0, 0)]
    if mode == "plan":
        plan, = history.plans
        assert plan.retired and plan.abandoned is issued
    if history.path != "ordinary":
        assert not owner.live() and owner.retired is issued
        assert history.retired == ([(owner, 0)] if issued else [])
    assert handle.abandoned_sample_leases == ({3: 1} if issued else {})
    assert handle.sample_leases == {3: 1} and pair.session._holds == pair.holds
    assert pair.shared.owner is pair.session._owner
    assert pair.first._reader_tokens == {pair.key} and pair.first.future is pair.result
    assert pair.first._cancel_request is pair.prior and not pair.prior.retired
    assert pair.prior.attempt is pair.attempt and pair.attempt.sent
    assert s.cancelled == [landing._SIBLING]
    assert handle._cancel_admissions == {pair.prior}
    assert cancel_landing.landing(handle)
    if point == "registered":
        # Retirement was already visible before the admission call.
        assert not history.stores
    else:
        stamp, terminal, retired_at_store = history.stores[0]
        assert len(history.stores) == 1 and history.removals == [stamp]
        assert stamp.retired and terminal == ("abandoned" if point == "adding" else None)
        assert retired_at_store is (point == "adding" and mode == "committed")
        if history.monitor:
            assert history.monitor._cancel_request is stamp
    landing.rig._bounds(s)


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("monitored", [False, True])
@pytest.mark.parametrize("mode", ["plan", "committed", "deferred"])
@pytest.mark.parametrize("point", _POINTS)
def test_retirement_cannot_publish_or_revive_a_sample(pair, path, monitored, mode, point):
    history = _prepare(pair, path, monitored)
    lease = history.lease
    _inject(pair, history, point, mode)
    try:
        try:
            result = _dispatch(pair, history)
        except RuntimeError:
            assert history.entered == [point]
        else:
            pytest.fail(f"returned lease={result is lease}, rebound={lease.future is pair.state.endpoint_result}, "
                        f"terminal={lease._terminal_state()}, injections={history.entered}")
        assert lease.future is None
        _ownership(pair, history, point, mode)
        lease.abandon()
        assert history.callbacks == [("abandoned", 0, 0)]
        assert pair.state.handle.abandoned_sample_leases == ({3: 1} if point == "binding" else {})
    finally:
        if history.key in lease._reader_tokens:
            lease.end_read(history.key)
        lease.abandon()


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("point", ["admitted", "binding"])
@pytest.mark.parametrize("failure", [RuntimeError, CancelledError])
def test_recovery_preserves_dispatch_failure_across_interrupted_discard(pair, path, point, failure):
    history = _prepare(pair, path, True)
    primary = failure("sample interrupted")
    cleanup = CancelledError("discard interrupted")
    _inject(pair, history, point, "plan", primary=primary, cleanup=cleanup)
    try:
        with pytest.raises(failure) as caught:
            _dispatch(pair, history)
        assert caught.value is primary and history.cleanup == [cleanup]
        assert history.lease.future is None
        _ownership(pair, history, point, "plan")
    finally:
        history.lease.abandon()
