"""Cancellation, sample counts and receipt release must agree at the send boundary."""

from asyncio import CancelledError
from contextlib import nullcontext
from copy import deepcopy
from types import MethodType
from types import SimpleNamespace as NS

import pytest

import test_dual_bake_dispatch as rig
import test_dual_bake_dispatch_order as order
from dgx_monarch import (
    cancel_landing,
    capacity_agreement,
    dual_bake_prequote,
    dual_bake_wait,
    mesh_helpers,
    mesh_session,
    mesh_setup,
    quote_wait,
    runtime_diagnostics,
)
from dgx_monarch.dual_bake_binding import BINDING
from dgx_monarch.mesh import MeshHandle
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.nodes.fleet_cleanup import _cancel_fleet_pending, _FleetPending
from dgx_monarch.topology import Topology

_SIBLING = "b" * 32
_ID = "_dgxm_render_id"


def _inline(patch, clock, reverse):
    """Keep observe and its receipt snapshots. Substitute only synchronous transport."""
    assert reverse is False

    def submit(future, read, cutoff):
        assert callable(future.get) and clock.now < cutoff == rig.END
        read()
        return True

    def batch_lock():
        lock = rig._Lock(clock)
        lock.notify = lambda: None
        return lock  # no wait operation

    patch.setattr(quote_wait, "threading", NS(Condition=batch_lock))
    patch.setattr(quote_wait, "_READERS", NS(submit=submit))
    patch.setattr(mesh_helpers, "get_off_loop", lambda future, seconds: future.get(timeout=seconds))
    for module in (mesh_setup, dual_bake_wait, capacity_agreement, quote_wait, cancel_landing):
        patch.setattr(module, "time", clock)
    patch.setattr(dual_bake_prequote, "monotonic", clock.monotonic)


def _session_condition(lock):
    def available(predicate, *, timeout):
        assert timeout >= 0 and predicate()
        return True

    lock.wait_for = available
    lock.notify_all = lambda: None
    return lock


def _session_lock():
    lock = rig._Lock(NS(now=rig.START))
    lock._recursion_count = lambda: lock.depth
    lock._is_owned = lambda: lock.depth > 0
    return lock


def _case(patch):
    # Replace the helper before it constructs its reader pool. The synthetic
    # session can only acquire immediately. No real condition is constructed.
    patch.setattr(rig, "_virtual_readers", _inline)
    patch.setattr(mesh_session, "env_seconds", NS(seconds=lambda key, default: default))
    patch.setattr(mesh_session, "threading", NS(
        RLock=_session_lock, Condition=_session_condition, TIMEOUT_MAX=1000.0))
    state = rig._case(patch, cached=True, reverse=False)
    lock = state.lock
    bounded = lock.acquire

    def acquire(blocking=True, *, timeout=None):
        if blocking:
            return bounded(timeout=timeout)
        # cancel_landing.begin and _age only try a nonblocking acquisition.
        assert timeout is None
        lock.__enter__()
        return True

    lock.acquire = acquire
    lock._recursion_count = lambda: lock.depth
    state.cancelled = []
    state.handle.workers.cancel_sample = NS(broadcast=state.cancelled.append)
    state.handle.cancel_sample = MethodType(MeshHandle._cancel_by_id, state.handle)
    patch.setattr(runtime_diagnostics, "phase", lambda name: nullcontext())
    return state


@pytest.fixture
def landing(monkeypatch):
    watched = [
        (rig, "_virtual_readers"), (mesh_session, "threading"), (mesh_session, "_handle_state"),
        (mesh_session, "env_seconds"),
        (quote_wait, "threading"), (quote_wait, "_READERS"), (mesh_helpers, "get_off_loop"),
        (dual_bake_wait._Guard, "handoff_locked"), (cancel_landing, "admit_locked"),
        (dual_bake_prequote, "monotonic"), (runtime_diagnostics, "phase"),
        (rig.mesh_rpc, "verify_request_artifacts"), (rig.model_store, "request_artifact_identity"),
        (capacity_agreement, "agree_or_refuse"), (dual_bake_prequote, "require_evidence"),
        (dual_bake_prequote, "prepare"), (mesh_helpers, "mark_defunct_preserving_primary"),
    ]
    watched.extend((module, "time") for module in (
        mesh_session, mesh_setup, dual_bake_wait, capacity_agreement, quote_wait, cancel_landing))
    original = [(module, name, getattr(module, name)) for module, name in watched]
    with monkeypatch.context() as patch:
        state = _case(patch)
        with order._pipeline(patch, state) as (session, _):
            yield state, patch, session
    for module, name, value in original:
        assert getattr(module, name) is value


def _prepare(state, session, render_id):
    monitor = cancel_landing.Monitor(state.handle, render_id)
    lease = mesh_setup.SetupBoundFuture.prepared(state.handle, state.token.generation)
    monitor.bind(lease)
    session.track(lease)
    return lease, monitor


def _sibling(state, session):
    lease, monitor = _prepare(state, session, _SIBLING)
    result = object()
    assert mesh_setup.dispatch_sample(
        state.handle, lambda: result, setup_token=state.token, authority=lease, render_id=_SIBLING
    ) is lease
    monitor()
    assert lease.future is result and state.cancelled == [_SIBLING]
    assert cancel_landing.landing(state.handle)
    return lease


def _watch_stores(state, stage, error):
    """Interrupt the real count or admission store on either side of mutation."""
    handle = state.handle
    writes, added, removed = [], [], []
    fired = False

    def interrupt(at):
        nonlocal fired
        if at == stage and not fired:
            fired = True
            raise error

    class Counts(dict):
        def __setitem__(self, key, value):
            interrupt("register-before")
            old = self.get(key)
            super().__setitem__(key, value)
            if old != value:
                writes.append((key, old, value))
            interrupt("register-after")

    class Admissions(set):
        def add(self, request):
            interrupt("admit-before")
            super().add(request)
            added.append(request)
            interrupt("admit-after")

        def discard(self, request):
            if request in self:
                removed.append(request)
            super().discard(request)

    handle.sample_leases = Counts(handle.sample_leases)
    handle._cancel_admissions = Admissions(handle._cancel_admissions)
    return writes, added, removed


def _watch_send(patch, state, lease, stage, error):
    """Observe the real pre-send path. Only the final sample transport is synthetic."""
    events = []
    admit = cancel_landing.admit_locked
    handoff = dual_bake_wait._Guard.handoff_locked
    mark = lease._mark_enqueue_started_locked
    bind = lease._bind_future_locked

    def hit(at):
        assert state.lock.depth and state.handle.sample_leases == {3: 2}
        events.append(at)
        if stage == at:
            raise error

    def admission(current, render_id):
        assert current is lease and current._registered
        hit("admitting")
        admit(current, render_id)
        hit("admitted")
        if stage == "deadline":
            state.clock.now = rig.END
        elif stage == "drift":
            state.payload[_ID] = "c" * 32

    def transfer(guard, current):
        assert current is lease
        hit("handoff")
        handoff(guard, current)
        hit("transferred")

    def enqueue():
        hit("before-mark")
        mark()
        hit("marked")

    def send(payload, *, progress_port):
        state.samples.append(deepcopy(payload))
        assert payload is state.payload and progress_port is None
        assert lease._enqueue_started and state.clock.now < rig.END
        hit("lost-return")
        return state.endpoint_result

    def bound(future):
        assert future is state.endpoint_result
        hit("binding")
        bind(future)
        hit("bound")

    patch.setattr(cancel_landing, "admit_locked", admission)
    patch.setattr(dual_bake_wait._Guard, "handoff_locked", transfer)
    patch.setattr(lease, "_mark_enqueue_started_locked", enqueue)
    patch.setattr(lease, "_bind_future_locked", bound)
    state.handle.workers.sample.call = send
    return events


_STEPS = ["admitting", "admitted", "handoff", "transferred", "before-mark", "marked",
          "lost-return", "binding", "bound"]


def _steps(stage):
    if stage.startswith("register-"):
        return []
    if stage.startswith("admit-"):
        return ["admitting"]
    if stage in {"drift", "deadline"}:
        return _STEPS[:3]
    return _STEPS[:_STEPS.index(stage) + 1]


@pytest.mark.parametrize("discount", [True, False], ids=["sealed", "partial"])
@pytest.mark.parametrize("stage", [
    "register-before", "register-after", "admit-before", "admit-after",
    "admitted", "drift", "deadline", "handoff", "transferred",
    "before-mark", "marked", "lost-return", "binding", "bound",
])
def test_interrupted_second_sample_keeps_the_first_cancellation(landing, discount, stage):
    state, patch, session = landing
    if not discount:
        state.receipts[0] = None  # Only the second rank has a releasable receipt.
    handle = state.handle
    error = CancelledError(stage)
    expected = {"drift": ArtifactBindingError, "deadline": TimeoutError}.get(stage, CancelledError)
    first = _sibling(state, session)
    prior = first._cancel_request
    attempt = prior.attempt
    first_result = first.future
    lease, monitor = _prepare(state, session, state.request[_ID])
    completed = []
    lease.add_finalizer(lambda: completed.append(lease.state))
    writes, added, removed = _watch_stores(state, stage, error)
    events = _watch_send(patch, state, lease, stage, error)
    try:
        with pytest.raises(expected) as caught:
            mesh_setup.dispatch_collective_sample(handle, state.request, None, state.token, lease)
        if expected is CancelledError:
            assert caught.value is error
        assert events == _steps(stage)
        assert writes == [(3, 1, 2), (3, 2, 1)]
        assert completed == ["abandoned"] and lease.state == "abandoned"
        assert not lease._registered and lease._retirement_plan is None
        assert lease._pending_completion is None and len(session._holds) == 1
        assert handle.sample_leases == {3: 1} and handle._cancel_admissions == {prior}
        assert first._cancel_request is prior and not prior.retired
        assert prior.attempt is attempt and attempt.sent and attempt.started == rig.START
        assert first.future is first_result and first.state == "active"
        assert state.cancelled == [_SIBLING]
        assert cancel_landing.landing(handle) is (state.clock.now - rig.START <= cancel_landing.LANDING_S)
        assert cancel_landing.still_landing_text(handle) is not None

        # Marking creates debt even if interrupted before send(). Only entry
        # into send() makes delivery too uncertain to release receipts.
        marked = "marked" in events
        issued = "lost-return" in events
        assert lease._enqueue_started is marked
        assert handle.abandoned_sample_leases == ({3: 1} if marked else {})
        assert lease.future is (state.endpoint_result if stage == "bound" else None)
        assert len(state.samples) == int(issued)
        price, = state.prices
        assert price["in_place_bake_proven"] is discount
        assert price.get(BINDING) == (state.row.binding if discount else None)
        if issued:
            assert state.samples[0][_ID] == state.request[_ID]
            assert state.samples[0].get(BINDING) == price.get(BINDING)
        if marked:
            with pytest.raises(mesh_setup.LifecycleBusyError):
                mesh_setup.require_no_abandoned_samples(handle, "submit another render")
        else:
            mesh_setup.require_no_abandoned_samples(handle, "submit another render")

        owner, = handle._dual_render_owners
        assert not owner.live() and owner.departed
        assert owner.retired is ("transferred" in events or stage == "drift")
        lease.abandon()
        assert completed == ["abandoned"] and len(writes) == 2
        assert handle.abandoned_sample_leases == ({3: 1} if marked else {})
        releasable = (0, 1) if discount else (1,)
        order._released(state, *(() if issued or stage == "deadline" else releasable))
        rig._bounds(state)
        inserted = stage == "admit-after" or "admitted" in events
        assert added == removed == ([monitor._cancel_request] if inserted else [])
        assert lease._cancel_request is monitor._cancel_request and monitor._cancel_request.retired
    finally:
        lease.abandon()
        first.release()
    assert not handle.sample_leases and not handle._cancel_admissions and not session._holds
    assert not cancel_landing.landing(handle)


@pytest.mark.parametrize("discount", [True, False], ids=["sealed", "partial"])
def test_successful_second_sample_preserves_both_admissions(landing, discount):
    state, patch, session = landing
    if not discount:
        state.receipts[0] = None
    handle = state.handle
    first = _sibling(state, session)
    lease, monitor = _prepare(state, session, state.request[_ID])
    events = _watch_send(patch, state, lease, None, None)
    try:
        assert mesh_setup.dispatch_collective_sample(handle, state.request, None, state.token, lease) is lease
        assert events == _STEPS and lease.future is state.endpoint_result
        assert handle.sample_leases == {3: 2}
        assert handle._cancel_admissions == {first._cancel_request, monitor._cancel_request}
        assert not cancel_landing.landing(handle)
        assert state.prices[0]["in_place_bake_proven"] is discount
        owner, = handle._dual_render_owners
        assert owner.live() and owner.transferred
        lease.release()
        assert owner.retired and not owner.live()
        assert handle._cancel_admissions == {first._cancel_request}
        assert handle.sample_leases == {3: 1} and cancel_landing.landing(handle)
        order._released(state)
        rig._bounds(state)
    finally:
        lease.release()
        first.release()
    assert not handle.sample_leases and not handle.abandoned_sample_leases and not session._holds


@pytest.mark.parametrize("interrupted", ["none", "pending", "unpublished"])
def test_fleet_wave_cancel_targets_copied_pending_and_unpublished_jobs(landing, interrupted):
    state, _, session = landing
    handle = state.handle
    handle.topology = Topology(world=1)
    handle.setup_key = (*mesh_setup.nccl_setup_key(handle.topology, "TORCH_FLASH", True), "fleet")
    handle.worker_capabilities = [{"rank": 0, "world": 1, "host": "local"} for _ in range(2)]
    with state.lock:
        state.token = mesh_setup.current_setup_token(handle)
    ids = ("d" * 32, "e" * 32)
    requests = [{_ID: rid, "model": {"unet_name": "synthetic"}} for rid in ids]
    replies = [object(), object()]
    leases, verified, sent, cancellations = [], [], [], []
    fault = CancelledError(interrupted)

    def verify(payload, *, worker_index):
        assert payload is not requests[worker_index] and payload["_dgxm_fleet_job"] is True
        assert payload[_ID] == ids[worker_index]
        verified.append(payload)
        # A later read of the caller's dictionary would now name the wrong job.
        requests[worker_index][_ID] = "f" * 32

    def select(*, gpus):
        def sample(payload, *, progress_port):
            assert state.lock.depth and progress_port is None
            assert payload is verified[gpus] and payload[_ID] == ids[gpus]
            sent.append((gpus, payload[_ID]))
            return replies[gpus]

        return NS(sample=NS(call_one=sample))

    def cancel(render_id):
        assert not state.lock.depth
        cancellations.append(render_id)
        if (render_id == ids[0] and interrupted == "pending") or (
            render_id == ids[1] and interrupted == "unpublished"
        ):
            raise fault

    handle._verify_request_artifacts = verify
    handle.workers.slice = select
    handle.workers.cancel_sample.broadcast = cancel
    try:
        for index, payload in enumerate(requests):
            lease, _ = _prepare(state, session, ids[index])
            leases.append(lease)
            assert mesh_setup.dispatch_sample_to_actor(handle, index, payload, None, state.token, lease) is lease
            assert lease.future is replies[index] and lease._cancel_request.render_id == ids[index]
        assert sent == list(enumerate(ids)) and len(verified) == 2
        assert all("_dgxm_fleet_job" not in payload for payload in requests)
        pending = _FleetPending(0, leases[0], None, ids[0], rank=0)
        assert handle.sample_leases == {3: 2} and not cancel_landing.landing(handle)
        error = _cancel_fleet_pending(handle, [pending, pending], extra_render_id=ids[1], extra_future=leases[1])
        assert error is (None if interrupted == "none" else fault)
        assert pending.cancel_requested and cancellations == list(ids)
        assert _cancel_fleet_pending(handle, [pending]) is None and cancellations == list(ids)
        first, second = (lease._cancel_request for lease in leases)
        assert handle._cancel_admissions == {first, second} and first.attempt is not second.attempt
        assert first.attempt.sent is (interrupted != "pending")
        assert second.attempt.sent is (interrupted != "unpublished")
        assert cancel_landing.landing(handle) is (interrupted == "none")
        assert handle.sample_leases == {3: 2} and not handle.abandoned_sample_leases
        leases[1].release()
        assert second.retired and not first.retired and handle._cancel_admissions == {first}
        assert handle.sample_leases == {3: 1}
        assert cancel_landing.landing(handle) is (interrupted != "pending")
    finally:
        for lease in leases:
            lease.release()
    assert not handle.sample_leases and not handle.abandoned_sample_leases and not session._holds
    assert not handle._cancel_admissions and not state.releases and not state.lock.depth
