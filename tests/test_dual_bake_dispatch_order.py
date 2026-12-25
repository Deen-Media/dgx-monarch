"""Exercise overlapping dual submissions and the last boundary before enqueue."""
import json
from asyncio import CancelledError
from contextlib import contextmanager
from contextvars import Context
from copy import deepcopy

import pytest

import test_dual_bake_dispatch as rig
from dgx_monarch import capacity_agreement, mesh_session, mesh_setup, quote_wait
from dgx_monarch.capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from dgx_monarch.capacity_quote_errors import FleetQuoteUnavailableError
from dgx_monarch.delivery_faults import WorkerDeliveryError
from dgx_monarch.dual_bake_binding import BINDING
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.nodes.dual_bake_candidate import CANDIDATE
from dual_bake_examples import canonical


def _dispatch(state, request):
    return mesh_setup.dispatch_collective_sample(state.handle, request, None, state.token)


def _released(state, *ranks):
    assert not state.release_reads
    assert [call[0] for call in state.releases] == list(ranks)
    for rank, target, core, receipt, when, held in state.releases:
        assert target is state.targets[rank] and core == state.row.core
        assert canonical(receipt) == canonical(state.row.receipts[rank])
        assert rig.START <= when < rig.END and not held


def _next_budget(patch, state):
    # The recording endpoints independently check the cutoff of each submit.
    patch.setattr(rig, "END", state.clock.now + capacity_agreement.CAPACITY_QUOTE_DEADLINE_S)


@contextmanager
def _pipeline(patch, state):
    """Use the shared session implementation with a virtual uncontended owner."""
    state.lock._is_owned = lambda: state.lock.depth > 0
    shared = mesh_session._HandleSessionState(state.lock)

    def handle_state(handle, guard=None):
        assert handle is state.handle
        return shared

    patch.setattr(mesh_session, "_handle_state", handle_state)
    patch.setattr(mesh_session, "time", state.clock)
    session = mesh_session.RenderSession(timeout_s=1.0)
    session.bind(state.handle)
    try:
        with session.activate():
            yield session, shared
    finally:
        session.close()
    assert shared.owner is None


def _distinct_request(state):
    """Supply valid evidence for a second operation if it reaches a peer."""
    request = deepcopy(state.request)
    render_id = request["_dgxm_render_id"] = "b" * 32
    core = json.loads(state.row.core)
    core["render_id"] = render_id
    for rank, receipt in enumerate(state.receipts):
        receipt.update(render_id=render_id, nonce=f"{rank + 11:032x}")
    state.row.core = canonical(core)
    state.row.binding = canonical({**core, "rank_receipts": state.receipts})
    return request


@pytest.mark.parametrize("second", ["independent", "replay", "veto"])
def test_pipeline_never_replaces_a_receipt_still_needed_by_the_first_sample(monkeypatch, second):
    state = rig._case(monkeypatch, cached=True)
    original = deepcopy(state.request)
    with _pipeline(monkeypatch, state) as (session, shared):
        first = state.dispatch()
        try:
            session.track(first)
            first_sample, = state.samples
            assert first_sample[BINDING] == state.prices[0][BINDING] == state.row.binding
            assert state.request == original
            first_snapshot = deepcopy(first_sample)
            request = deepcopy(first_sample) if second == "replay" else _distinct_request(state)
            before = deepcopy(request)
            _next_budget(monkeypatch, state)

            def second_send(payload, *, progress_port):
                assert progress_port is None and state.lock.depth and state.clock.now < rig.END
                assert state.handle.sample_leases == {3: 2}
                state.samples.append(deepcopy(payload))
                return object()

            state.handle.workers.sample.call = second_send
            if second == "independent":
                other = _dispatch(state, request)
                try:
                    session.track(other)
                    price = state.prices[1]
                    assert price["in_place_bake_proven"] is False and BINDING not in price
                    assert price["specs"] == [
                        {**request["model"], "slot": "cond"},
                        {**request["uncond_model"], "slot": "uncond"},
                    ]
                    sample = state.samples[1]
                    assert sample["_dgxm_render_id"] == request["_dgxm_render_id"]
                    assert not {BINDING, CANDIDATE, IN_PLACE_BAKE_PROVEN}.intersection(sample)
                    assert state.io == [0, 1, 0, 1]
                finally:
                    other.release()
            else:
                if second == "veto":
                    state.veto = ArtifactBindingError("second operation lost its Gate permission")
                with pytest.raises(ArtifactBindingError) as caught:
                    _dispatch(state, request)
                if second == "veto":
                    assert caught.value is state.veto
                assert len(state.prices) == len(state.samples) == 1
            assert [rank for phase, rank in state.sent if phase == "receipt"] == [0, 1]
            assert shared.owner is session._owner and first.future is state.endpoint_result
            assert state.handle.sample_leases == {3: 1}
            _released(state)
            assert first_sample == first_snapshot and request == before and state.request == original
        finally:
            first.release()
    assert not state.handle.sample_leases and not state.handle.abandoned_sample_leases


def test_reused_session_lock_cannot_renew_the_budget_after_parity(monkeypatch):
    state = rig._case(monkeypatch, cached=True)
    with _pipeline(monkeypatch, state) as (session, shared):
        lock = rig._Lock(state.clock)
        session._state_lock = lock
        lock.before = lambda: setattr(state.clock, "now", rig.END)
        with pytest.raises(TimeoutError):
            state.dispatch()
        assert "verified" in state.events and len(state.prices) == 1
        assert shared.owner is session._owner and not lock.depth
        assert lock.bounds and all(0 < seconds <= rig.END - start for start, seconds in lock.bounds)
        rig._unsent(state)


def _reentry(monkeypatch, state, *, contended):
    attempted, bounds, registrations = [], [], []
    register = mesh_setup.SetupBoundFuture._register_locked

    def record(lease):
        registrations.append(lease)
        register(lease)

    def unavailable(*, timeout):
        # Charge the entire requested wait, even if it overruns the outer call.
        bounds.append((state.clock.now, timeout))
        state.clock.now += timeout
        return False

    def reenter():
        state.mutation = None
        retry = deepcopy(state.payload)
        assert retry.pop(BINDING) == state.prices[0][BINDING]
        assert retry.pop(IN_PLACE_BAKE_PROVEN) is True
        attempted.append(retry["_dgxm_render_id"])
        events = list(state.events)
        with monkeypatch.context() as patch:
            # Separate the recordings, never the clock, lock or cutoff.
            patch.setattr(state.lock, "bounds", bounds)
            patch.setattr(mesh_setup.SetupBoundFuture, "_register_locked", record)
            if contended:
                patch.setattr(state.lock, "acquire", unavailable)
            try:
                nested = _dispatch(state, retry)
            except (ArtifactBindingError, mesh_setup.LifecycleBusyError):
                pass
            except TimeoutError:
                if not contended or not bounds:
                    raise
            else:
                nested.release()
                pytest.fail("a stripped reentrant render reached sample enqueue")
        assert state.events == events and not registrations
        assert not state.handle.sample_leases and not state.handle.abandoned_sample_leases
        assert not state.lock.depth

    state.mutation = ("verified", reenter)
    return attempted, bounds


def test_reentry_cannot_start_a_classic_attempt_for_the_same_priced_render(monkeypatch):
    state = rig._case(monkeypatch, cached=True)
    attempted, bounds = _reentry(monkeypatch, state, contended=False)
    outer = state.dispatch()
    try:
        assert attempted == [state.request["_dgxm_render_id"]]
        assert len(state.prices) == len(state.samples) == 1
        assert state.samples[0][BINDING] == state.row.binding
        rig._bounds(state)
        # A duplicate may also be refused without taking the lock.
        for start, timeout in bounds:
            assert 0 < timeout <= rig.END - start
    finally:
        outer.release()
    assert not state.handle.sample_leases and not state.handle.abandoned_sample_leases


def test_contended_reentry_cannot_spend_a_new_wait_allowance(monkeypatch):
    state = rig._case(monkeypatch, cached=True)
    attempted, bounds = _reentry(monkeypatch, state, contended=True)
    try:
        outer = state.dispatch()
    except TimeoutError:
        assert bounds and state.clock.now == rig.END
        rig._unsent(state)
    else:
        try:
            # A direct refusal or a shorter bounded wait can leave enough time.
            sample, = state.samples
            assert sample[BINDING] == state.row.binding
            rig._bounds(state)
        finally:
            outer.release()
    assert attempted == [state.request["_dgxm_render_id"]]
    assert len(state.prices) == 1 and state.events.count("prepare") == 1
    for start, timeout in bounds:
        assert 0 < timeout <= rig.END - start
    assert not state.handle.sample_leases and not state.handle.abandoned_sample_leases


@pytest.mark.parametrize("fault", ["cancel", "expire"])
def test_closed_parity_callback_cannot_enter_the_next_round(monkeypatch, fault):
    state = rig._case(monkeypatch, cached=True)
    if fault == "cancel":
        state.error = CancelledError()
        state.fail_at = "parity-read-1"
    else:
        state.expire_at = "parity-read-1"
    # The spent deadline leaves rank 0 unheard, and the refusal names it.
    with pytest.raises(CancelledError if fault == "cancel" else FleetQuoteUnavailableError) as caught:
        state.dispatch()
    if fault == "cancel":
        assert caught.value is state.error
        _released(state, 0, 1)
    else:
        _released(state)
    rig._unsent(state)
    pool = quote_wait._READERS
    slot, = [slot for slot, job in pool.jobs.items() if job is not None]
    state.fail_at = state.expire_at = None
    state.clock.now = rig.END + 1
    _next_budget(monkeypatch, state)
    request = _distinct_request(state)
    del request[CANDIDATE]

    def release_old_callback():
        before = list(state.reads)
        pool._run(slot)
        assert state.reads == before and pool.jobs[slot] is None

    state.mutation = ("parity-send-0", release_old_callback)
    lease = _dispatch(state, request)
    try:
        assert [rank for phase, rank, *_ in state.reads if phase == "parity"] == [1, 1, 0]
        assert [price["in_place_bake_proven"] for price in state.prices] == [True, False]
        sample, = state.samples
        assert sample["_dgxm_render_id"] == request["_dgxm_render_id"] and BINDING not in sample
        assert all(job is None for job in pool.jobs.values())
    finally:
        lease.release()


@pytest.mark.parametrize("change", ["strip", "peer", "clock", "cancel"])
def test_registration_is_still_before_possible_enqueue(monkeypatch, change):
    state = rig._case(monkeypatch, cached=True)
    register = mesh_setup.SetupBoundFuture._register_locked
    interrupted = CancelledError()
    registered = []

    def change_after_registration(lease):
        register(lease)
        assert state.lock.depth and state.handle.sample_leases == {3: 1}
        registered.append(lease)
        if change == "strip":
            assert state.payload.pop(BINDING) == state.prices[0][BINDING]
            assert state.payload.pop(IN_PLACE_BAKE_PROVEN) is True
        elif change == "peer":
            state.handle.worker_capabilities[1]["host"] = "192.0.2.2"
        elif change == "clock":
            state.clock.now = rig.END
        else:
            raise interrupted

    monkeypatch.setattr(mesh_setup.SetupBoundFuture, "_register_locked", change_after_registration)
    expected = {"clock": TimeoutError, "cancel": CancelledError}.get(change, rig.STALE)
    with pytest.raises(expected) as caught:
        unexpected = state.dispatch()
        unexpected.release()
    if change == "cancel":
        assert caught.value is interrupted
    assert len(registered) == len(state.prices) == 1
    rig._unsent(state)
    if change == "clock":
        _released(state)
    else:
        _released(state, 0, 1)


@pytest.mark.parametrize("error", [RuntimeError, WorkerDeliveryError, CancelledError])
def test_first_receipt_survives_a_peer_failure_inside_observation(monkeypatch, error):
    state = rig._case(monkeypatch, reverse=False)
    state.error = error("peer lost after rank zero answered")
    state.fail_at = "receipt-read-1"
    with pytest.raises(error) as caught:
        state.dispatch()
    assert caught.value is state.error and state.clock.now < rig.END
    assert [(phase, rank) for phase, rank, *_ in state.reads] == [("receipt", 0), ("receipt", 1)]
    assert not state.prices
    rig._unsent(state)
    _released(state, 0)


def test_first_receipt_survives_actor_replacement_during_peer_observation(monkeypatch):
    state = rig._case(monkeypatch, reverse=False)
    state.receipts[1] = None
    replacements = []

    def replace():
        state.handle.workers = type(state.handle.workers)(
            slice=lambda **coords: replacements.append(coords))

    state.mutation = ("receipt-read-1", replace)
    with pytest.raises(rig.STALE):
        state.dispatch()
    assert [(phase, rank) for phase, rank, *_ in state.reads] == [("receipt", 0), ("receipt", 1)]
    assert state.clock.now < rig.END and not state.prices and not replacements
    rig._unsent(state)
    _released(state, 0)


@pytest.mark.parametrize("peer", ["unobserved", "malformed", "unsupported"])
def test_only_valid_observed_ranks_receive_partial_cleanup(monkeypatch, peer):
    state = rig._case(monkeypatch)
    if peer == "unobserved":
        # Both sends complete, but the reader pool cannot take the second.
        quote_wait._READERS.limit = 1
    elif peer == "malformed":
        state.receipts[1]["rank"] = True
    else:
        state.receipts[1] = None
        state.error = ArtifactBindingError("later parity refusal")
        state.fail_at = "parity"
    with pytest.raises(ArtifactBindingError) as caught:
        state.dispatch()
    assert state.sent == [("receipt", 0), ("receipt", 1)]
    if peer == "unsupported":
        assert caught.value is state.error and state.prices[0]["in_place_bake_proven"] is False
    else:
        assert not state.prices
    rig._unsent(state)
    _released(state, 0)


def test_replacement_after_pricing_retires_only_the_original_actors(monkeypatch):
    state = rig._case(monkeypatch)
    replacements = []

    def replace():
        state.handle.workers = type(state.handle.workers)(
            slice=lambda **coords: replacements.append(coords))
        # A stale release must not derive its nonce from current peer data.
        for receipt in state.receipts:
            receipt["nonce"] = "f" * 32

    state.mutation = ("price", replace)
    with pytest.raises(rig.STALE):
        state.dispatch()
    assert state.prices[0][BINDING] == state.row.binding and not replacements
    rig._unsent(state)
    _released(state, 0, 1)


@pytest.mark.parametrize("fault", ["lookup", "spent", "interrupted", "lost"])
def test_best_effort_release_cannot_replace_the_failure_or_restart_a_send(monkeypatch, fault):
    state = rig._case(monkeypatch, cached=True)
    state.error = RuntimeError("caller failure")
    state.fail_at = "verified"
    visits = []

    def stop(rank):
        visits.append(rank)
        if rank == 0:
            if fault == "interrupted":
                raise CancelledError()
            if fault == "lost":
                raise WorkerDeliveryError("release return lost")
            state.clock.now = rig.END

    if fault == "lookup":
        state.on_lookup = stop
    else:
        state.on_release = stop
    with pytest.raises(RuntimeError) as caught:
        state.dispatch()
    assert caught.value is state.error
    rig._unsent(state)
    if fault in ("interrupted", "lost"):
        assert visits == [0, 1]
        _released(state, 0, 1)
    elif fault == "lookup":
        assert visits == [0]
        _released(state)
    else:
        assert visits == [0]
        _released(state, 0)


@pytest.mark.parametrize("separate_context", [False, True])
def test_reentrant_prequote_cannot_open_a_second_budget(monkeypatch, separate_context):
    state = rig._case(monkeypatch)
    attempts = []
    allocate = mesh_setup.deadline_after

    def deadline(seconds):
        attempts.append(seconds)
        return allocate(seconds)

    def reenter():
        state.mutation = None
        retry = deepcopy(state.request)
        del retry[CANDIDATE], retry[IN_PLACE_BAKE_PROVEN]
        before = list(state.lock.bounds)
        with pytest.raises((ArtifactBindingError, mesh_setup.LifecycleBusyError)):
            if separate_context:
                Context().run(_dispatch, state, retry)
            else:
                _dispatch(state, retry)
        assert state.lock.bounds == before and not state.handle.sample_leases

    monkeypatch.setattr(mesh_setup, "deadline_after", deadline)
    state.mutation = ("receipt-send-0", reenter)
    outer = state.dispatch()
    try:
        assert state.mutation is None and attempts == [capacity_agreement.CAPACITY_QUOTE_DEADLINE_S]
        assert len(state.samples) == len(state.prices) == 1
        assert state.samples[0][BINDING] == state.row.binding
        rig._bounds(state)
        _released(state)
    finally:
        outer.release()


def test_distinct_context_can_price_classic_during_another_prequote(monkeypatch):
    state = rig._case(monkeypatch)

    def overlap():
        state.mutation = None
        original = state.row.core, state.row.binding, deepcopy(state.receipts)
        request = _distinct_request(state)
        before = deepcopy(request)
        try:
            with monkeypatch.context() as patch:
                _next_budget(patch, state)
                lease = Context().run(_dispatch, state, request)
                try:
                    assert state.handle.sample_leases == {3: 1}
                    assert state.samples[0]["_dgxm_render_id"] == request["_dgxm_render_id"]
                    assert not {CANDIDATE, IN_PLACE_BAKE_PROVEN, BINDING}.intersection(state.samples[0])
                    assert request == before
                finally:
                    lease.release()
        finally:
            state.row.core, state.row.binding, state.receipts = original

    state.mutation = ("receipt-send-0", overlap)
    first = state.dispatch()
    try:
        assert [price["in_place_bake_proven"] for price in state.prices] == [False, True]
        assert [rank for phase, rank in state.sent if phase == "receipt"] == [0, 1]
        assert len(state.samples) == 2 and state.samples[1][BINDING] == state.row.binding
        assert state.handle.sample_leases == {3: 1}
        _released(state)
    finally:
        first.release()
    assert not state.handle.sample_leases and not state.handle.abandoned_sample_leases
