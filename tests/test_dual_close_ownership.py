"""Ownership when a public sample submission sends but cannot return its lease."""
from types import SimpleNamespace as NS

import pytest

import test_dual_cancel_landing as landing
from dgx_monarch import mesh_session, mesh_setup
from dgx_monarch.mesh import MeshHandle
from dgx_monarch.topology import Topology

_GEN = 3
_ID = "1" * 32
_SESSION = mesh_session.RenderSession


class CloseInterrupted(BaseException):
    """Interrupt the one-shot session after a successful endpoint call."""


def _condition(lock):
    def check(predicate, *, timeout):
        assert lock.depth and timeout >= 0
        ready = predicate()
        assert ready or timeout == 0
        return ready

    lock.wait_for = check
    lock.notify_all = lambda: None
    return lock


def _handle(fleet, workers, lock):
    topology = Topology()
    key = mesh_setup.nccl_setup_key(topology, "TORCH_FLASH", True)
    return MeshHandle(
        config=NS(worker_args={}), hosts=None, procs=None, workers=workers,
        world=1, gpus_per_host=1, n_hosts=1, comfy_dir="", owns_hosts=False,
        setup_key=key + (("fleet",) if fleet else ()), worker_args_key=(),
        topology=topology, setup_generation=_GEN, lock=lock,
    )


@pytest.fixture(params=["submit_sample", "submit_sample_to"])
def direct(monkeypatch, request):
    # No pipeline. Let the public method prepare its own authority unless
    # explicitly given one. The observer cannot give it back to the caller.
    fleet = request.param == "submit_sample_to"
    lock = landing._session_lock()
    s = NS(name=request.param, calls=[], boundaries=[], callbacks=[], returned=[],
           selected=[], tracked=[], result=object(), hook=None, key=object(), lock=lock,
           endpoint_returns=[])
    index = 0 if fleet else None
    s.request = {
        landing._ID: _ID, "model": {"unet_name": "synthetic"},
        "_dgxm_artifact_preflight": {"generation": _GEN, "worker_index": index},
    }

    def endpoint(payload, *, progress_port):
        assert progress_port is None and lock.depth and not s.calls
        assert payload[landing._ID] == _ID and payload["model"] == s.request["model"]
        assert payload.get("_dgxm_fleet_job", False) is fleet
        assert (payload is s.request) is (not fleet)
        lease, = s.tracked
        assert s.shared.owner is s.session._owner and len(s.session._holds) == 1
        assert lease.future is None and lease._registered and lease._enqueue_started
        assert lease._terminal_state() is None and s.handle.sample_leases == {_GEN: 1}
        s.stamp = lease._cancel_request
        assert s.handle._cancel_admissions == {s.stamp} and not s.stamp.retired
        assert s.stamp.generation == _GEN and s.stamp.render_id == _ID
        s.calls.append((payload[landing._ID], s.result))
        if s.hook:
            s.hook(lease)
        s.endpoint_returns.append(s.result)
        return s.result

    def select(*, gpus):
        assert fleet and not lock.depth and gpus == 0
        s.selected.append(gpus)
        return NS(sample=NS(call_one=endpoint))

    workers = NS(extent=NS(labels=["gpus"]), slice=select)
    if not fleet:
        workers.sample = NS(call=endpoint)
    s.handle = _handle(fleet, workers, lock)
    with lock:
        s.token = mesh_setup.current_setup_token(s.handle)
    original = _SESSION.track

    def track(session, lease, **kwargs):
        original(session, lease, **kwargs)
        assert lease.handle is s.handle and lease.generation == _GEN
        assert not lease._registered and not s.tracked and not lock.depth
        s.tracked.append(lease)
        s.session = session
        s.shared = session._handle_state
        lease.add_finalizer(lambda: s.callbacks.append((lease.state, lock.depth, lease.readers)))

    def submit(authority):
        args = (0, s.request) if fleet else (s.request,)
        kwargs = {} if authority is None else {"authority": authority}
        result = getattr(s.handle, s.name)(*args, setup_token=s.token, **kwargs)
        s.returned.append(result)
        return result

    s.submit = submit
    originals = [(module, name, getattr(module, name)) for module, name in (
        (mesh_session, "time"), (mesh_session, "threading"), (mesh_session, "env_seconds"),
        (mesh_session, "_HANDLE_STATE_INIT"), (mesh_setup, "_close_sample_candidate"),
        (_SESSION, "track"), (landing.rig.model_store, "request_artifact_identity"),
    )]
    with monkeypatch.context() as patch:
        s.patch = patch
        patch.setattr(mesh_session, "threading", NS(
            RLock=landing._session_lock, Condition=_condition, TIMEOUT_MAX=1000.0))
        patch.setattr(mesh_session, "time", NS(monotonic=lambda: landing.rig.START))
        patch.setattr(mesh_session, "env_seconds", NS(seconds=lambda key, default: default))
        patch.setattr(mesh_session, "_HANDLE_STATE_INIT", landing._session_lock())
        patch.setattr(_SESSION, "track", track)
        patch.setattr(landing.rig.model_store, "request_artifact_identity",
                      lambda *a, **kw: pytest.fail("unexpected artifact lookup"))
        assert mesh_session.active_render_session() is None
        try:
            yield s
        finally:
            # Only test teardown has this otherwise inaccessible reference.
            for lease in s.tracked:
                if s.key in lease._reader_tokens:
                    lease.end_read(s.key)
                lease.abandon()
        assert mesh_session.active_render_session() is None and not lock.depth
        assert not mesh_session._HANDLE_STATE_INIT.depth
    for module, name, value in originals:
        assert getattr(module, name) is value


def _sent(s):
    assert s.calls == [(_ID, s.result)] and not s.lock.depth
    assert s.endpoint_returns == [s.result]
    assert s.selected == ([0] if s.name == "submit_sample_to" else [])
    assert "_dgxm_fleet_job" not in s.request and not s.session._state_lock.depth
    lease, = s.tracked
    assert not lease._delivery_claim and mesh_session.active_render_session() is None
    return lease


def _blocked(s):
    contender = _SESSION(timeout_s=0)
    try:
        contender.bind(s.handle)
    except mesh_session.ConcurrentRenderSessionError:
        return True
    else:
        assert s.shared.owner is contender._owner
        contender.close()
        return False


def _pending(s):
    assert s.handle.sample_leases == {_GEN: 1} and not s.handle.abandoned_sample_leases
    assert s.handle._cancel_admissions == {s.stamp} and not s.stamp.retired
    assert s.session._closing and s.shared.owner is s.session._owner
    assert len(s.session._holds) == 1 and not s.callbacks and _blocked(s)


def _settled(s, lease, *, consumed=False):
    assert not _blocked(s) and s.shared.owner is None and not s.session._holds
    assert not s.handle.sample_leases and not s.handle._cancel_admissions and s.stamp.retired
    assert lease.state == ("consumed" if consumed else "abandoned")
    assert not lease._registered and not lease.readers and not lease._pending_completion
    assert not lease.finalizers and s.callbacks == [(lease.state, 0, 0)]
    assert s.handle.abandoned_sample_leases == ({} if consumed else {_GEN: 1})
    if consumed:
        mesh_setup.require_no_abandoned_samples(s.handle, "send")
    else:
        with pytest.raises(mesh_setup.LifecycleBusyError):
            mesh_setup.require_no_abandoned_samples(s.handle, "send")


@pytest.mark.parametrize("explicit", [False, True], ids=["implicit", "prepared"])
@pytest.mark.parametrize("point", ["healthy", "before", "after"])
def test_public_close_preserves_only_accessible_authority(direct, explicit, point):
    s = direct
    authority = mesh_setup.SetupBoundFuture.prepared(s.handle, _GEN) if explicit else None
    primary = CloseInterrupted("close interrupted")
    close = mesh_setup._close_sample_candidate

    def boundary(candidate, error):
        assert candidate is s.session and not s.lock.depth
        first = not s.boundaries
        s.boundaries.append(error)
        if first:
            lease, = s.tracked
            assert lease.future is s.result and candidate._holds and not candidate._closing
            if point == "before":
                raise primary
        close(candidate, error)
        if first and point == "after":
            assert candidate._closing and candidate._holds
            raise primary

    s.patch.setattr(mesh_setup, "_close_sample_candidate", boundary)
    if point == "healthy":
        accessible = s.submit(authority)
        assert s.returned == [accessible] and s.boundaries == [None, None]
    else:
        with pytest.raises(CloseInterrupted) as caught:
            s.submit(authority)
        assert caught.value is primary and s.boundaries == [None, primary]
        assert not s.returned
        accessible = authority

    lease = _sent(s)
    if explicit:
        assert authority is lease
    if accessible is None:
        # Snapshot the committed send before any observer-only cleanup. No
        # caller can release this lease. A blocked contender is a leaked hold.
        observed = (lease.state, dict(s.handle.sample_leases), dict(s.handle.abandoned_sample_leases),
                    len(s.session._holds), s.shared.owner is s.session._owner, _blocked(s))
        assert observed == ("abandoned", {}, {_GEN: 1}, 0, False, False)
    else:
        assert accessible is lease and lease.future is s.result and lease._terminal_state() is None
        _pending(s)
        if point == "healthy":
            accessible.release()
        else:
            accessible.abandon()
    _settled(s, lease, consumed=point == "healthy")


@pytest.mark.parametrize("change", ["consumed", "reader", "generation", "handle"])
def test_unpublished_result_cannot_settle_or_redirect_the_send(direct, change):
    s = direct
    authority = mesh_setup.SetupBoundFuture.prepared(s.handle, _GEN)
    foreign = _handle(False, NS(), landing._session_lock())
    foreign.sample_leases = {_GEN: 2}
    foreign.abandoned_sample_leases = {_GEN: 1}
    foreign._cancel_admissions = {object()}
    untouched = foreign._cancel_admissions.copy()

    def interrupt(lease):
        assert lease is authority
        if change == "generation":
            lease.generation += 1
        elif change == "handle":
            lease.handle = foreign
        else:
            if change == "reader":
                lease._begin_read_token(s.key)
            lease.release()
            assert lease._terminal_state() == "abandoned" and not s.callbacks

    s.hook = interrupt
    with pytest.raises(RuntimeError):
        s.submit(authority)
    lease = _sent(s)
    assert lease is authority and not s.returned and lease.future is None
    if change == "reader":
        _pending(s)
        assert lease._reader_tokens == {s.key} and lease.retire_to == "abandoned"
        lease.end_read(s.key)
    _settled(s, lease)
    assert foreign.sample_leases == {_GEN: 2} and foreign.abandoned_sample_leases == {_GEN: 1}
    assert foreign._cancel_admissions == untouched and not foreign.lock.depth
    lease.abandon()
    _settled(s, lease)


def _fail_close(s, primary, *, reader=False, after=False):
    close = mesh_setup._close_sample_candidate

    def interrupt(candidate, error):
        assert candidate is s.session and not s.lock.depth
        s.boundaries.append(error)
        if error is None:
            lease, = s.tracked
            assert lease.future is s.result and not lease._delivery_claim
            s.hold, = candidate._holds
            if reader:
                # Synthetic access through the observer, before the caller
                # could have acquired the result of this implicit submission.
                lease._begin_read_token(s.key)
            if after:
                close(candidate, error)
                assert candidate._closing
            raise primary
        close(candidate, error)

    s.patch.setattr(mesh_setup, "_close_sample_candidate", interrupt)


def _unreturned(s, primary):
    with pytest.raises(CloseInterrupted) as caught:
        s.submit(None)
    assert caught.value is primary and primary.__cause__ is None
    assert not s.returned and s.boundaries == [None, primary]
    lease = _sent(s)
    assert lease.future is s.result and lease._cancel_admission is s.stamp
    return lease


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
def test_implicit_close_defers_the_same_grant_until_last_reader(direct, after):
    s = direct
    primary = CloseInterrupted("candidate close")
    _fail_close(s, primary, reader=True, after=after)
    lease = _unreturned(s, primary)
    assert not getattr(primary, "__notes__", ())
    assert s.key in lease._reader_tokens and lease.readers == 1
    assert lease._registered and lease.state == "active" and lease.retire_to == "abandoned"
    assert lease._pending_completion is None and s.session._holds == {s.hold}
    _pending(s)
    lease.release()
    lease.end_read(object())
    assert lease._reader_tokens == {s.key} and lease.retire_to == "abandoned"
    assert s.session._holds == {s.hold} and lease._cancel_admission is s.stamp
    _pending(s)
    lease.end_read(s.key)
    _settled(s, lease)
    lease.end_read(s.key)
    _settled(s, lease)


@pytest.mark.parametrize("point", ["entry", "callbacks", "finished"])
def test_unreturned_cleanup_recovers_only_outstanding_work(direct, point):
    s = direct
    primary = CloseInterrupted("candidate close")
    cleanup = CloseInterrupted("lease cleanup")
    _fail_close(s, primary)
    attempts = []
    deliveries = []
    tickets = []

    def observe(lease):
        abandon = lease.abandon_after_dispatch
        deliver = lease._complete_finalization
        callbacks = tuple(lease.finalizers)

        def complete(deferred, batch):
            deliveries.append((s.lock.depth, lease._pending_completion, tuple(batch)))
            deliver(deferred, batch)

        def recover(error):
            assert error is primary and not s.lock.depth
            attempts.append((lease._registered, lease._pending_completion))
            if len(attempts) == 1:
                _pending(s)
                if point == "callbacks":
                    # Stop after the real debit and terminal store, before
                    # delivery. Only the callback ticket still needs recovery.
                    lease._retire_once("abandoned")
                    ticket = lease._pending_completion
                    assert ticket is not None and tuple(ticket[1]) == callbacks
                    assert not lease._registered and lease.state == "abandoned"
                    assert not s.handle.sample_leases and not s.handle._cancel_admissions
                    assert s.stamp.retired and s.handle.abandoned_sample_leases == {_GEN: 1}
                    assert not s.callbacks and not deliveries and s.session._holds == {s.hold}
                    assert s.shared.owner is s.session._owner and _blocked(s)
                    tickets.append(ticket)
                elif point == "finished":
                    abandon(error)
                    _settled(s, lease)
                raise cleanup
            abandon(error)

        s.patch.setattr(lease, "_complete_finalization", complete)
        s.patch.setattr(lease, "abandon_after_dispatch", recover)

    s.hook = observe
    lease = _unreturned(s, primary)
    assert primary.__notes__ == [f"unreturned sample lease cleanup failed: {cleanup!r}"]
    assert attempts[0] == (True, None)
    depth, delivered, batch = deliveries[0]
    assert len(deliveries) == 1 and depth == 0 and delivered is not None
    assert batch == tuple(delivered[1]) and len(batch) == 2
    if point == "callbacks":
        ticket, = tickets
        assert delivered is ticket and len(attempts) == 2
        assert attempts[1][0] is False and attempts[1][1] is ticket
    else:
        assert attempts == [(True, None)] * (2 if point == "entry" else 1)
    _settled(s, lease)
    lease.abandon()
    assert len(deliveries) == 1
    _settled(s, lease)


@pytest.mark.parametrize("point", ["unmarked", "lost_response", "empty_response"])
def test_implicit_dispatch_refusal_already_settled_at_close(direct, point):
    s = direct
    primary = CloseInterrupted("submission interrupted")
    close = mesh_setup._close_sample_candidate
    late = []

    def before_mark(lease):
        assert s.lock.depth and lease._registered and not lease._enqueue_started
        s.stamp = lease._cancel_admission
        assert s.handle.sample_leases == {_GEN: 1} and s.handle._cancel_admissions == {s.stamp}
        raise primary

    def lost_response(lease):
        assert lease._enqueue_started
        raise primary

    def boundary(candidate, error):
        lease, = s.tracked
        assert not s.lock.depth and candidate is s.session
        assert lease.state == "abandoned" and not lease._registered and not lease._pending_completion
        assert s.callbacks == [("abandoned", 0, 0)] and not candidate._holds
        assert not s.handle.sample_leases and not s.handle._cancel_admissions and s.stamp.retired
        assert s.handle.abandoned_sample_leases == ({} if point == "unmarked" else {_GEN: 1})
        s.boundaries.append(error)
        close(candidate, error)
        # Dispatch already drained the callbacks. The wrapper should skip it.
        if len(s.boundaries) == 1:
            abandon = lease.abandon_after_dispatch

            def observe(primary):
                late.append(primary)
                abandon(primary)

            s.patch.setattr(lease, "abandon_after_dispatch", observe)

    if point == "unmarked":
        s.patch.setattr(mesh_setup.SetupBoundFuture, "_mark_enqueue_started_locked", before_mark)
    elif point == "lost_response":
        s.hook = lost_response
    else:
        s.result = None
    s.patch.setattr(mesh_setup, "_close_sample_candidate", boundary)
    with pytest.raises(RuntimeError if point == "empty_response" else CloseInterrupted) as caught:
        s.submit(None)
    if point == "empty_response":
        assert str(caught.value) == "sample dispatch returned no future"
    else:
        assert caught.value is primary
    assert not getattr(caught.value, "__notes__", ()) and caught.value.__cause__ is None
    assert s.boundaries == [caught.value, caught.value] and not s.returned and not late
    assert s.selected == ([0] if s.name == "submit_sample_to" else [])
    assert s.endpoint_returns == ([None] if point == "empty_response" else [])
    lease, = s.tracked
    assert not s.lock.depth and not lease._delivery_claim and lease.future is None
    assert not _blocked(s) and s.shared.owner is None and mesh_session.active_render_session() is None
    if point == "unmarked":
        assert not s.calls and not lease._enqueue_started and not s.handle.abandoned_sample_leases
        mesh_setup.require_no_abandoned_samples(s.handle, "send")
    else:
        assert s.calls == [(_ID, s.result)] and lease._enqueue_started
        _settled(s, lease)


def test_implicit_preflight_refusal_never_registered(direct):
    s = direct
    primary = CloseInterrupted("preflight interrupted")
    checked = []
    cleanups = []
    abandon = mesh_setup.SetupBoundFuture.abandon_after_dispatch

    def refuse(payload, worker_index=None):
        checked.append((payload[landing._ID], worker_index))
        raise primary

    def observe(lease, error):
        cleanups.append(error)
        abandon(lease, error)

    s.patch.setattr(s.handle, "_verify_request_artifacts", refuse)
    s.patch.setattr(mesh_setup.SetupBoundFuture, "abandon_after_dispatch", observe)
    with pytest.raises(CloseInterrupted) as caught:
        s.submit(None)
    assert caught.value is primary and primary.__cause__ is None and not getattr(primary, "__notes__", ())
    assert checked == [(_ID, 0 if s.name == "submit_sample_to" else None)]
    assert not s.tracked and not cleanups and not s.callbacks and not s.selected
    assert not s.calls and not s.returned and not s.lock.depth
    assert not s.handle.sample_leases and not s.handle.abandoned_sample_leases
    assert not getattr(s.handle, "_cancel_admissions", None) and mesh_session.active_render_session() is None
