"""Drive guarded session ownership with virtual locks and a finite call budget."""

from types import SimpleNamespace as NS

import pytest

import test_dual_cancel_terminal as terminal
from dgx_monarch import dual_bake_wait, mesh_session, mesh_setup
from dgx_monarch.mesh import MeshHandle

POINTS = ("before acquire", "after acquire", "before release", "after release")


class _Clock:
    def __init__(self):
        self.now = 10.0
        self.calls = 0
        self.pauses = []

    def monotonic(self):
        self.calls += 1
        if self.calls > 256:
            pytest.fail("session exceeded the virtual call budget")
        return self.now

    def sleep(self, delay):
        assert 0 < delay <= 0.01
        self.pauses.append((self.monotonic(), delay))
        self.now += delay


class _Depth(terminal._Lock):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.attempts = []
        self.releases = 0
        self.outer = 0
        self.on_fault = None

    def _visit(self, point):
        if point == "before release" and self.depth != self.outer + 1:
            return
        if point == "after release" and self.depth != self.outer:
            return
        if self.point == point and self.on_fault:
            self.on_fault()
        super()._visit(point)

    def acquire(self, *, timeout):
        self.attempts.append((self.clock.monotonic(), timeout))
        return super().acquire(timeout=timeout)

    def release(self):
        self.clock.monotonic()
        self.releases += 1
        super().release()

    def __enter__(self):
        self.clock.monotonic()
        return super().__enter__()


class _Primitive:
    """No owner query or recursive depth is available to the guard."""

    def __init__(self, clock):
        self.record = _Depth(clock)

    def locked(self):
        return self.record.depth != 0

    def acquire(self, *, timeout):
        if self.locked():
            self.record.clock.monotonic()
            return False
        return self.record.acquire(timeout=timeout)

    def release(self):
        self.record.release()

    def __enter__(self):
        assert not self.locked(), "would block on the primitive lock"
        self.record.__enter__()
        return self

    def __exit__(self, *_):
        self.release()


class _Condition:
    def __init__(self, lock):
        self._lock = lock
        self.acquire = lock.acquire
        self.release = lock.release
        self._is_owned = lock._is_owned
        self.notifications = 0

    def __enter__(self):
        return self._lock.__enter__()

    def __exit__(self, *args):
        self._lock.__exit__(*args)

    def notify_all(self):
        assert self._is_owned()
        self.notifications += 1


def _record(lock):
    return lock.record if isinstance(lock, _Primitive) else lock


@pytest.fixture
def rig(monkeypatch):
    clock = _Clock()
    factories = NS(Lock=lambda: _Primitive(clock), RLock=lambda: _Depth(clock),
                   Condition=_Condition, TIMEOUT_MAX=1000.0)
    # The initializer was built at import. Mirror its lock kind without
    # calling any method on it. New session locks use the actual factory choice.
    recipe = factories.RLock if hasattr(type(mesh_session._HANDLE_STATE_INIT), "_recursion_count") else factories.Lock
    initial = recipe()
    monkeypatch.setattr(mesh_session, "_HANDLE_STATE_INIT", initial)
    monkeypatch.setattr(mesh_session, "threading", factories)
    for module in (mesh_session, mesh_setup, dual_bake_wait):
        monkeypatch.setattr(module, "time", clock)
    lock = factories.RLock()
    handle = MeshHandle(config=None, hosts=None, procs=None, workers=None, world=2,
                        gpus_per_host=2, n_hosts=1, comfy_dir="", owns_hosts=False, lock=lock)
    guard = dual_bake_wait._Guard(handle, None, terminal.END, dual_bake_wait._Reservation(terminal.RENDER, True))
    return NS(clock=clock, init=_record(initial), lock=lock, handle=handle, guard=guard)


def _state(rig):
    return getattr(rig.handle, mesh_session._HANDLE_STATE_ATTRIBUTE, None)


def _empty(rig, session):
    state = _state(rig)
    assert state is None or state.owner is None
    assert session._handle_id is None and session._handle_state is None
    assert not session._closing and not session._holds
    assert rig.init.depth == _record(session._state_lock).depth == 0
    assert rig.lock.depth == rig.lock.outer


@pytest.mark.parametrize("target", ["initializer", "session", "condition"])
@pytest.mark.parametrize("point", POINTS)
def test_interrupted_guarded_bind_leaves_a_closable_owner_and_reusable_locks(rig, target, point):
    session = mesh_session.RenderSession(timeout_s=0.25)
    private = _record(session._state_lock)
    record = {"initializer": rig.init, "session": private, "condition": rig.lock}[target]
    rig.lock.outer = rig.lock.depth = 2
    record.point = point
    with pytest.raises(terminal._Interrupted) as caught:
        mesh_session.claim_render_session(rig.handle, session, guard=rig.guard)
    assert caught.value is record.failure and record.point is None
    assert record.depth == record.outer
    assert record.bounds == ([0.25] if target == "condition" else [2.0])
    # The private lock can fail on exit after publication. The caller still
    # holds the candidate and must be able to close exactly this owner.
    state = _state(rig)
    if state is not None and state.owner is not None:
        assert state.owner is session._owner and session._handle_state is state
    session.close()
    _empty(rig, session)
    replacement = mesh_session.RenderSession(timeout_s=0)
    replacement.bind(rig.handle, guard=rig.guard)
    assert _state(rig).owner is replacement._owner
    replacement.close()
    _empty(rig, replacement)


@pytest.mark.parametrize("point", POINTS)
def test_interrupted_track_keeps_exactly_one_hold_until_finalization(rig, point):
    session = mesh_session.RenderSession(timeout_s=0.25)
    session.bind(rig.handle, guard=rig.guard)
    state = _state(rig)
    assert state.condition._lock is rig.lock
    future = mesh_setup.SetupBoundFuture.prepared(rig.handle, terminal.GEN)
    rig.lock.depth = rig.lock.outer = 2
    rig.lock.point = point
    with pytest.raises(terminal._Interrupted) as caught:
        session.track(future, guard=rig.guard)
    assert caught.value is rig.lock.failure and rig.lock.depth == 2
    assert len(session._holds) == len(future.finalizers) == 1
    rig.lock.depth = rig.lock.outer = 0
    session.close()
    assert session._closing and state.owner is session._owner
    future.abandon()
    future.abandon()
    assert state.condition.notifications == 1
    _empty(rig, session)


def test_guarded_claim_reuses_active_session_through_deferred_close(rig):
    candidate = mesh_session.RenderSession(timeout_s=0)
    session, owned = mesh_session.claim_render_session(rig.handle, candidate, guard=rig.guard)
    assert owned and session is candidate
    state = _state(rig)
    assert state.condition._lock is rig.lock
    assert rig.lock.bounds == [0, 2.0]
    nested = mesh_session.RenderSession(timeout_s=0.25)
    lease = mesh_setup.SetupBoundFuture.prepared(rig.handle, terminal.GEN)
    with session.activate():
        assert mesh_session.claim_render_session(rig.handle, nested, guard=rig.guard) == (session, False)
        mesh_session.require_mutation_authority(rig.handle, "sample", require_owner=True)
        session.track(lease, guard=rig.guard)
    nested.close()
    session.close()
    assert state.owner is session._owner and session._closing
    assert len(session._holds) == 1
    lease.abandon()
    session.close()
    assert state.condition.notifications == 1
    _empty(rig, session)


@pytest.mark.parametrize("timeout,remaining", [(0, 1), (0.025, 1), (1, 0.025)])
def test_competing_claim_never_renews_either_deadline(rig, timeout, remaining):
    first = mesh_session.RenderSession(timeout_s=0)
    first.bind(rig.handle, guard=rig.guard)
    rig.clock.now = terminal.END - remaining
    stop = min(terminal.END, rig.clock.now + timeout)
    rig.lock.attempts.clear()
    second = mesh_session.RenderSession(timeout_s=timeout)
    error = TimeoutError if timeout > remaining else mesh_session.ConcurrentRenderSessionError
    with pytest.raises(error):
        second.bind(rig.handle, guard=rig.guard)
    assert rig.lock.attempts and rig.clock.now == stop
    assert all(0 <= wait <= stop - start for start, wait in rig.lock.attempts)
    assert all(start + delay <= stop for start, delay in rig.clock.pauses)
    if timeout == 0:
        assert rig.lock.attempts == [(stop, 0)] and not rig.clock.pauses
    else:
        assert len(rig.clock.pauses) == 3
    assert _state(rig).owner is first._owner and second._handle_state is None
    second.close()
    first.close()
    _empty(rig, first)
    _empty(rig, second)


@pytest.mark.parametrize("overall", [False, True])
def test_acquisition_at_positive_cutoff_cannot_publish_or_renew(rig, overall):
    rig.clock.now = terminal.END - (0.125 if overall else 1)
    start = rig.clock.now
    rig.lock.on_acquire = lambda: setattr(rig.clock, "now", start + 0.125)
    session = mesh_session.RenderSession(timeout_s=0.5 if overall else 0.125)
    error = TimeoutError if overall else mesh_session.ConcurrentRenderSessionError
    with pytest.raises(error):
        session.bind(rig.handle, guard=rig.guard)
    assert rig.lock.attempts == [(start, 0.125)] and not rig.clock.pauses
    assert not _state(rig).condition.notifications
    _empty(rig, session)


def test_each_bind_phase_spends_the_original_budget(rig):
    session = mesh_session.RenderSession(timeout_s=5)
    private = _record(session._state_lock)
    rig.init.on_acquire = lambda: setattr(rig.clock, "now", 10.25)
    private.on_acquire = lambda: setattr(rig.clock, "now", 11.0)
    rig.lock.on_acquire = lambda: setattr(rig.clock, "now", 11.75)
    session.bind(rig.handle, guard=rig.guard)
    assert rig.init.attempts == [(10, 2)]
    assert private.attempts == [(10.25, 1.75)]
    assert rig.lock.attempts == [(11, 1), (11.75, 0.25)]
    assert _state(rig).owner is session._owner
    session.close()
    _empty(rig, session)


def test_retired_handle_clears_only_the_newly_published_owner(rig):
    session = mesh_session.RenderSession(timeout_s=1)
    rig.lock.on_acquire = lambda: setattr(rig.handle, "teardown_complete", True)
    with pytest.raises(mesh_session.RetiredRenderHandleError):
        session.bind(rig.handle, guard=rig.guard)
    assert _state(rig).condition.notifications == 1
    _empty(rig, session)


@pytest.mark.parametrize("point", ["before acquire", "after release"])
def test_primitive_lock_held_by_another_caller_is_never_released(rig, point):
    lock = _Primitive(rig.clock)
    lock.record.point = point
    lock.record.on_fault = lambda: setattr(lock.record, "depth", 1)
    with pytest.raises(terminal._Interrupted) as caught:
        with rig.guard.hold(lock):
            assert point == "after release"
    assert caught.value is lock.record.failure
    assert lock.locked() and lock.record.releases == int(point == "after release")


@pytest.mark.parametrize("body_type,cleanup_type", [
    (RuntimeError, terminal._Interrupted), (terminal._Interrupted, RuntimeError),
    (terminal._Interrupted, terminal._Interrupted), (RuntimeError, RuntimeError),
])
@pytest.mark.parametrize("point", ["before release", "after release"])
def test_compound_failure_retains_exact_winner_and_outer_depth(rig, point, body_type, cleanup_type):
    body, cleanup = body_type("body"), cleanup_type("cleanup")
    rig.lock.outer = rig.lock.depth = 2
    rig.lock.point = point
    rig.lock.failure = cleanup
    stronger = isinstance(body, Exception) and not isinstance(cleanup, Exception)
    winner, other = (cleanup, body) if stronger else (body, cleanup)
    with pytest.raises(type(winner)) as caught:
        with rig.guard.hold(_Condition(rig.lock)):
            raise body
    assert caught.value is winner
    assert any(repr(other) in note for note in winner.__notes__)
    if stronger:
        assert winner.__cause__ is body
    assert rig.lock.depth == 2 and rig.lock.bounds == [2.0]
    assert rig.lock.releases == (2 if point == "before release" else 1)
