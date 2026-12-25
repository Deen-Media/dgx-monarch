"""Virtual session claims and finalizer handoffs at public method boundaries."""

import pytest

import test_dual_session_ownership as ownership
from dgx_monarch import mesh_session, mesh_setup

rig = ownership.rig
Conflict = mesh_session.ConcurrentRenderSessionError
Session = mesh_session.RenderSession
Interrupted = ownership.terminal._Interrupted


class _WaitingCondition(ownership._Condition):
    """One immediate predicate and at most one virtual timeout and reacquisition."""

    def __init__(self, lock):
        super().__init__(lock)
        self.waits = []
        self.on_wake = None

    def wait_for(self, predicate, timeout):
        assert self._is_owned() and timeout >= 0
        available = predicate()
        if available or not timeout:
            return available
        lock = self._lock
        self.waits.append((lock.clock.monotonic(), timeout, lock.depth))
        depth, lock.depth = lock.depth, 0
        try:
            lock.clock.now += timeout
            if self.on_wake:
                self.on_wake()
        finally:
            assert lock.depth == 0
            lock.depth = depth
        return predicate()


@pytest.fixture(params=[0, 2], ids=["unlocked", "recursive"])
def ordinary(rig, request, monkeypatch):
    # rig replaces the module-local threading reference with its own namespace.
    monkeypatch.setattr(mesh_session.threading, "Condition", _WaitingCondition)
    rig.lock.outer = rig.lock.depth = request.param
    return rig


@pytest.mark.parametrize("point", ownership.POINTS)
@pytest.mark.parametrize("timeout", [0, 0.25])
def test_ordinary_bind_interrupt_releases_only_its_increment(ordinary, timeout, point):
    lock = ordinary.lock
    session = Session(timeout_s=timeout)
    lock.point = point
    with pytest.raises(Interrupted) as caught:
        session.bind(ordinary.handle)
    assert caught.value is lock.failure and lock.point is None
    assert lock.bounds == [timeout]
    assert lock.depth == lock.outer
    assert ownership._state(ordinary).condition.notifications == int("release" in point)
    ownership._empty(ordinary, session)
    session.bind(ordinary.handle)
    session.close()
    ownership._empty(ordinary, session)


@pytest.mark.parametrize("point", ["before release", "after release"])
def test_ordinary_publish_interrupt_survives_release_error(ordinary, monkeypatch, point):
    original = mesh_session._publish_owner
    primary = Interrupted("owner published")
    cleanup = RuntimeError("condition release")
    session = Session(timeout_s=0.25)

    def publish(state, owner):
        original(state, owner)
        assert state.owner is session._owner
        ordinary.lock.point = point
        ordinary.lock.failure = cleanup
        raise primary

    monkeypatch.setattr(mesh_session, "_publish_owner", publish)
    with pytest.raises(Interrupted) as caught:
        session.bind(ordinary.handle)
    assert caught.value is primary and ordinary.lock.point is None
    assert any(repr(cleanup) in note for note in primary.__notes__)
    assert ownership._state(ordinary).condition.notifications == 1
    ownership._empty(ordinary, session)


@pytest.mark.parametrize("timeout,elapsed", [(0, 0), (0.25, 0.125), (0.25, 0.25)])
def test_ordinary_positive_cutoff_does_not_become_a_new_zero_try(ordinary, timeout, elapsed):
    session = Session(timeout_s=timeout)
    start = ordinary.clock.now
    ordinary.lock.on_acquire = lambda: setattr(ordinary.clock, "now", start + elapsed)
    if timeout and elapsed >= timeout:
        with pytest.raises(Conflict):
            session.bind(ordinary.handle)
        assert ownership._state(ordinary).condition.notifications == 0
    else:
        session.bind(ordinary.handle)
        assert ownership._state(ordinary).owner is session._owner
        session.close()
    assert ordinary.lock.attempts == [(start, timeout)]
    ownership._empty(ordinary, session)


def test_zero_try_never_waits_for_a_foreign_owner(ordinary):
    first, second = Session(timeout_s=0), Session(timeout_s=0)
    first.bind(ordinary.handle)
    state = ownership._state(ordinary)
    ordinary.lock.attempts.clear()
    start = ordinary.clock.now
    with pytest.raises(Conflict):
        second.bind(ordinary.handle)
    second.close()
    assert ordinary.lock.attempts == [(start, 0)]
    assert ordinary.clock.now == start and not state.condition.waits
    assert state.owner is first._owner and not state.condition.notifications
    assert ordinary.lock.depth == ordinary.lock.outer
    first.close()
    ownership._empty(ordinary, second)


@pytest.mark.parametrize("wake", ["still held", "released at cutoff"])
def test_ordinary_wait_uses_only_unspent_time(ordinary, wake):
    first, second = Session(timeout_s=0), Session(timeout_s=0.25)
    first.bind(ordinary.handle)
    state = ownership._state(ordinary)
    start = ordinary.clock.now
    ordinary.lock.on_acquire = lambda: setattr(ordinary.clock, "now", start + 0.125)
    if wake == "released at cutoff":
        state.condition.on_wake = first.close
    with pytest.raises(Conflict):
        second.bind(ordinary.handle)
    assert ordinary.clock.now == start + 0.25
    assert state.condition.waits == [(start + 0.125, 0.125, ordinary.lock.outer + 1)]
    assert state.owner is (first._owner if wake == "still held" else None)
    assert second._handle_state is None and second._handle_id is None
    first.close()
    assert state.condition.notifications == 1
    ownership._empty(ordinary, first)
    ownership._empty(ordinary, second)


def _prepared(rig):
    return mesh_setup.SetupBoundFuture.prepared(rig.handle, ownership.terminal.GEN)


@pytest.mark.parametrize("same_session", [False, True])
def test_recursive_startup_keeps_first_published_state(rig, monkeypatch, same_session):
    first = Session(timeout_s=0)
    outer = first if same_session else Session(timeout_s=0)
    published = []

    def construct(lock):
        monkeypatch.setattr(mesh_session.threading, "Condition", ownership._Condition)
        first.bind(rig.handle, guard=rig.guard)
        published.append(ownership._state(rig))
        return ownership._Condition(lock)

    monkeypatch.setattr(mesh_session.threading, "Condition", construct)
    if same_session:
        outer.bind(rig.handle, guard=rig.guard)
    else:
        with pytest.raises(Conflict):
            outer.bind(rig.handle, guard=rig.guard)
        outer.close()
    assert published == [ownership._state(rig)]
    assert published[0] is first._handle_state and published[0].owner is first._owner
    assert rig.init.depth == 0
    first.close()
    assert published[0].condition.notifications == 1
    ownership._empty(rig, outer)


@pytest.mark.parametrize("operation", ["bind", "track", "close"])
def test_unpublished_binding_cannot_be_reused_or_cleared(rig, operation):
    session = Session(timeout_s=0)
    future = _prepared(rig)
    visited = []

    def during_claim():
        rig.lock.on_acquire = None
        visited.append(ownership._state(rig).owner)
        with pytest.raises(Conflict):
            if operation == "bind":
                session.bind(rig.handle, guard=rig.guard)
            elif operation == "track":
                session.track(future, guard=rig.guard)
            else:
                session.close()

    rig.lock.on_acquire = during_claim
    session.bind(rig.handle, guard=rig.guard)
    assert visited == [None] and not session._holds and not future.finalizers
    assert ownership._state(rig).owner is session._owner
    session.bind(rig.handle, guard=rig.guard)
    session.track(future, guard=rig.guard)
    session.close()
    assert session._closing and len(session._holds) == len(future.finalizers) == 1
    future.abandon()
    ownership._empty(rig, session)


class _Access(ownership._Depth):
    """Record whether the caller already holds a lock at each access."""

    def __init__(self, clock):
        super().__init__(clock)
        self.events = []
        self.delay = 0

    def _access(self, timeout):
        self.events.append((self.depth, self.clock.monotonic(), timeout))
        self.clock.now += self.delay
        self.delay = 0

    def acquire(self, *, timeout):
        self._access(timeout)
        return super().acquire(timeout=timeout)

    def __enter__(self):
        self._access(None)
        return super().__enter__()


@pytest.fixture
def tracking(rig, monkeypatch):
    monkeypatch.setattr(mesh_session.threading, "RLock", lambda: _Access(rig.clock))
    rig.handle.lock = rig.lock = _Access(rig.clock)
    rig.session = Session(timeout_s=0)
    rig.session.bind(rig.handle, guard=rig.guard)
    rig.private = rig.session._state_lock
    rig.private.events.clear()
    rig.lock.events.clear()
    rig.future = _prepared(rig)
    return rig


@pytest.mark.parametrize("elapsed", [0.125, 0.25])
def test_guarded_track_budgets_private_admission_before_adding_hold(tracking, elapsed):
    r = tracking
    r.clock.now = r.guard.deadline - 0.25
    start = r.clock.now
    r.private.delay = elapsed
    if elapsed == 0.25:
        with pytest.raises(TimeoutError):
            r.session.track(r.future, guard=r.guard)
        assert not r.session._holds and not r.future.finalizers
    else:
        r.session.track(r.future, guard=r.guard)
        assert len(r.session._holds) == len(r.future.finalizers) == 1
        assert r.lock.events[:2] == [(0, start + elapsed, 0.125), (1, start + elapsed, None)]
    assert r.private.events[0] == (0, start, 0.25)
    r.session.close()
    r.future.abandon()
    ownership._empty(r, r.session)


@pytest.mark.parametrize("expire", [False, True])
def test_handle_access_distinguishes_registration_from_cleanup(tracking, expire):
    r = tracking
    state = ownership._state(r)
    r.clock.now = r.guard.deadline - 0.25
    start = r.clock.now
    r.lock.delay = 0.25 if expire else 0.125
    if expire:
        with pytest.raises(TimeoutError):
            r.session.track(r.future, guard=r.guard)
        # After a private hold was installed, retry and proof are cleanup.
        # They can access the handle without an outer lock past the cutoff.
        assert r.lock.events[1:3] == [(0, r.guard.deadline, None)] * 2
    else:
        r.session.track(r.future, guard=r.guard)
        assert r.lock.events[1:] == [(1, start + 0.125, None)]
    assert r.lock.events[0] == (0, start, 0.25)
    assert len(r.session._holds) == len(r.future.finalizers) == 1
    assert not r.future._enqueue_started and not r.future._registered
    r.session.close()
    assert state.owner is r.session._owner and r.session._closing
    r.future.abandon()
    r.future.abandon()
    assert state.condition.notifications == 1
    ownership._empty(r, r.session)


@pytest.mark.parametrize("terminal_first", [False, True])
def test_close_during_registration_preserves_finalizer_ownership(tracking, monkeypatch, terminal_first):
    r = tracking
    state = ownership._state(r)
    register = r.future.add_finalizer
    seen = []

    def close_then_register(callback):
        seen.append((r.private.depth, r.lock.depth))
        r.session.close()
        assert r.session._closing and len(r.session._holds) == 1
        if terminal_first:
            r.future.abandon()
        assert state.owner is r.session._owner
        register(callback)

    monkeypatch.setattr(r.future, "add_finalizer", close_then_register)
    r.session.track(r.future, guard=r.guard)
    assert seen == [(0, 1)]
    if not terminal_first:
        assert state.owner is r.session._owner and len(r.future.finalizers) == 1
        r.future.abandon()
    assert state.condition.notifications == 1
    assert not r.future.finalizers
    ownership._empty(r, r.session)


class _ZeroWaitCondition(_WaitingCondition):
    """Model Condition.wait_for's first false predicate, even at timeout zero."""

    def wait_for(self, predicate, timeout):
        if timeout != 0:
            return super().wait_for(predicate, timeout)
        assert self._is_owned()
        if predicate():
            return True
        # wait(0) drops all recursion levels before its nonblocking waiter
        # attempt. Reacquiring the underlying lock has no timeout.
        lock = self._lock
        self.waits.append((lock.clock.monotonic(), timeout, lock.depth))
        depth, lock.depth = lock.depth, 0
        try:
            if self.on_wake:
                self.on_wake()
        finally:
            assert lock.depth == 0
            lock.depth = depth
        return predicate()


@pytest.mark.parametrize("release_during_wait", [False, True], ids=["retained", "cleared"])
def test_zero_bind_rejects_initial_owner_without_dropping_lock(ordinary, monkeypatch, release_during_wait):
    monkeypatch.setattr(mesh_session.threading, "Condition", _ZeroWaitCondition)
    owner, contender = Session(timeout_s=0), Session(timeout_s=0)
    start = ordinary.clock.now
    owner.bind(ordinary.handle)
    state = ownership._state(ordinary)
    assert state.owner is owner._owner and not state.condition.waits
    assert ordinary.lock.attempts == [(start, 0)]
    assert ordinary.lock.depth == ordinary.lock.outer
    if release_during_wait:
        state.condition.on_wake = owner.close

    with pytest.raises(Conflict):
        contender.bind(ordinary.handle)
    assert ordinary.lock.attempts == [(start, 0), (start, 0)]
    assert ordinary.lock.depth == ordinary.lock.outer
    assert ordinary.clock.now == start and not ordinary.clock.pauses
    assert state.condition.waits == []
    assert state.owner is owner._owner and state.condition.notifications == 0
    assert contender._handle_state is None and contender._handle_id is None
    contender.close()
    assert state.owner is owner._owner
    owner.close()
    assert state.condition.notifications == 1
    ownership._empty(ordinary, contender)
    ownership._empty(ordinary, owner)
