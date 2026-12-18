"""Interleave dual handoff, sample retirement and bounded lock ownership."""

from types import SimpleNamespace as NS

import pytest

from dgx_monarch import cancel_landing, dual_bake_wait, mesh_lease_retirement, mesh_setup
from dgx_monarch.mesh_safety import ArtifactBindingError

END = 12.0
GEN = 3
RENDER = "a" * 32


class _Interrupted(BaseException):
    pass


class _Lock:
    """Inject a single interruption on either side of a depth change."""

    def __init__(self):
        self.depth = 0
        self.failure = _Interrupted()
        self.point = None
        self.bounds = []
        self.available = True
        self.on_acquire = None

    def _is_owned(self):
        return self.depth > 0

    def _recursion_count(self):
        return self.depth

    def _visit(self, point):
        if self.point == point:
            self.point = None
            raise self.failure

    def acquire(self, *, timeout):
        self.bounds.append(timeout)
        self._visit("before acquire")
        if not self.available:
            return False
        self.depth += 1
        self._visit("after acquire")
        if self.on_acquire:
            self.on_acquire()
        return True

    def release(self):
        self._visit("before release")
        assert self.depth > 0
        self.depth -= 1
        self._visit("after release")

    def __enter__(self):
        self.depth += 1
        return self

    def __exit__(self, *_):
        self.release()


def _condition(lock):
    # A condition forwards ownership but leaves the depth on the inner lock.
    return NS(_lock=lock, _is_owned=lock._is_owned, acquire=lock.acquire, release=lock.release)


@pytest.fixture
def case(monkeypatch):
    clock = NS(now=10.0)
    clock.monotonic = lambda: clock.now
    for module in (dual_bake_wait, mesh_setup, cancel_landing):
        monkeypatch.setattr(module, "time", clock)
    lock = _Lock()
    topology = NS(ulysses=2, ring=1, cfg=1, dp=1, fsdp=False, world=2)
    handle = NS(lock=lock, workers=object(), setup_generation=GEN, topology=topology,
                setup_key=mesh_setup.nccl_setup_key(topology, "TORCH_FLASH", True),
                active_worker_args={}, worker_args_key=(), world=2, gpus_per_host=2, n_hosts=1,
                owns_hosts=False, defunct=False, setup_cleanup_state=None,
                sample_leases={}, abandoned_sample_leases={},
                worker_capabilities=[{"host": "local", "rank": rank, "world": 2} for rank in range(2)])
    sibling = mesh_setup.SetupBoundFuture.prepared(handle, GEN)
    with lock:
        token = mesh_setup.current_setup_token(handle)
        sibling._register_locked()
        cancel_landing.admit_locked(sibling, "b" * 32)
        sibling._mark_enqueue_started_locked()
        sibling._bind_future_locked(object())
    lease = mesh_setup.SetupBoundFuture.prepared(handle, GEN)
    monitor = cancel_landing.Monitor(handle, RENDER)
    monitor.bind(lease)
    owner = dual_bake_wait._Reservation(RENDER, True)
    guard = dual_bake_wait._Guard(handle, token, END, owner)
    retired = []
    retire = owner.retire

    def record():
        retired.append((lock.depth, lease.state, lease.readers, lease._cancel_request.retired))
        retire()

    monkeypatch.setattr(owner, "retire", record)
    sent = []
    result = object()

    def send():
        guard.issued = True
        sent.append((lock.depth, owner.transferred, lease._enqueue_started))
        return result

    def dispatch():
        return mesh_setup._dispatch_sample_bound(
            handle, send, setup_token=token, sample_authority=lease, guard=guard, render_id=RENDER)

    return NS(handle=handle, lock=lock, clock=clock, sibling=sibling, lease=lease,
              monitor=monitor, guard=guard, owner=owner, dispatch=dispatch,
              sent=sent, result=result, retired=retired)


def _settled(case, state, *, callback, debt=False):
    lease = case.lease
    assert case.lock.depth == 0
    assert case.handle.sample_leases == {GEN: 1}
    assert case.handle.abandoned_sample_leases == ({GEN: 1} if debt else {})
    assert case.handle._cancel_admissions == {case.sibling._cancel_request}
    assert not case.sibling._cancel_request.retired
    assert case.sibling._terminal_state() is None and case.sibling._registered
    assert lease._cancel_request is case.monitor._cancel_request
    assert lease._cancel_request.retired and not lease._registered
    assert lease.state == state and not lease.readers and lease.retire_to is None
    assert lease._retirement_plan is None and lease._pending_completion is None
    assert not lease.finalizers and not lease._delivery_claim
    assert case.owner.departed and not case.owner.live()
    assert case.retired == ([(0, state, 0, True)] if callback else [])


@pytest.mark.parametrize("point", ["before callback", "after callback", "after transfer"])
def test_plan_alone_prevents_enqueue_and_recovers_exact_ownership(case, monkeypatch, point):
    lease, guard = case.lease, case.guard
    handoff, install, check = guard.handoff_locked, lease.add_finalizer, guard.check
    plans, additions = [], []

    def interrupt_retirement():
        assert case.lock.depth == 1 and not plans
        assert case.handle.sample_leases == {GEN: 2}
        assert lease._cancel_request in case.handle._cancel_admissions
        assert not lease._enqueue_started
        # Stop between publication of the plan and its first accounting store.
        lease._retirement_plan = lease._build_retirement_plan_locked("abandoned")
        assert lease.state == "active" and lease.retire_to is None
        assert lease._terminal_state() == "abandoned"
        plans.append(lease._retirement_plan)

    def transfer(target):
        assert target is lease
        if point == "before callback":
            interrupt_retirement()
        handoff(target)

    def add(callback):
        additions.append(callback)
        install(callback)
        if point == "after callback":
            interrupt_retirement()

    def verify():
        check()
        if point == "after transfer" and case.owner.transferred and not plans:
            interrupt_retirement()

    monkeypatch.setattr(guard, "handoff_locked", transfer)
    monkeypatch.setattr(lease, "add_finalizer", add)
    monkeypatch.setattr(guard, "check", verify)
    with pytest.raises(ArtifactBindingError):
        with guard.admission():
            case.dispatch()
    assert len(plans) == 1 and plans[0].retired and not plans[0].abandoned
    assert additions == ([] if point == "before callback" else [case.owner.retire])
    assert case.owner.transferred is (point == "after transfer")
    assert not guard.issued and not case.sent and not lease._enqueue_started
    assert lease.future is None
    _settled(case, "abandoned", callback=point != "before callback")
    lease.abandon()
    _settled(case, "abandoned", callback=point != "before callback")


@pytest.mark.parametrize("point", ["before callback", "after callback", "after transfer"])
def test_interrupted_handoff_preserves_primary_and_only_attached_finalizers(case, monkeypatch, point):
    lease, guard = case.lease, case.guard
    install, check = lease.add_finalizer, guard.check
    cause = _Interrupted()

    def add(callback):
        if point == "before callback":
            raise cause
        install(callback)
        if point == "after callback":
            raise cause

    def verify():
        check()
        if point == "after transfer" and case.owner.transferred:
            raise cause

    monkeypatch.setattr(lease, "add_finalizer", add)
    monkeypatch.setattr(guard, "check", verify)
    with pytest.raises(_Interrupted) as caught:
        with guard.admission():
            case.dispatch()
    assert caught.value is cause
    assert case.owner.transferred is (point == "after transfer")
    assert not guard.issued and not case.sent and not lease._enqueue_started
    assert lease.future is None
    _settled(case, "abandoned", callback=point != "before callback")
    lease.abandon()
    _settled(case, "abandoned", callback=point != "before callback")


@pytest.mark.parametrize("condition", [False, True])
@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("point", ["before acquire", "after acquire", "before release", "after release"])
def test_interrupted_hold_restores_only_its_own_level(case, point, depth, condition):
    lock = case.lock
    lock.depth = depth
    lock.point = point
    entered = []
    with pytest.raises(_Interrupted) as caught:
        with case.guard.hold(_condition(lock) if condition else lock, until=10.25) as acquired:
            entered.append((acquired, lock.depth))
    assert caught.value is lock.failure and lock.point is None
    assert lock.bounds == [0.25]
    assert entered == ([(True, depth + 1)] if point.endswith("release") else [])
    assert lock.depth == depth


@pytest.mark.parametrize("condition", [False, True])
@pytest.mark.parametrize("available", [False, True])
def test_nested_hold_respects_remaining_deadline_without_consuming_outer_levels(case, condition, available):
    lock = case.lock
    lock.depth = 2
    lock.available = available
    target = _condition(lock) if condition else lock
    case.clock.now = END - 0.125
    if available:
        lock.on_acquire = lambda: setattr(case.clock, "now", END)
        with pytest.raises(TimeoutError), case.guard.hold(target, until=END + 1):
            pytest.fail("deadline passed during acquisition")
    else:
        with case.guard.hold(target, until=END + 1) as acquired:
            assert not acquired
    assert lock.depth == 2 and lock.bounds == [0.125]


@pytest.mark.parametrize("point", ["before release", "after release"])
def test_interrupted_dispatch_unlock_recovers_after_possible_delivery(case, point, monkeypatch):
    lease = case.lease
    bind = lease._bind_future_locked

    def arm(future):
        bind(future)
        case.lock.point = point

    monkeypatch.setattr(lease, "_bind_future_locked", arm)
    with pytest.raises(_Interrupted) as caught:
        with case.guard.admission():
            case.dispatch()
    assert caught.value is case.lock.failure
    assert case.sent == [(1, True, True)] and case.guard.issued
    assert lease.future is case.result and case.owner.transferred
    _settled(case, "abandoned", callback=True, debt=True)
    lease.abandon()
    _settled(case, "abandoned", callback=True, debt=True)


@pytest.mark.parametrize("abandon", [False, True])
def test_live_reader_holds_both_owners_through_nested_teardown(case, abandon):
    handle, lease = case.handle, case.lease
    with case.guard.admission():
        assert case.dispatch() is lease
    assert case.sent == [(1, True, True)] and lease.future is case.result
    assert case.owner.departed and case.owner.transferred and case.owner.live()
    # Drive the same key handoff as a lost token without invoking a destructor.
    key = object()
    lease._begin_read_token(key)
    state = "abandoned" if abandon else "consumed"
    if abandon:
        lease.abandon()
    else:
        lease.release()
    assert lease.retire_to == state and lease.readers == 1
    assert not case.retired and case.owner.live()
    with pytest.raises(ArtifactBindingError):
        dual_bake_wait._Reservation(RENDER, True).refuse_duplicate(handle)
    with mesh_setup.lifecycle_lock(handle, "outer", timeout_s=0.5):
        with mesh_setup.lifecycle_lock(handle, "inner", timeout_s=0.25):
            mesh_lease_retirement.recover(lease, key)
            assert case.lock.depth == 2 and lease.readers == 1
        assert case.lock.depth == 1 and not case.retired
        assert handle.sample_leases == {GEN: 2} and not handle.abandoned_sample_leases
        assert handle._cancel_admissions == {lease._cancel_request, case.sibling._cancel_request}
        assert not lease._cancel_request.retired and case.owner.live()
    _settled(case, state, callback=True, debt=abandon)
    mesh_lease_retirement.recover(lease, key)
    _settled(case, state, callback=True, debt=abandon)
    dual_bake_wait._Reservation(RENDER, True).refuse_duplicate(handle)
