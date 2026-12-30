"""Drive the quote reader slots with inline callbacks and virtual time."""

import threading
import time
from functools import partial
from types import SimpleNamespace
from weakref import ref

import pytest

from dgx_monarch import quote_wait as wait


class _Interrupted(BaseException):
    pass


class _Condition:
    def __init__(self):
        self.held = False
        self.stale = False
        self.death = _Interrupted()

    def __enter__(self):
        assert not self.stale, "touched an inherited lock"
        assert not self.held, "a contender would block here"
        self.held = True
        return self

    def __exit__(self, *args):
        assert self.held
        self.held = False

    def notify_all(self):
        assert self.held

    notify = notify_all

    def wait(self, timeout=None):
        assert self.held
        raise self.death


@pytest.fixture
def rig(monkeypatch):
    state = SimpleNamespace(now=0, active=None, scheduled=[], before=None, after=None,
                            exiting=False, pid=10, construction_error=None)

    class Slot:
        def __init__(self, *, target, name, daemon):
            assert daemon is True
            if state.construction_error:
                raise state.construction_error
            self.target = target

        def start(self):
            if state.before:
                state.before()
            state.scheduled.append(self)
            if state.after:
                state.after()

        def invoke(self, callback):
            previous = state.active
            state.active = self
            try:
                callback()
            finally:
                state.active = previous

        def step(self):
            self.invoke(partial(state.pool._run, self))

    monkeypatch.setattr(wait, "threading", SimpleNamespace(
        Thread=Slot, Condition=_Condition, current_thread=lambda: state.active,
        enumerate=lambda: list(state.scheduled)))
    monkeypatch.setattr(wait, "time", SimpleNamespace(monotonic=lambda: state.now))
    monkeypatch.setattr(wait, "driver_exit", SimpleNamespace(
        exiting=lambda: state.exiting, carrying_quiet=lambda fn: fn))
    monkeypatch.setattr(wait, "mesh_helpers", SimpleNamespace(
        get_off_loop=lambda future, seconds: future.get(timeout=seconds)))
    # Supply a local process identity without changing the system module.
    monkeypatch.setattr(wait, "os", SimpleNamespace(getpid=lambda: state.pid), raising=False)
    state.pool = wait._Readers(1)
    return state


def test_two_busy_slots_reject_duplicates_and_excess_then_reuse(rig):
    pool = rig.pool = wait._Readers(2)
    seen = []
    first, second, third = object(), object(), object()

    def mark():
        seen.append(rig.active)

    assert pool.submit(first, mark, 1)
    assert not pool.submit(first, mark, 1)
    assert pool.submit(second, mark, 1)
    assert not pool.submit(third, mark, 1)
    left, right = rig.scheduled
    right.step()
    assert pool.submit(third, mark, 1)
    left.step()
    right.step()
    assert seen == [right, left, right]
    assert rig.scheduled == [left, right]


@pytest.mark.parametrize("abandon", [True, False])
def test_busy_get_keeps_ownership_until_return(rig, abandon):
    pool = rig.pool
    receipts = {}
    batch = wait._Batch(receipts)
    calls = []
    denied = []

    def get(*, timeout):
        calls.append((rig.active, timeout))
        rig.now = 1
        if abandon:
            batch.close()
        for other in (future, object(), object()):
            denied.append(pool.submit(other, unexpected, 3))
        rig.now = 1 if abandon else 2
        return "old"

    def unexpected():
        pytest.fail("a contender displaced a live get")

    future = SimpleNamespace(get=get)
    assert pool.submit(future, partial(batch.read, 0, future, 1), 1)
    slot, = rig.scheduled
    slot.step()
    assert calls == [(slot, 1)]
    assert denied == [False] * 3
    assert batch.close() == receipts == {}
    fresh = wait._Batch()
    peer = SimpleNamespace(get=lambda *, timeout: (rig.active, timeout))
    assert pool.submit(peer, partial(fresh.read, 1, peer, 3), 3)
    slot.step()
    assert fresh.close() == {1: wait.Observation(0, (slot, 3 - rig.now))}
    assert rig.scheduled == [slot]


@pytest.mark.parametrize("exit_during_start", [False, True])
def test_delayed_start_rechecks_admission_before_accepting(rig, exit_during_start):
    def delay():
        if exit_during_start:
            rig.exiting = True
        else:
            rig.now = 1

    rig.after = delay
    assert not rig.pool.submit(object(), lambda: pytest.fail("expired"), 1)
    assert len(rig.scheduled) == 1


@pytest.mark.parametrize("duplicate", [True, False])
def test_start_does_not_hold_the_condition_against_a_contender(rig, duplicate):
    attempts = []
    first, second = object(), object()
    if duplicate:
        rig.pool = wait._Readers(2)
        second = first
    calls = []

    def contend():
        rig.after = None
        attempts.append(rig.pool.submit(second, lambda: calls.append(second), 1))

    rig.after = contend
    assert rig.pool.submit(first, lambda: calls.append(first), 1)
    assert attempts == [False]
    slot, = rig.scheduled
    slot.step()
    assert calls == [first]


def test_constructor_failure_releases_capacity(rig):
    rig.construction_error = RuntimeError()
    calls = []
    future = object()
    assert not rig.pool.submit(future, lambda: calls.append("failed"), 1)
    assert not rig.scheduled
    rig.construction_error = None
    assert rig.pool.submit(future, lambda: calls.append("retry"), 1)
    slot, = rig.scheduled
    slot.step()
    assert calls == ["retry"]


@pytest.mark.parametrize("error", [RuntimeError, _Interrupted])
@pytest.mark.parametrize("scheduled", [False, True])
def test_start_failure_never_loses_a_scheduled_reader(rig, error, scheduled):
    cause = error()
    calls = []

    def fail():
        rig.before = rig.after = None
        raise cause

    if scheduled:
        rig.after = fail
    else:
        rig.before = fail
    pool = rig.pool
    old, fresh = object(), object()
    if error is RuntimeError:
        assert not pool.submit(old, lambda: calls.append(old), 1)
    else:
        with pytest.raises(_Interrupted) as caught:
            pool.submit(old, lambda: calls.append(old), 1)
        assert caught.value is cause
    assert len(rig.scheduled) == int(scheduled)
    if scheduled:
        orphan, = rig.scheduled
        assert not pool.submit(fresh, lambda: calls.append(fresh), 1)
        orphan.invoke(orphan.target)
        assert orphan not in pool.jobs
    else:
        assert not calls and not pool.starting  # no thread came to be: its slot is free again
    assert pool.submit(fresh, lambda: calls.append(fresh), 1)
    rig.scheduled[-1].step()
    assert calls == [fresh]


def test_a_thread_limit_reached_for_a_while_costs_no_slot(monkeypatch):
    """Real threads: more failed starts than there are slots, then a start that works."""
    launch = next(name for name in ("_start_joinable_thread", "_start_new_thread") if hasattr(threading, name))

    def none_left(*args, **kwargs):
        raise RuntimeError("can't start new thread")

    pool, answered = wait._Readers(2), threading.Event()
    with monkeypatch.context() as patch:
        patch.setattr(threading, launch, none_left)
        assert not any(pool.submit(object(), answered.set, time.monotonic() + 30) for _ in range(5))
    assert not pool.starting and not pool.jobs
    assert pool.submit(object(), answered.set, time.monotonic() + 30)
    assert answered.wait(30)


@pytest.mark.parametrize("idle", [True, False])
def test_reader_loop_death_retires_the_exact_slot(rig, idle):
    pool = rig.pool = wait._Readers(2)
    calls = []
    failure = _Interrupted()

    def read():
        calls.append(rig.active)
        if not idle:
            raise failure

    first, peer, replacement = object(), object(), object()
    assert pool.submit(first, read, 1)
    assert pool.submit(peer, lambda: calls.append(rig.active), 1)
    dead, survivor = rig.scheduled
    with pytest.raises(_Interrupted) as caught:
        dead.invoke(dead.target)
    assert caught.value is (pool.ready.death if idle else failure)
    assert dead not in pool.jobs
    assert not pool.submit(peer, read, 1)
    assert pool.submit(replacement, lambda: calls.append(rig.active), 1)
    new = rig.scheduled[2]
    survivor.step()
    new.step()
    assert calls == [dead, survivor, new]


def test_inherited_pool_rejects_before_touching_stale_condition(rig):
    assert rig.pool.submit(object(), lambda: None, 1)
    rig.pid += 1
    rig.pool.ready.stale = True
    assert not rig.pool.submit(object(), lambda: None, 1)
    assert len(rig.scheduled) == 1


def test_starting_reader_that_dies_before_acceptance_is_not_published(rig):
    pool = rig.pool
    calls = []

    def enter():
        rig.after = None
        early, = rig.scheduled
        with pytest.raises(_Interrupted) as caught:
            early.invoke(early.target)
        assert caught.value is pool.ready.death

    rig.after = enter
    future = object()
    assert not pool.submit(future, lambda: calls.append("early"), 1)
    assert pool.submit(future, lambda: calls.append("new"), 1)
    rig.scheduled[1].step()
    assert calls == ["new"]


def test_interrupted_notification_keeps_occupancy_until_acknowledged(rig):
    pool = rig.pool
    cause = _Interrupted()
    calls = []
    original = pool.ready.notify_all

    def interrupt():
        pool.ready.notify_all = original
        raise cause

    pool.ready.notify_all = interrupt
    with pytest.raises(_Interrupted) as caught:
        pool.submit(object(), lambda: calls.append("cancelled"), 1)
    assert caught.value is cause
    orphan, = rig.scheduled
    assert not pool.submit(object(), lambda: calls.append("contender"), 1)
    orphan.invoke(orphan.target)
    assert pool.submit(object(), lambda: calls.append("new"), 1)
    rig.scheduled[1].step()
    assert calls == ["new"]


def test_expired_launch_drops_callback_before_reader_arrives(rig):
    def read():
        pytest.fail("expired reader ran")

    rig.after = lambda: setattr(rig, "now", 1)
    callback = ref(read)
    assert not rig.pool.submit(object(), read, 1)
    del read
    assert callback() is None
    assert not rig.pool.submit(object(), lambda: None, 2)
    orphan, = rig.scheduled
    orphan.invoke(orphan.target)
    assert rig.pool.submit(object(), lambda: None, 2)
    rig.scheduled[1].step()


def test_competing_submission_cannot_claim_a_dying_reader(rig, monkeypatch):
    pool = rig.pool
    failures = []
    attempts = []
    original = _Condition.__exit__

    def compete(condition, *args):
        original(condition, *args)
        if failures and not attempts:
            attempts.append("entered")
            attempts.append(pool.submit(object(), lambda: failures.append(rig.active), 1))

    def fail():
        failures.append(rig.active)
        raise _Interrupted

    monkeypatch.setattr(_Condition, "__exit__", compete)
    assert pool.submit(object(), fail, 1)
    dead, = rig.scheduled
    with pytest.raises(_Interrupted):
        dead.invoke(dead.target)
    assert dead not in pool.jobs
    assert attempts[:1] == ["entered"]
    if not attempts[1]:
        assert pool.submit(object(), lambda: failures.append(rig.active), 1)
    replacement = rig.scheduled[1]
    replacement.step()
    assert failures == [dead, replacement]


def test_sleeping_reader_rechecks_cancellation_after_lost_notification(rig, monkeypatch):
    pool = rig.pool
    ready = pool.ready
    cancel = pool._cancel_start
    notify = ready.notify_all
    primary = _Interrupted()
    lost = _Interrupted()
    calls = []
    pauses = []

    def fail_start():
        rig.after = None
        raise primary

    def interrupt():
        assert ready.held
        ready.notify_all = notify
        raise lost

    def schedule(startup):
        # Let the reader enter just before the submitter takes the lock to cancel.
        monkeypatch.setattr(pool, "_cancel_start", cancel)
        orphan, = rig.scheduled

        def asleep(timeout=None):
            assert ready.held and not pauses
            pauses.append(timeout)
            ready.held = False
            try:
                ready.notify_all = interrupt
                with pytest.raises(_Interrupted) as caught:
                    cancel(startup)
                assert caught.value is lost
                assert startup.identity is None and pool.starting == {startup}
                assert not pool.jobs
                assert not pool.submit(object(), lambda: calls.append("early"), 1)
                # Without a finite wakeup this reader would never resume.
                assert timeout is not None and 0 < timeout < float("inf")
                return False
            finally:
                ready.held = True

        monkeypatch.setattr(ready, "wait", asleep)
        orphan.invoke(orphan.target)
        assert not pool.starting and not pool.jobs
        calls.append("retired")
        # Resume the submitter at the interrupted notification.
        raise lost

    rig.after = fail_start
    monkeypatch.setattr(pool, "_cancel_start", schedule)
    with pytest.raises(_Interrupted) as caught:
        pool.submit(object(), lambda: calls.append("cancelled"), 1)
    assert caught.value is primary
    assert len(pauses) == 1 and not pool.starting and not pool.jobs
    assert calls == ["retired"]
    assert pool.launch.get(None) is None
    assert pool.submit(object(), lambda: calls.append("new"), 1)
    rig.scheduled[1].step()
    assert calls == ["retired", "new"]


@pytest.mark.parametrize("missed_cleanup", [True, False])
def test_live_pending_reader_retires_before_unlock_at_its_original_cutoff(rig, monkeypatch, missed_cleanup):
    pool = rig.pool
    ready = pool.ready
    primary = _Interrupted()
    future = object()
    calls = []
    pauses = []
    retired = []
    cutoff = 4.25
    rig.now = 4
    unlock = _Condition.__exit__
    cancel = pool._cancel_start

    def release(condition, *args):
        if rig.active is not None and rig.now == cutoff and not retired:
            retired.append(not pool.starting and not pool.jobs)
        unlock(condition, *args)

    def pause(timeout=None):
        assert ready.held and not pauses
        pauses.append(timeout)
        ready.held = False
        try:
            startup, = pool.starting
            assert startup.identity == id(future)
            assert not pool.submit(object(), lambda: calls.append("early"), 6)
            assert 0 < timeout <= cutoff - rig.now
            rig.now = cutoff
            return False
        finally:
            ready.held = True

    def arrive():
        rig.after = None
        if missed_cleanup:
            raise primary
        # The submitter cannot finish starting until this callback returns.
        slot, = rig.scheduled
        slot.invoke(slot.target)

    def interrupt(startup):
        monkeypatch.setattr(pool, "_cancel_start", cancel)
        assert startup.identity == id(future)
        raise _Interrupted()

    monkeypatch.setattr(_Condition, "__exit__", release)
    monkeypatch.setattr(ready, "wait", pause)
    rig.after = arrive
    if missed_cleanup:
        monkeypatch.setattr(pool, "_cancel_start", interrupt)
        with pytest.raises(_Interrupted) as caught:
            pool.submit(future, lambda: calls.append("old"), cutoff)
        assert caught.value is primary
        slot, = rig.scheduled
        slot.invoke(slot.target)
    else:
        assert not pool.submit(future, lambda: calls.append("old"), cutoff)
    assert retired == [True] and len(pauses) == 1
    assert pool.submit(future, lambda: calls.append("replacement"), 6)
    rig.scheduled[1].step()
    assert calls == ["replacement"]


def test_cutoff_does_not_retire_an_accepted_job_or_an_unseen_launch(rig):
    pool = rig.pool = wait._Readers(2)
    calls = []
    first, second, third = object(), object(), object()

    def interrupt():
        rig.after = None
        raise _Interrupted()

    rig.after = interrupt
    with pytest.raises(_Interrupted):
        pool.submit(first, lambda: calls.append("cancelled"), 1)
    assert pool.submit(second, lambda: calls.append("accepted"), 1)
    unseen, accepted = rig.scheduled
    rig.now = 1
    assert not pool.submit(third, lambda: calls.append("early"), 2)
    with pytest.raises(_Interrupted) as caught:
        accepted.invoke(accepted.target)
    assert caught.value is pool.ready.death
    assert calls == ["accepted"]
    assert len(pool.starting) == 1
    unseen.invoke(unseen.target)
    assert not pool.starting and not pool.jobs
    assert calls == ["accepted"]
