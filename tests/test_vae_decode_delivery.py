"""Synchronous handoffs on the real unit board. No threads, RPCs or tensor operations."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from dgx_monarch import vae_decode_schedule as schedule
from dgx_monarch.vae_decode_plan import Geometry, MultidimReplay


class _Turns:
    """A non-reentrant condition with a single scripted wakeup and a local clock."""

    def __init__(self):
        self.now = 0.0
        self.held = False
        self.wakeup = None

    def monotonic(self):
        return self.now

    def acquire(self):
        assert not self.held, "driver code ran under the board lock"
        self.held = True

    def release(self):
        assert self.held
        self.held = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()

    def notify_all(self):
        assert self.held

    def wait(self, timeout):
        callback, self.wakeup = self.wakeup, None
        assert callback is not None, "unexpected wait"
        assert timeout > 0
        self.release()
        try:
            self.now += timeout
            callback()
        finally:
            self.acquire()


@pytest.fixture
def turns(monkeypatch):
    clock = _Turns()
    monkeypatch.setattr(schedule, "time", clock)
    return clock


def _board(turns, count, size=4):
    board = schedule.UnitBoard(count, unit_bytes=[size] * count, budget_bytes=size * (count - 1))
    board._cond = turns
    return board


def _mixed(turns):
    board = _board(turns, 5)
    assert [board.claim(rank) for rank in (7, 8, 7, 7)] == [4, 3, 2, 1]
    board.deliver(4, 7, "buffered")
    board.deliver(3, 8, "healthy")
    board.deliver(1, 7, "first")
    assert board.reserved_bytes == board.stats.peak_bytes == 16
    assert board.take(0, max_wait_s=0) == (False, None)
    return board


def _check_mixed_tail(board, cause):
    assert board.reserved_bytes == 4
    board.deliver(2, 7, "late")
    board.deliver(4, 7, "repeat")
    board.fail(7, "secondary")
    assert board.reserved_bytes == 4
    assert board.take(2, max_wait_s=0) == (False, None)
    assert board.take(3, max_wait_s=0) == (True, "healthy")
    assert board.take(4, max_wait_s=0) == (False, None)
    assert board.reserved_bytes == 0
    assert board.stats.remote.get(7, 0) == 0 and board.stats.remote[8] == 1
    assert (board.stats.local, board.stats.fallback) == (4, 3)
    assert board.stats.failures == [schedule.RankFailure(7, cause)]


def test_transport_failure_preserves_deliveries_before_take(turns):
    board = _mixed(turns)
    board.fail(7, "send failed")
    board.deliver(2, 7, "late")
    assert board.reserved_bytes == 12
    assert board.take(1, max_wait_s=0) == (True, "first")
    assert board.take(2, max_wait_s=0) == (False, None)
    assert board.take(3, max_wait_s=0) == (True, "healthy")
    assert board.take(4, max_wait_s=0) == (True, "buffered")
    assert board.stats.remote == {7: 2, 8: 1}
    assert (board.stats.local, board.stats.fallback) == (2, 1)
    assert board.stats.failures == [schedule.RankFailure(7, "send failed")]
    assert board.reserved_bytes == 0


@pytest.mark.parametrize("fault", ["unreadable", "wrong unit"])
def test_pump_distinguishes_an_unreadable_answer_from_a_contradiction(turns, fault):
    board = _board(turns, 3)
    checked = []

    def accept(value, unit):
        checked.append((value, unit))
        if unit == 1 and fault == "unreadable":
            raise RuntimeError("inspect failed")
        return None if value == unit else "wrong unit"

    def receive(handle, timeout):
        return 2 if fault == "wrong unit" else handle

    schedule.pump(board, 7, lambda rank, unit: unit, receive,
                  first_timeout_s=0, unit_timeout_s=0, accept=accept)
    assert checked == [(2, 2), (2 if fault == "wrong unit" else 1, 1)]
    assert board.take(0, max_wait_s=0) == (False, None)
    assert board.take(1, max_wait_s=0) == (False, None)
    if fault == "unreadable":
        assert board.take(2, max_wait_s=0) == (True, 2)
        assert "inspect failed" in board.stats.failures[0].cause
        assert board.stats.remote == {7: 1}
        assert (board.stats.local, board.stats.fallback) == (2, 1)
    else:
        assert board.take(2, max_wait_s=0) == (False, None)
        assert board.stats.failures == [schedule.RankFailure(7, "wrong unit")]
        assert not board.stats.remote
        assert (board.stats.local, board.stats.fallback) == (3, 2)
    assert board.reserved_bytes == 0


def test_rejection_discards_pending_and_buffered_siblings(turns):
    board = _mixed(turns)
    assert board.take(1, max_wait_s=0) == (True, "first")
    board.reject(1, "wrong shape")
    _check_mixed_tail(board, "wrong shape")


def test_duplicate_rejection_does_not_debit_a_different_unit(turns):
    board = _board(turns, 3)
    assert [board.claim(7), board.claim(7)] == [2, 1]
    assert board.take(0, max_wait_s=0) == (False, None)
    for unit in (1, 2):
        board.deliver(unit, 7, unit)
        assert board.take(unit, max_wait_s=0) == (True, unit)
    board.reject(2, "bad second")
    board.reject(2, "again")
    assert board.stats.remote == {7: 1}
    assert (board.stats.local, board.stats.fallback) == (2, 1)
    assert board.stats.failures == [schedule.RankFailure(7, "bad second")]
    assert board.reserved_bytes == 0


def test_rejected_unit_cannot_be_consumed_or_counted_again(turns):
    board = _board(turns, 2)
    assert board.claim(7) == 1
    board.deliver(1, 7, "bad")
    assert board.take(1, max_wait_s=0) == (True, "bad")
    board.reject(1, "bad unit")
    board.deliver(1, 7, "late")
    assert board.take(1, max_wait_s=0) == (False, None)
    assert (board.stats.local, board.stats.fallback, board.stats.remote) == (1, 1, {7: 0})
    assert board.reserved_bytes == 0


def test_healthy_owner_keeps_first_delivery_and_releases_room_once(turns):
    board = schedule.UnitBoard(5, unit_bytes=[6] * 5, budget_bytes=6)
    board._cond = turns
    assert board.claim(7) == 1
    board.deliver(1, 8, "other rank")
    board.deliver(1, 7, "first")
    board.deliver(1, 7, "duplicate")
    assert board.take(0, max_wait_s=0) == (False, None)
    assert board.claim(8) is None
    assert board.take(1, max_wait_s=0) == (True, "first")
    assert board.claim(8) == 3
    board.fail(7, "unrelated")
    board.deliver(1, 7, "late")
    assert board.reserved_bytes == board.stats.peak_bytes == 6
    assert board.take(2, max_wait_s=0) == (False, None)
    board.deliver(3, 8, "next")
    assert board.take(3, max_wait_s=0) == (True, "next")
    assert board.stats.remote == {7: 1, 8: 1}
    assert board.reserved_bytes == 0


def test_close_drops_late_replies_before_their_handlers_run(turns):
    board = _board(turns, 3)
    events = []

    def reply(unit, timeout):
        events.append(("reply", unit))
        board.close()
        return unit

    schedule.pump(board, 7, lambda rank, unit: unit, reply, first_timeout_s=0, unit_timeout_s=0,
                  accept=lambda value, unit: events.append(("accept", unit)),
                  unwrap=lambda value: events.append(("unwrap", value)))
    board.close()
    board.deliver(1, 7, "late")
    board.fail(7, "after close")
    assert events == [("reply", 2)]
    assert board.closed and board.claim(8) is None and board.reserved_bytes == 0
    assert not board.stats.failures and not board.stats.remote
    assert (board.stats.local, board.stats.fallback) == (0, 0)


class _View:
    device = SimpleNamespace(type="meta")
    shape = (1, 1, 1)

    def __init__(self, offset):
        self.offset = offset

    def storage_offset(self):
        return self.offset

    def stride(self):
        return (1, 1, 1)


class _Interrupted(BaseException):
    pass


def _result(label, dtype="reference", channels=3):
    return SimpleNamespace(label=label, ndim=3, shape=(1, channels, 1), dtype=dtype)


def _replay(board, count, local, *, interrupt=None):
    plan = [Geometry(i, _View.shape, (1, 1, 1)) for i in range(count)]
    return MultidimReplay(board, plan, _View(0), local, "cpu", max_wait_s=1, check_interrupt=interrupt)


def test_replay_keeps_credit_and_bytes_pending_until_the_dtype_check(turns):
    board = _board(turns, 2)
    assert board.claim(7) == 1
    observations = []

    class Reply:
        shape = (1, 3, 1)

        @property
        def dtype(self):
            observations.append((turns.held, board.reserved_bytes, board.stats.remote.get(7, 0)))
            return "reference"

    result = Reply()
    board.deliver(1, 7, result)
    calls = []

    def local(view):
        calls.append(view.offset)
        return _result(view.offset)

    replay = _replay(board, 2, local)
    assert replay(_View(0)).label == 0
    assert replay(_View(1)) is result
    assert observations and all(row == (False, 4, 0) for row in observations)
    assert calls == [0] and board.stats.remote == {7: 1}
    assert board.reserved_bytes == 0


@pytest.mark.parametrize("fault", ["dtype", "channels"])
def test_replay_refuses_incompatible_replies_and_runs_local_once(turns, fault):
    board = _board(turns, 4)
    assert [board.claim(rank) for rank in (7, 8, 7)] == [3, 2, 1]
    calls = []

    def local(view):
        calls.append(view.offset)
        return _result(view.offset)

    class Reply:
        shape = (1, 4 if fault == "channels" else 3, 1)

        @property
        def dtype(self):
            assert not turns.held
            return "different" if fault == "dtype" else "reference"

    healthy = _result("other rank")
    board.deliver(3, 7, _result("buffered"))
    board.deliver(2, 8, healthy)
    board.deliver(1, 7, Reply())
    replay = _replay(board, 4, local)
    assert replay(_View(0)).label == 0
    assert replay(_View(1)).label == 1
    assert replay(_View(2)) is healthy
    assert replay(_View(3)).label == 3
    assert calls == [0, 1, 3]
    assert board.stats.remote.get(7, 0) == 0 and board.stats.remote[8] == 1
    assert (board.stats.local, board.stats.fallback) == (3, 2)
    assert [failure.rank for failure in board.stats.failures] == [7]
    assert board.reserved_bytes == 0


def test_interrupt_after_wakeup_cannot_accept_a_delivery_or_start_local(turns):
    board = _board(turns, 2)
    assert board.claim(7) == 1
    turns.wakeup = lambda: board.deliver(1, 7, _result("late"))
    calls = []

    def local(view):
        calls.append(view.offset)
        return _result(view.offset)

    def interrupt():
        assert not turns.held
        raise _Interrupted

    replay = _replay(board, 2, local, interrupt=interrupt)
    assert replay(_View(0)).label == 0
    with pytest.raises(_Interrupted):
        replay(_View(1))
    assert turns.now > 0 and calls == [0]
    board.close()
    assert not board.stats.remote and board.stats.local == 1
    assert board.stats.fallback == board.reserved_bytes == 0


@pytest.mark.parametrize("fault", ["transport", "wrong unit"])
def test_replay_rechecks_the_owner_after_validation(turns, fault):
    # The new window opens while the driver checks unit 2. The same pump
    # encounters an independent transport error or a contrary reply for 5.
    board = schedule.UnitBoard(6, unit_bytes=[4] * 6, budget_bytes=8)
    board._cond = turns
    assert board.claim(7) == 2
    pending = []
    held = []
    calls = []

    def receive(handle, timeout):
        pending.append(handle)
        if fault == "transport":
            raise RuntimeError("lost response")
        return handle + 1

    class Reply:
        shape = (1, 3, 1)

        @property
        def dtype(self):
            assert not turns.held
            if not pending:
                schedule.pump(board, 7, lambda rank, unit: unit, receive, window=1,
                              first_timeout_s=0, unit_timeout_s=0,
                              accept=lambda value, unit: None if value == unit else "wrong unit")
                held.append(board.reserved_bytes)
            return "reference"

    def local(view):
        calls.append(view.offset)
        return _result(view.offset)

    value = Reply()
    board.deliver(2, 7, value)
    replay = _replay(board, 6, local)
    assert [replay(_View(i)).label for i in (0, 1)] == [0, 1]
    result = replay(_View(2))
    assert pending == [5]
    assert board.claim(7) is None
    if fault == "transport":
        assert result is value
        assert "lost response" in board.stats.failures[0].cause
        assert board.stats.remote == {7: 1}
        assert calls == [0, 1]
    else:
        assert result is not value and result.label == 2
        assert board.stats.failures == [schedule.RankFailure(7, "wrong unit")]
        assert not board.stats.remote
        assert calls == [0, 1, 2]
    assert [replay(_View(i)).label for i in (3, 4, 5)] == [3, 4, 5]
    assert calls[-3:] == [3, 4, 5]
    assert held == [4]
    assert board.stats.local == len(calls)
    assert board.stats.fallback == (1 if fault == "transport" else 2)
    assert board.reserved_bytes == 0


@pytest.mark.parametrize("error", [_Interrupted, RuntimeError])
def test_validation_exception_cannot_credit_or_retry_the_remote_unit(turns, error):
    board = _board(turns, 2)
    assert board.claim(7) == 1
    calls = []

    class Reply:
        @property
        def dtype(self):
            assert not turns.held
            raise error("during validation")

    def local(view):
        calls.append(view.offset)
        return _result(view.offset)

    board.deliver(1, 7, Reply())
    replay = _replay(board, 2, local)
    assert replay(_View(0)).label == 0
    with pytest.raises(error, match="during validation"):
        replay(_View(1))
    board.close()
    assert calls == [0] and not board.stats.remote
    assert (board.stats.local, board.stats.fallback, board.reserved_bytes) == (1, 0, 0)


def test_failed_local_recovery_is_never_replayed(turns):
    board = _board(turns, 2)
    assert board.claim(7) == 1
    board.deliver(1, 7, _result("bad", dtype="different"))
    calls = []

    def local(view):
        calls.append(view.offset)
        if view.offset:
            raise RuntimeError("local failure")
        return _result(view.offset)

    replay = _replay(board, 2, local)
    assert replay(_View(0)).label == 0
    with pytest.raises(RuntimeError, match="local failure"):
        replay(_View(1))
    assert calls == [0, 1] and board.stats.remote.get(7, 0) == 0
    assert (board.stats.local, board.stats.fallback, board.reserved_bytes) == (2, 1, 0)


# Proposed API. These selectors are separate from every current-interface case.
def test_validator_keeps_identity_and_budget_until_commit(turns):
    board = schedule.UnitBoard(5, unit_bytes=[6] * 5, budget_bytes=6)
    board._cond = turns
    assert board.claim(7) == 1
    reply = object()
    board.deliver(1, 7, reply)
    assert board.take(0, max_wait_s=0) == (False, None)
    seen = []

    def validate(unit, rank, value):
        assert not turns.held
        seen.append((unit, rank, value))
        assert board.reserved_bytes == 6 and not board.stats.remote
        assert board.claim(8) is None
        board.deliver(unit, 8, "not the owner")
        board.deliver(unit, rank, "replacement")

    assert board.take(1, max_wait_s=0, validate=validate) == (True, reply)
    assert seen == [(1, 7, reply)]
    assert board.stats.remote == {7: 1} and board.reserved_bytes == 0
    assert board.claim(8) == 3
    board.close()
    assert board.reserved_bytes == 0 and board.stats.peak_bytes == 6


@pytest.mark.parametrize("retired", [False, True])
def test_validator_rejection_also_invalidates_a_previously_retired_owner(turns, retired):
    board = _mixed(turns)
    if retired:
        board.fail(7, "send failed")
    seen = []

    def validate(unit, rank, value):
        assert not turns.held
        seen.append((unit, rank, value))
        assert board.reserved_bytes == (12 if retired else 16)
        assert not board.stats.remote
        return "wrong proof"

    assert board.take(1, max_wait_s=0, validate=validate) == (False, None)
    assert seen == [(1, 7, "first")]
    _check_mixed_tail(board, "send failed" if retired else "wrong proof")
