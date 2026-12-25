"""Delivery cancellation and refusal boundaries, driven synchronously with inert values."""
from __future__ import annotations

import pytest

from dgx_monarch import vae_decode_remote as remote
from dgx_monarch import vae_decode_schedule as schedule
from test_vae_decode_delivery import _board, _Interrupted
from test_vae_decode_delivery import turns as turns


def _candidate(turns):
    board = _board(turns, 2)
    assert board.claim(7) == 1
    board.deliver(1, 7, "candidate")
    assert board.take(0, max_wait_s=0) == (False, None)
    return board


def _assert_abandoned(board):
    assert board.reserved_bytes == 0 and not board.stats.remote
    assert (board.stats.local, board.stats.fallback) == (1, 0)
    assert not board.stats.failures
    board.deliver(1, 7, "late")
    board.close()
    assert board.closed and board.reserved_bytes == 0 and not board.stats.remote


# Proposed validation callback. No new symbol needed for collection.
def test_close_during_validation_cannot_commit_or_fall_back(turns):
    board = _candidate(turns)
    seen = []

    def validate(unit, rank, value):
        assert not turns.held
        seen.append((unit, rank, value))
        board.close()
        assert board.reserved_bytes == 4
        board.deliver(unit, rank, "late")

    with pytest.raises(RuntimeError, match="board closed"):
        board.take(1, max_wait_s=0, validate=validate)
    assert seen == [(1, 7, "candidate")]
    _assert_abandoned(board)


def test_interrupt_becoming_visible_during_validation_prevents_credit(turns):
    board = _candidate(turns)
    checked = []

    def validate(unit, rank, value):
        checked.append((unit, rank, value))

    def interrupt():
        assert not turns.held
        if checked:
            assert board.reserved_bytes == 4 and not board.stats.remote
            raise _Interrupted("cancel before commit")

    with pytest.raises(_Interrupted, match="cancel before commit"):
        board.take(1, max_wait_s=0, validate=validate, check_interrupt=interrupt)
    assert checked == [(1, 7, "candidate")]
    _assert_abandoned(board)


@pytest.mark.parametrize("close", [False, True])
def test_validation_failure_releases_without_relying_on_later_close(turns, close):
    board = _candidate(turns)

    def validate(unit, rank, value):
        assert (unit, rank, value) == (1, 7, "candidate")
        assert not turns.held and board.reserved_bytes == 4
        if close:
            board.close()
        raise _Interrupted("validation stopped")

    with pytest.raises(_Interrupted, match="validation stopped"):
        board.take(1, max_wait_s=0, validate=validate)
    _assert_abandoned(board)


def test_close_from_interrupt_check_is_seen_before_commit(turns):
    board = _candidate(turns)
    seen = []

    def validate(unit, rank, value):
        seen.append((unit, rank, value))

    def interrupt():
        if seen:
            board.close()

    with pytest.raises(RuntimeError, match="board closed"):
        board.take(1, max_wait_s=0, validate=validate, check_interrupt=interrupt)
    assert seen == [(1, 7, "candidate")]
    _assert_abandoned(board)


# Existing interface. No tensor validation, Worker, transport or loader.
@pytest.mark.parametrize("stop", ["send", "accept", "unwrap", "retire"])
def test_callbacks_stop_at_close_or_retirement(turns, stop):
    board = _board(turns, 3)
    events = []

    def send(rank, unit):
        events.append(("send", unit))
        if stop == "send":
            board.close()
        return unit

    def receive(unit, timeout):
        events.append(("wait", unit))
        if stop == "retire":
            board.fail(7, "retired during wait")
        return unit

    def accept(value, unit):
        events.append(("accept", unit))
        if stop == "accept":
            board.close()

    def unwrap(value):
        events.append(("unwrap", value))
        board.close()
        return value

    schedule.pump(board, 7, send, receive, first_timeout_s=0, unit_timeout_s=0,
                  accept=accept, unwrap=unwrap)
    order = [("send", 2), ("send", 1), ("wait", 2), ("accept", 2), ("unwrap", 2)]
    assert events == order[:{"send": 1, "retire": 3, "accept": 4, "unwrap": 5}[stop]]
    board.deliver(2, 7, "late")
    assert board.reserved_bytes == 0 and not board.stats.remote
    if stop == "retire":
        assert board.stats.failures == [schedule.RankFailure(7, "retired during wait")]
        assert board.take(2, max_wait_s=0) == (False, None)
        assert (board.stats.local, board.stats.fallback) == (1, 1)
    else:
        assert board.closed and not board.stats.failures
        assert board.stats.local == board.stats.fallback == 0


def test_late_pump_exception_never_formats_a_discarded_reply(turns):
    board = _board(turns, 2)
    effects = []

    class LateError(Exception):
        def __str__(self):
            effects.append("formatted")
            return "too late"

    def receive(handle, timeout):
        board.close()
        raise LateError

    schedule.pump(board, 7, lambda rank, unit: unit, receive, first_timeout_s=0, unit_timeout_s=0)
    assert board.closed and not effects and not board.stats.failures
    assert board.reserved_bytes == 0 and not board.stats.remote


@pytest.mark.parametrize("kind", ["decline", "matching", "wrong census", "invalid flag"])
def test_only_verified_plain_declines_preserve_a_delivered_sibling(turns, kind):
    board = _board(turns, 3)
    assert board.claim(7) == 2
    board.deliver(2, 7, "earlier")
    address = {"rank": 7, "world": 8, "context": "a" * 32}
    reply = dict(schema=2, **address, unit=1, host="peer", ok=False, reason="no room")
    if kind == "matching":
        reply["census"] = "expected"
    elif kind == "wrong census":
        reply["census"] = "different"
    elif kind == "invalid flag":
        reply["ok"] = 0
    told = []

    def report(why):
        told.append((why, turns.held, board.reserved_bytes))
        raise RuntimeError("notification failed")

    accept = remote.acceptor(None, lambda _: (), census="expected", differs=report, **address)
    schedule.pump(board, 7, lambda rank, unit: unit, lambda handle, timeout: reply,
                  first_timeout_s=0, unit_timeout_s=0, accept=accept)
    assert board.take(0, max_wait_s=0) == (False, None)
    assert board.take(1, max_wait_s=0) == (False, None)
    if kind == "wrong census":
        cause = "rank 7 on peer cannot decode with this driver's VAE code: no room"
        assert told == [(cause, False, 0)]
    elif kind == "invalid flag":
        cause = "rank 7 on peer returned an invalid success flag"
        assert not told
    else:
        cause = "rank 7 on peer declined: no room"
        assert not told
    assert board.stats.failures == [schedule.RankFailure(7, cause)]
    board.deliver(1, 7, "late")
    if kind in ("decline", "matching"):
        assert board.take(2, max_wait_s=0) == (True, "earlier")
        assert board.stats.remote == {7: 1} and board.stats.fallback == 1
    else:
        assert board.take(2, max_wait_s=0) == (False, None)
        assert not board.stats.remote and board.stats.fallback == 2
    assert board.reserved_bytes == 0


def _validation_board(turns):
    board = _board(turns, 6)
    assert [board.claim(rank) for rank in (7, 8, 7, 7, 7)] == [5, 4, 3, 2, 1]
    for unit, rank in ((1, 7), (2, 7), (4, 8), (5, 7)):
        board.deliver(unit, rank, unit)
    assert board.take(0, max_wait_s=0) == (False, None)
    assert board.take(1, max_wait_s=0, validate=lambda *_: None) == (True, 1)
    assert board.reserved_bytes == 16 and board.stats.peak_bytes == 20
    return board


@pytest.mark.parametrize("retired", [False, True])
@pytest.mark.parametrize("stop", ["interrupt", "close", "both"])
def test_rejection_survives_the_interrupt_boundary(turns, retired, stop):
    board = _validation_board(turns)
    events = []

    def validate(unit, rank, value):
        assert not turns.held
        events.append((unit, rank, value, board.reserved_bytes))
        if retired:
            board.fail(7, "earlier send failed")
            assert board.reserved_bytes == 12
        return "candidate contradicted the proof"

    def interrupt():
        assert not turns.held
        events.append((board.reserved_bytes, list(board.stats.failures)))
        board.fail(7, "later transport failure")
        if stop != "interrupt":
            board.close()
            events.append(board.reserved_bytes)
        if stop != "close":
            raise _Interrupted("prompt stopped")

    if stop == "close":
        with pytest.raises(RuntimeError, match="board closed"):
            board.take(2, max_wait_s=0, validate=validate, check_interrupt=interrupt)
    else:
        with pytest.raises(_Interrupted, match="prompt stopped"):
            board.take(2, max_wait_s=0, validate=validate, check_interrupt=interrupt)

    after_callback = board.reserved_bytes
    cause = "earlier send failed" if retired else "candidate contradicted the proof"
    failures = [schedule.RankFailure(7, cause)]
    assert board.stats.remote == {7: 1}
    assert (board.stats.local, board.stats.fallback) == (1, 0)
    board.deliver(2, 7, "late")
    board.deliver(3, 7, "late")
    board.reject(1, "already committed")
    if stop == "interrupt":
        # A caller that catches cancellation can still drain the other owner.
        with pytest.raises(RuntimeError, match="already been taken"):
            board.take(2, max_wait_s=0)
        assert board.take(3, max_wait_s=0) == (False, None)
        assert board.take(4, max_wait_s=0) == (True, 4)
        assert board.take(5, max_wait_s=0) == (False, None)
        assert board.stats.remote == {7: 1, 8: 1}
        assert (board.stats.local, board.stats.fallback) == (3, 2)
    else:
        assert board.closed
        with pytest.raises(RuntimeError, match="board closed"):
            board.take(4, max_wait_s=0)
    assert events[:2] == [(2, 7, 2, 16), (8, failures)]
    assert events[2:] == ([] if stop == "interrupt" else [4])
    assert after_callback == (4 if stop == "interrupt" else 0)
    assert board.stats.failures == failures
    assert board.reserved_bytes == 0
    board.close()
    assert board.reserved_bytes == 0 and board.stats.remote[7] == 1


def test_rejected_owner_cannot_claim_during_the_interrupt_check(turns):
    board = schedule.UnitBoard(6, unit_bytes=[4] * 6, budget_bytes=8)
    board._cond = turns
    assert board.claim(7) == 2
    board.deliver(2, 7, "candidate")
    for unit in (0, 1):
        assert board.take(unit, max_wait_s=0) == (False, None)
    claims = []

    def interrupt():
        assert not turns.held and board.reserved_bytes == 4
        claims.extend((board.claim(7), board.claim(8)))

    assert board.take(2, max_wait_s=0, validate=lambda *_: "invalid unit",
                      check_interrupt=interrupt) == (False, None)
    assert claims == [None, 5]
    assert board.stats.failures == [schedule.RankFailure(7, "invalid unit")]
    assert board.reserved_bytes == 4 and board.stats.peak_bytes == 8
    assert (board.stats.local, board.stats.fallback) == (3, 1)
    board.deliver(5, 8, "healthy")
    assert board.take(5, max_wait_s=0) == (True, "healthy")
    assert board.reserved_bytes == 0


def test_raising_validator_does_not_invent_a_returned_rejection(turns):
    board = _validation_board(turns)

    def validate(unit, rank, value):
        assert not turns.held and (unit, rank, value) == (2, 7, 2)
        raise _Interrupted("no verdict")

    with pytest.raises(_Interrupted, match="no verdict"):
        board.take(2, max_wait_s=0, validate=validate)
    assert board.reserved_bytes == 12 and not board.stats.failures
    board.deliver(3, 7, 3)
    for unit in (3, 4, 5):
        assert board.take(unit, max_wait_s=0) == (True, unit)
    assert board.stats.remote == {7: 3, 8: 1}
    assert (board.stats.local, board.stats.fallback, board.reserved_bytes) == (1, 0, 0)
