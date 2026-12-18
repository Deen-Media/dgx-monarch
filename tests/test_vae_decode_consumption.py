"""Observe the handoff to the real replay using only inert metadata and scripted callbacks."""
from __future__ import annotations

import pytest

from dgx_monarch import vae_decode_remote as remote
from dgx_monarch import vae_decode_schedule as schedule
from test_vae_decode_delivery import _board, _Interrupted, _replay, _result, _View
from test_vae_decode_delivery import turns as turns


@pytest.mark.parametrize("change", ["unchanged", "dtype", "channels"])
@pytest.mark.parametrize("cancel", [False, True])
def test_the_replay_cannot_consume_a_reply_changed_during_the_final_poll(turns, change, cancel):
    board = _board(turns, 4)
    assert [board.claim(rank) for rank in (8, 7, 7)] == [3, 2, 1]
    earlier, candidate, other = (_result(i) for i in (1, 2, 3))
    board.deliver(1, 7, earlier)
    board.deliver(2, 7, candidate)
    board.deliver(3, 8, other)
    reference, recovery = _result(0), _result(2)
    calls, observations = [], []
    active = False

    def local(view):
        assert not turns.held
        calls.append(view.offset)
        return {0: reference, 2: recovery}[view.offset]

    def poll():
        assert not turns.held
        if not active:
            return
        observations.append((candidate.dtype, candidate.shape, board.reserved_bytes, dict(board.stats.remote)))
        if change == "dtype":
            candidate.dtype = "different"
        elif change == "channels":
            candidate.shape = (1, 4, 1)
        if cancel:
            raise _Interrupted("cancel at handoff")

    replay = _replay(board, 4, local, interrupt=poll)
    assert replay(_View(0)) is reference
    assert replay(_View(1)) is earlier
    assert board.stats.peak_bytes == 12 and board.reserved_bytes == 8
    active = True
    if cancel:
        with pytest.raises(_Interrupted, match="cancel at handoff"):
            replay(_View(2))
    else:
        consumed = replay(_View(2))
    active = False
    assert observations and observations[0][:2] == ("reference", (1, 3, 1))
    assert all(item[2:] == (8, {7: 1}) for item in observations)
    assert board.reserved_bytes == 4
    if cancel:
        assert calls == [0] and board.stats.remote == {7: 1}
        assert (board.stats.local, board.stats.fallback) == (1, 0)
        board.close()
        assert board.reserved_bytes == 0
        return

    assert replay(_View(3)) is other
    assert board.reserved_bytes == 0
    assert (consumed.dtype, consumed.shape) == (reference.dtype, reference.shape)
    if change == "unchanged":
        assert consumed is candidate and calls == [0]
        assert board.stats.remote == {7: 2, 8: 1} and not board.stats.failures
        assert (board.stats.local, board.stats.fallback) == (1, 0)
    else:
        assert consumed is recovery and calls == [0, 2]
        assert board.stats.remote == {7: 1, 8: 1}
        assert (board.stats.local, board.stats.fallback) == (2, 1)
        assert [failure.rank for failure in board.stats.failures] == [7]


@pytest.mark.parametrize("stale", [False, True])
def test_only_a_current_decline_preserves_the_buffered_reply_at_replay(turns, stale):
    board = _board(turns, 3)
    assert board.claim(7) == 2
    buffered = _result(2)
    board.deliver(2, 7, buffered)
    address = {"rank": 7, "world": 8, "context": "a" * 32}
    reply = dict(schema=2, **address, host="peer", unit=1, ok=False, reason="no room")
    if stale:
        reply["context"] = "b" * 32
    sent, shapes, unwrapped, calls = [], [], [], []

    def send(rank, unit):
        sent.append((rank, unit))
        return reply

    def expected_shape(unit):
        shapes.append(unit)
        return (1, 3, 1)

    accept = remote.acceptor(None, expected_shape, census="expected", **address)
    schedule.pump(board, 7, send, lambda value, timeout: value, accept=accept, unwrap=unwrapped.append,
                  first_timeout_s=0, unit_timeout_s=0)
    assert sent == [(7, 1)] and not shapes and not unwrapped
    cause = "the reply belongs to another decode" if stale else "rank 7 on peer declined: no room"
    assert board.stats.failures == [schedule.RankFailure(7, cause)]
    assert board.reserved_bytes == (0 if stale else 4)
    assert board.claim(7) is None
    board.deliver(1, 7, _result(1))
    board.fail(7, "later failure")
    local_results = [_result(unit) for unit in range(3)]

    def local(view):
        assert not turns.held
        calls.append(view.offset)
        return local_results[view.offset]

    replay = _replay(board, 3, local)
    assert replay(_View(0)) is local_results[0]
    assert replay(_View(1)) is local_results[1]
    assert replay(_View(2)) is (local_results[2] if stale else buffered)
    assert calls == ([0, 1, 2] if stale else [0, 1])
    assert board.stats.remote == ({} if stale else {7: 1})
    assert (board.stats.local, board.stats.fallback) == ((3, 2) if stale else (2, 1))
    assert board.stats.failures == [schedule.RankFailure(7, cause)]
    assert board.reserved_bytes == 0 and board.stats.peak_bytes == 8


@pytest.mark.parametrize("change", ["unchanged", "dtype", "channels", "batch", "spatial"])
@pytest.mark.parametrize("retired", [False, True])
def test_poll_changes_retire_the_owner_and_discard_only_its_uncommitted_siblings(turns, retired, change):
    board = _board(turns, 6)
    assert [board.claim(rank) for rank in (7, 8, 7, 7, 7)] == [5, 4, 3, 2, 1]
    replies = [_result(i) for i in range(6)]
    local_results = [_result(i) for i in range(6)]
    # The expected extent of this unit differs from the local reference.
    candidate = replies[2]
    candidate.shape = local_results[2].shape = (1, 3, 2)
    for unit, rank in ((1, 7), (2, 7), (4, 8), (5, 7)):
        board.deliver(unit, rank, replies[unit])
    calls, polls = [], []
    active = False

    def local(view):
        assert not turns.held
        calls.append(view.offset)
        return local_results[view.offset]

    def poll():
        assert not turns.held
        if not active:
            return
        polls.append((board.reserved_bytes, dict(board.stats.remote)))
        if retired:
            board.fail(7, "earlier send failed")
            assert board.reserved_bytes == 12
        if change == "dtype":
            candidate.dtype = "different"
        elif change == "channels":
            candidate.shape = (1, 4, 2)
        elif change == "batch":
            candidate.shape = (2, 3, 2)
        elif change == "spatial":
            candidate.shape = (1, 3, 1)

    replay = _replay(board, 6, local, interrupt=poll)
    assert replay(_View(0)) is local_results[0]
    assert replay(_View(1)) is replies[1]
    assert board.stats.peak_bytes == 20 and board.reserved_bytes == 16
    active = True
    consumed = replay(_View(2))
    active = False
    assert polls == [(16, {7: 1})]
    changed = change != "unchanged"
    after_poll = board.reserved_bytes, dict(board.stats.remote)

    # Only a still-active owner may finish 3. A prior ordinary failure
    # drops that outstanding claim but leaves the buffered 5 eligible.
    board.deliver(3, 7, replies[3])
    pending = replay(_View(3))
    assert replay(_View(4)) is replies[4]
    buffered = replay(_View(5))
    assert board.reserved_bytes == 0
    if changed:
        assert (consumed is candidate, pending is replies[3], buffered is replies[5]) == (False, False, False)
        assert consumed is local_results[2] and pending is local_results[3] and buffered is local_results[5]
        assert after_poll == (4, {7: 1})
        assert calls == [0, 2, 3, 5] and board.stats.remote == {7: 1, 8: 1}
    else:
        assert consumed is candidate and buffered is replies[5]
        assert pending is (local_results[3] if retired else replies[3])
        assert after_poll == (8 if retired else 12, {7: 2})
        assert calls == ([0, 3] if retired else [0])
        assert board.stats.remote == {7: 3 if retired else 4, 8: 1}
    assert (consumed.dtype, consumed.shape) == ("reference", (1, 3, 2))
    assert (board.stats.local, board.stats.fallback) == (len(calls), len(calls) - 1)
    if retired or changed:
        assert [failure.rank for failure in board.stats.failures] == [7]
        first = board.stats.failures[0].cause
        assert first
        if retired:
            assert first == "earlier send failed"
        board.fail(7, "later failure")
        assert board.stats.failures == [schedule.RankFailure(7, first)]
    else:
        assert not board.stats.failures


@pytest.mark.parametrize("close", [False, True])
def test_final_metadata_read_failure_or_close_cannot_commit_or_replay(turns, close):
    board = _board(turns, 3)
    assert [board.claim(7), board.claim(7)] == [2, 1]
    active = False
    calls, reads = [], []

    class Reply:
        dtype = "reference"

        @property
        def shape(self):
            assert not turns.held
            if active:
                reads.append(board.reserved_bytes)
                raise RuntimeError("metadata unavailable")
            return (1, 3, 1)

    def poll():
        nonlocal active
        assert not turns.held
        assert board.reserved_bytes == 8
        active = True
        if close:
            board.close()
            assert board.reserved_bytes == 4

    def local(view):
        calls.append(view.offset)
        return _result(view.offset)

    board.deliver(1, 7, Reply())
    board.deliver(2, 7, _result(2))
    replay = _replay(board, 3, local, interrupt=poll)
    replay(_View(0))
    with pytest.raises(RuntimeError, match="board closed" if close else "metadata unavailable"):
        replay(_View(1))
    assert active and reads == ([] if close else [8])
    assert calls == [0] and not board.stats.remote and not board.stats.failures
    assert (board.stats.local, board.stats.fallback) == (1, 0)
    assert board.reserved_bytes == (0 if close else 4)
    if not close:
        with pytest.raises(RuntimeError, match="already been taken"):
            board.take(1, max_wait_s=0)
    board.close()
    assert board.reserved_bytes == 0
