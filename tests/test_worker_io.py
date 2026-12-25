"""The Worker's I/O thread under a stuck read (actor/worker_io.py).

A read stuck on dead storage holds the one I/O thread. A read queued behind it
answers typed after its stated limit, unknown and never a guessed value, and
never runs late; a read asked while the thread is held past the limit of the
read in hand answers at once; and the process's exit never waits on the stuck
read.
"""
from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.actor import worker_io
from dgx_monarch.actor.worker_io import IoThreadStalled, Limit

SRC = Path(__file__).resolve().parents[1] / "src"


def test_a_read_queued_behind_a_stuck_one_answers_typed_after_its_limit_and_never_runs_late(monkeypatch):
    worker = SimpleNamespace()
    entered = threading.Event()
    release = threading.Event()
    ran: list[str] = []
    clock = [100.0]
    seen_timeouts: list[float] = []
    real_wait_for = asyncio.wait_for

    monkeypatch.setattr(worker_io, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    async def controlled_wait_for(awaitable, timeout):
        seen_timeouts.append(timeout)
        if timeout == 0.3:
            assert not awaitable.done()
            clock[0] += 0.3
            raise TimeoutError
        return await real_wait_for(awaitable, timeout)

    monkeypatch.setattr(worker_io.asyncio, "wait_for", controlled_wait_for)

    def stuck():
        entered.set()
        release.wait(timeout=20)
        ran.append("stuck")
        return "late but true"

    def queued():
        ran.append("queued")
        return "never read"

    async def exercise():
        first = asyncio.create_task(worker_io.off_loop(worker, stuck, limit=Limit("the stuck read", 10.0)))
        try:
            assert await asyncio.to_thread(entered.wait, 5.0), "the stuck read never entered the I/O thread"
            with pytest.raises(IoThreadStalled) as raised:
                await worker_io.off_loop(worker, queued, limit=Limit("status", 0.3))
        finally:
            release.set()
        return raised.value, await first

    try:
        stalled, first = asyncio.run(exercise())
    finally:
        release.set()
    assert seen_timeouts == [10.0, 0.3]
    text = str(stalled)
    assert "did not answer status within 0.3 s" in text and "the stuck read has held it for 0.3 s" in text
    assert "the answer is unknown" in text
    assert first == "late but true"  # the stuck read itself still answers once it returns
    # The thread serves again, and the read whose caller stopped waiting never ran.
    assert asyncio.run(worker_io.off_loop(worker, lambda: "next", limit=Limit("next", 2.0))) == "next"
    assert ran == ["stuck"]


def test_a_read_asked_while_the_thread_is_held_past_its_limit_answers_at_once():
    worker = SimpleNamespace()
    release = threading.Event()

    async def exercise():
        with pytest.raises(IoThreadStalled):
            await worker_io.off_loop(worker, lambda: release.wait(timeout=20),
                                     limit=Limit("the capacity quote", 0.2))
        started = time.monotonic()
        with pytest.raises(IoThreadStalled) as raised:
            await worker_io.off_loop(worker, lambda: "unread", limit=Limit("status", 5.0))
        return raised.value, time.monotonic() - started

    try:
        stalled, waited = asyncio.run(exercise())
    finally:
        release.set()
    assert waited < 0.5, waited
    text = str(stalled)
    assert text.startswith("this Worker's I/O thread did not answer status; the capacity quote has held it for")


def test_the_stall_mark_clears_when_the_stuck_read_returns():
    """The read a caller gave up on returns: the thread serves the next read as before."""
    worker = SimpleNamespace()
    release = threading.Event()

    async def exercise():
        with pytest.raises(IoThreadStalled):
            await worker_io.off_loop(worker, lambda: release.wait(timeout=20), limit=Limit("the quote", 0.2))
        release.set()
        # Taken after the stuck read in queue order, so done means that read has returned.
        behind, _token = worker_io.executor(worker).submit(lambda: "behind", Limit("behind", 5.0))
        assert behind.result(timeout=10) == "behind"
        return await worker_io.off_loop(worker, lambda: "answered", limit=Limit("status", 5.0))

    assert asyncio.run(exercise()) == "answered"


def test_every_answer_a_stuck_read_holds_up_names_that_one_read():
    """The driver counts a stuck read once however many calls met it, so its identity must hold
    from call to call, and must differ for a later read and for another Worker's."""
    def hold(worker, release):
        """Put one read on the I/O thread and return once that thread is in it, however late it starts."""
        entered = threading.Event()
        worker_io.executor(worker).submit(lambda: entered.set() or release.wait(timeout=20),
                                          Limit("the stuck read", 30.0))
        assert entered.wait(timeout=10)

    def stall(worker):
        with pytest.raises(IoThreadStalled) as raised:
            asyncio.run(worker_io.off_loop(worker, lambda: "unread", limit=Limit("the quote", 0.1)))
        return raised.value

    worker, other = SimpleNamespace(), SimpleNamespace()
    first, later, elsewhere = (threading.Event() for _ in range(3))
    try:
        hold(worker, first)
        reads = [stall(worker).read for _ in range(3)]
        assert reads[0] and len(set(reads)) == 1
        first.set()
        behind, _token = worker_io.executor(worker).submit(lambda: "behind", Limit("behind", 5.0))
        assert behind.result(timeout=10) == "behind"
        hold(worker, later)
        hold(other, elsewhere)
        assert len({reads[0], stall(worker).read, stall(other).read}) == 3
    finally:
        for release in (first, later, elsewhere):
            release.set()


def test_a_stall_with_no_read_known_stuck_names_none():
    assert worker_io._stalled(Limit("status", 1.0), worker_io._IoThread(), 1.0).reads == ()
    for report in ({}, {"read": None}, {"read": 7}):
        assert worker_io.stuck_read(report) == ""


def test_a_read_that_raises_a_timeout_of_its_own_is_never_reported_as_a_stall():
    def own():
        raise TimeoutError("the read's own timeout")

    with pytest.raises(TimeoutError, match="the read's own timeout") as raised:
        asyncio.run(worker_io.off_loop(SimpleNamespace(), own, limit=Limit("status", 5.0)))
    assert not isinstance(raised.value, IoThreadStalled)


def test_a_stalled_quote_is_a_rank_that_could_not_answer_and_the_driver_refuses(monkeypatch):
    """A no-claim row would admit the load beside a stuck box; a rank that cannot answer refuses class C."""
    from dgx_monarch import capacity_agreement
    from dgx_monarch.actor import worker_capacity

    release = threading.Event()
    monkeypatch.setattr(worker_capacity, "quote", lambda worker, request: release.wait(timeout=20) or {})
    monkeypatch.setattr(worker_io, "QUOTE", Limit("the capacity quote", 0.2))
    request = {"specs": [{"unet_name": "model.safetensors", "slot": "cond"}]}
    try:
        replies = [asyncio.run(worker_capacity.quote_off_loop(
            SimpleNamespace(rank=rank, world=2, _setup_key=object()), request)) for rank in (0, 1)]
    finally:
        release.set()
    answers = [capacity_agreement._answer_from(rank, reply, 0.2) for rank, reply in enumerate(replies)]
    with pytest.raises(capacity_agreement.FleetQuoteUnavailableError) as raised:
        capacity_agreement.decide(answers, 2, unet_name="model.safetensors")
    assert "could not price the load: the capacity quote has held its I/O thread" in str(raised.value)


_EXIT_CHILD = r'''
import asyncio, importlib.util, sys, threading, types
spec = importlib.util.spec_from_file_location("worker_io", sys.argv[1])
worker_io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker_io)
never = threading.Event()
try:
    asyncio.run(worker_io.off_loop(types.SimpleNamespace(), never.wait,
                                   limit=worker_io.Limit("status", 0.2)))
except worker_io.IoThreadStalled:
    print("stalled", flush=True)
'''


def test_the_process_exit_never_waits_on_a_stuck_read(tmp_path):
    """A pool thread is joined at interpreter exit, so a stuck read would hold the actor's exit for ever."""
    child = tmp_path / "exit_child.py"
    child.write_text(_EXIT_CHILD)
    started = time.monotonic()
    done = subprocess.run([sys.executable, str(child), str(SRC / "dgx_monarch" / "actor" / "worker_io.py")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "stalled"
    assert time.monotonic() - started < 30.0
