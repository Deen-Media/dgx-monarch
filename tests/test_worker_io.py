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


def test_a_read_queued_behind_a_stuck_one_answers_typed_after_its_limit_and_never_runs_late():
    worker = SimpleNamespace()
    release = threading.Event()
    ran: list[str] = []

    def stuck():
        release.wait(timeout=20)
        ran.append("stuck")
        return "late but true"

    def queued():
        ran.append("queued")
        return "never read"

    async def exercise():
        first = asyncio.create_task(worker_io.off_loop(worker, stuck, limit=Limit("the stuck read", 10.0)))
        await asyncio.sleep(0.1)  # the stuck read is in hand, inside its own limit
        started = time.monotonic()
        with pytest.raises(IoThreadStalled) as raised:
            await worker_io.off_loop(worker, queued, limit=Limit("status", 0.3))
        waited = time.monotonic() - started
        release.set()
        return raised.value, waited, await first

    stalled, waited, first = asyncio.run(exercise())
    assert 0.25 <= waited < 2.0, waited
    text = str(stalled)
    assert "did not answer status within 0.3 s" in text and "the stuck read has held it for" in text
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
