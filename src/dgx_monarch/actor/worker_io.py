"""The Worker's I/O thread: slow lock-free reads, off the actor's event loop.

torchmonarch runs a ``@concurrent_endpoint`` body as a task on the actor's
event loop, and the body runs there until its first ``await``; a plain
``@endpoint`` holds the loop until it returns. ``cancel_sample``,
``renew_client_lease`` and ``ack_latent_handoff`` run on that same loop. So a
read that blocks inside an endpoint body (a checkpoint header or the family
memo on slow storage, ``nvidia-smi`` under its 3 s timeout, the source-tree
hash of the first ``status``) would hold cancel, the lease heartbeat and the
RDMA acknowledgement behind it.

``artifact_identity``, ``capacity_quote`` and ``status`` therefore hand their
bodies to this thread and await them. It is one thread per actor, so those
three still run one at a time among themselves, as they did on the loop, and
the caches they share see no new concurrency; beside the GPU thread they run
as before. The thread is made at first use, so an actor that never answers
one of them makes none.

A read stuck on dead storage holds this thread. Each endpoint therefore waits
a stated limit (``Limit``), below the driver's own wait for that call, and
then answers ``IoThreadStalled``: the answer is unknown, never a guessed
value. A read still queued when its caller stops waiting is skipped, never run
late, and a read asked while the thread is held past the limit of the read in
hand answers at once. The thread is a daemon, so the actor's exit never waits
on a stuck read (a ``ThreadPoolExecutor`` thread is joined at exit).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import queue
import threading
import time
from typing import Any, NamedTuple

_ATTR = "_io_exec"


class Limit(NamedTuple):
    """What an endpoint reads, in the words its stall names, and how long its caller waits."""

    what: str
    seconds: float


# Each below the driver's own wait for that call, so the driver reads the typed answer.
STATUS = Limit("status", 8.0)  # nodes/pending_load_relief.py waits 10 s for status
QUOTE = Limit("the capacity quote", 25.0)  # capacity_agreement.CAPACITY_QUOTE_DEADLINE_S is 30 s
IDENTITY = Limit("the artifact identity", 110.0)  # mesh_rpc waits 120 s for artifact_identity


class IoThreadStalled(TimeoutError):
    """Typed: this actor's I/O thread did not answer within the stated limit, so the answer is unknown."""


class _IoThread:
    """One daemon thread and its queue of reads, in order."""

    def __init__(self) -> None:
        self._reads: queue.SimpleQueue = queue.SimpleQueue()
        self.in_hand: tuple[Limit, float] | None = None  # the read running and its monotonic start
        threading.Thread(target=self._run, name="dgxm-io", daemon=True).start()

    def submit(self, fn: Any, limit: Limit) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._reads.put((future, fn, limit))
        return future

    def held(self) -> tuple[str, float, bool]:
        """The read in hand, how long it has run, and whether that is past its own limit."""
        in_hand = self.in_hand
        if in_hand is None:
            return "", 0.0, False
        limit, started = in_hand
        ran = time.monotonic() - started
        return limit.what, ran, ran > limit.seconds

    def _run(self) -> None:
        while True:
            future, fn, limit = self._reads.get()
            if not future.set_running_or_notify_cancel():
                continue  # its caller stopped waiting: skipped, never run late
            self.in_hand = (limit, time.monotonic())
            try:
                result = fn()
            except BaseException as exc:  # the caller re-raises it; this thread serves the next read
                future.set_exception(exc)
            else:
                future.set_result(result)
            finally:
                self.in_hand = None


def executor(worker: Any) -> _IoThread:
    """This actor's I/O thread, made at first use (only the loop thread calls this)."""
    io = getattr(worker, _ATTR, None)
    if io is None:
        io = _IoThread()
        setattr(worker, _ATTR, io)
    return io


def _stalled(limit: Limit, io: _IoThread, waited: float | None) -> IoThreadStalled:
    """The typed answer; ``waited`` None when the thread was already held past its limit."""
    what, ran, _past = io.held()
    held = f"; {what} has held it for {ran:.1f} s" if what else ""
    within = f" within {waited:g} s" if waited is not None else ""
    return IoThreadStalled(
        f"this Worker's I/O thread did not answer {limit.what}{within}{held}. A read is stuck "
        "there, as a checkpoint on slow or dead storage or a hung nvidia-smi does, so the answer "
        "is unknown. Check the storage this Worker reads models from; the Worker answers again "
        "once the read returns.")


async def off_loop(worker: Any, fn: Any, *args: Any, limit: Limit) -> Any:
    """Run ``fn(*args)`` on the I/O thread, in this actor's context, and await it up to ``limit``.

    run_in_executor does not copy contextvars; the copy is the one
    asyncio.to_thread makes, as ``GPUWorker._on_gpu`` does for the GPU thread.
    """
    io = executor(worker)
    if io.held()[2]:
        raise _stalled(limit, io, None)
    ctx = contextvars.copy_context()
    future = io.submit(functools.partial(ctx.run, fn, *args), limit)
    try:
        return await asyncio.wait_for(asyncio.wrap_future(future), limit.seconds)
    except TimeoutError:
        future.cancel()  # a read still queued is skipped; one running finishes unread
        raise _stalled(limit, io, limit.seconds) from None
