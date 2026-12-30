"""The Worker's I/O thread: slow lock-free reads, off the actor's event loop.

torchmonarch runs a ``@concurrent_endpoint`` body as a task on the actor's
event loop, and the body runs there until its first ``await``; a plain
``@endpoint`` holds the loop until it returns. ``cancel_sample``,
``renew_client_lease`` and ``ack_latent_handoff`` run on that same loop. So a
read that blocks inside an endpoint body (a checkpoint header or the family
memo on slow storage, ``nvidia-smi`` under its 3 s timeout, the source-tree
hash of the first ``status``) would hold cancel, the lease heartbeat and the
RDMA acknowledgement behind it.

``artifact_identity``, ``capacity_quote``, ``dual_bake_prequote`` and
``status`` therefore hand their bodies to this thread and await them. It is
one thread per actor, so they still run one at a time among themselves, as
they did on the loop, and the caches they share see no new concurrency; beside
the GPU thread they run as before. The thread is made at first use, so an
actor that never answers one of them makes none.

A read stuck on dead storage holds this thread. Each endpoint therefore waits
a stated limit (``Limit``) and then answers ``IoThreadStalled``: the answer is
unknown, never a guessed value. The limit lies below the driver's own wait for
that call, with two exceptions. The loader preflight's capacity question stops
after 10 s (nodes/old_model_clear.py) and takes silence for no answer. A render
with two models waits for ``artifact_identity`` only what is left of the 30 s
its preflight has in all (dual_bake_wait.py), and then refuses. A read
still queued when its caller stops waiting is skipped, never run late. A caller
that stops waiting marks the thread stalled by the read in hand
(its own, or one queued before it), and every read asked while that mark
stands, or while the read in hand has run past its own limit, answers at once;
the mark clears when that read returns. A read that raises a TimeoutError of
its own passes it through, never reported as a stall. The thread is a daemon, so
the actor's exit never waits on a stuck read (a ``ThreadPoolExecutor`` thread
is joined at exit).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import itertools
import queue
import threading
import time
import uuid
from typing import Any, NamedTuple

_ATTR = "_io_exec"


class Limit(NamedTuple):
    """What an endpoint reads, in the words its stall names, and how long its caller waits."""

    what: str
    seconds: float


# Each below the driver's wait for that call, so the driver reads the typed answer (two exceptions, above).
STATUS = Limit("status", 8.0)  # nodes/pending_load_relief.py waits 10 s for status
QUOTE = Limit("the capacity quote", 25.0)  # capacity_agreement.CAPACITY_QUOTE_DEADLINE_S is 30 s
IDENTITY = Limit("the artifact identity", 110.0)  # mesh_rpc waits 120 s for artifact_identity


class IoThreadStalled(TimeoutError):
    """Typed: this actor's I/O thread did not answer within the stated limit, so the answer is unknown.

    ``held_by`` names the read in hand when the caller gave up ("" when none
    was), and ``held_s`` how long it had run. ``read`` identifies that one read,
    so an identity check that meets it twice counts it once; it is "" when no
    read was known stuck.
    """

    def __init__(self, message: str, held_by: str = "", held_s: float = 0.0, read: str = "") -> None:
        super().__init__(message)
        self.held_by = held_by
        self.held_s = held_s
        self.read = read

    @property
    def reads(self) -> tuple[str, ...]:
        """The stuck read as an identity check asks for it, beside ``FleetQuoteStalledError.reads``."""
        return (self.read,) if self.read else ()


class _IoThread:
    """One daemon thread and its queue of reads, in order."""

    def __init__(self) -> None:
        self._reads: queue.SimpleQueue = queue.SimpleQueue()
        self._tokens = itertools.count()  # submission order: a read's token is its place in the queue
        self._name = uuid.uuid4().hex  # with a token, one read of this one process
        self._lock = threading.Lock()  # the read in hand and the stall mark change together
        self.in_hand: tuple[Limit, float, int] | None = None  # the read running, its start, its token
        self.stalled: int | None = None  # the token of a read in hand some caller stopped waiting for
        threading.Thread(target=self._run, name="dgxm-io", daemon=True).start()

    def submit(self, fn: Any, limit: Limit) -> tuple[concurrent.futures.Future, int]:
        future: concurrent.futures.Future = concurrent.futures.Future()
        token = next(self._tokens)
        self._reads.put((future, fn, limit, token))
        return future, token

    def held(self) -> tuple[str, float, str]:
        """The read in hand, how long it has run, and its identity when it is known stuck, else "".

        Known stuck: a caller stopped waiting for it (``mark_stalled``), or it
        has run past its own limit.
        """
        with self._lock:
            in_hand, stalled = self.in_hand, self.stalled
        if in_hand is None:
            return "", 0.0, ""
        limit, started, token = in_hand
        ran = time.monotonic() - started
        stuck = stalled == token or ran > limit.seconds
        return limit.what, ran, f"{self._name}:{token}" if stuck else ""

    def mark_stalled(self, waited_for: int) -> None:
        """A caller stopped waiting for read ``waited_for``: mark the read in hand stalled.

        Only a read submitted no later than the caller's own held it up; one the
        thread took after the caller's read was skipped is not marked.
        """
        with self._lock:
            if self.in_hand is not None and self.in_hand[2] <= waited_for:
                self.stalled = self.in_hand[2]

    def _run(self) -> None:
        while True:
            future, fn, limit, token = self._reads.get()
            if not future.set_running_or_notify_cancel():
                continue  # its caller stopped waiting: skipped, never run late
            with self._lock:
                self.in_hand = (limit, time.monotonic(), token)
            try:
                result = fn()
            except BaseException as exc:  # the caller re-raises it; this thread serves the next read
                future.set_exception(exc)
            else:
                future.set_result(result)
            finally:
                with self._lock:
                    self.in_hand = None
                    if self.stalled == token:
                        self.stalled = None  # the stuck read returned: the thread serves again


def executor(worker: Any) -> _IoThread:
    """This actor's I/O thread, made at first use (only the loop thread calls this)."""
    io = getattr(worker, _ATTR, None)
    if io is None:
        io = _IoThread()
        setattr(worker, _ATTR, io)
    return io


def _stalled(limit: Limit, io: _IoThread, waited: float | None) -> IoThreadStalled:
    """The typed answer; ``waited`` None when the thread was already held past its limit."""
    what, ran, read = io.held()
    held = f"; {what} has held it for {ran:.1f} s" if what else ""
    within = f" within {waited:g} s" if waited is not None else ""
    return IoThreadStalled(
        f"this Worker's I/O thread did not answer {limit.what}{within}{held}. A read is stuck "
        "there, as a checkpoint on slow or dead storage or a hung nvidia-smi does, so the answer "
        "is unknown. Check the storage this Worker reads models from; the Worker answers again "
        "once the read returns.", held_by=what, held_s=ran, read=read)


def stalled_words(stalled: dict) -> str:
    """The driver's words for a rank whose quote a stuck read held (``capacity_agreement._answer_from``)."""
    held_s = stalled.get("held_s")
    held = f" for {held_s:.0f} s" if isinstance(held_s, (int, float)) and not isinstance(held_s, bool) else ""
    return (f"could not price the load: {str(stalled.get('held_by') or 'an earlier read')[:80]} has held its "
            f"I/O thread{held}, as a read stuck on dead storage does")


def stuck_read(stalled: dict) -> str:
    """The identity of the stuck read a stalled quote names, or "" when it names none."""
    read = stalled.get("read")
    return read[:80] if isinstance(read, str) else ""


async def off_loop(worker: Any, fn: Any, *args: Any, limit: Limit) -> Any:
    """Run ``fn(*args)`` on the I/O thread, in this actor's context, and await it up to ``limit``.

    run_in_executor does not copy contextvars; the copy is the one
    asyncio.to_thread makes, as ``GPUWorker._on_gpu`` does for the GPU thread.
    """
    io = executor(worker)
    if io.held()[2]:
        raise _stalled(limit, io, None)
    ctx = contextvars.copy_context()
    future, token = io.submit(functools.partial(ctx.run, fn, *args), limit)
    try:
        return await asyncio.wait_for(asyncio.wrap_future(future), limit.seconds)
    except TimeoutError:
        if future.done() and not future.cancelled():
            return future.result()  # the read answered, or raised a TimeoutError of its own: never a stall
        future.cancel()  # a read still queued is skipped; one running finishes unread
        io.mark_stalled(token)
        raise _stalled(limit, io, limit.seconds) from None
