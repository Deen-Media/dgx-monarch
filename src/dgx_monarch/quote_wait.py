"""Observe read-only capacity futures in parallel under one driver cutoff.

Only the collector may publish a failure or initiate recovery. A timed out
caller abandons observations, never a reader slot. A stuck native get owns
that slot until it really returns, even across calls on replacement fleets.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from math import isfinite
from typing import Any

from . import delivery_faults, driver_exit, mesh_helpers, restart_reattach
from .config_schema import MAX_WORLD_SIZE


@dataclass(eq=False)
class _Startup:
    """Count an uncertain launch without keeping the future or callback alive."""

    identity: int | None
    cutoff: float
    attempted: bool = False


class _Readers:
    """Lazy reusable daemon slots. No work queue, join or interpreter exit hook."""

    def __init__(self, limit: int) -> None:
        self.pid = os.getpid()
        self.limit = limit
        self.ready = threading.Condition()
        self.jobs: dict[threading.Thread, tuple[int, Callable[[], None]] | None] = {}
        self.starting: set[_Startup] = set()
        self.launch: ContextVar[_Startup] = ContextVar("quote_reader_launch")

    def _start(self) -> threading.Thread:
        startup = self.launch.get(None)
        if startup is None:
            raise RuntimeError("A quote reader needs a reserved slot")
        thread = threading.Thread(target=partial(self._serve, startup), name="dgxm-quote", daemon=True)
        startup.attempted = True
        try:
            thread.start()
        except BaseException:
            # The exception alone cannot rule out a live reader. Python lists a thread from before its launch
            # until its end and drops one that it could not launch, which therefore gives its slot back.
            startup.attempted = thread in threading.enumerate()
            raise
        return thread

    def submit(self, future: Any, read: Callable[[], None], cutoff: float) -> bool:
        if os.getpid() != self.pid or not isfinite(cutoff):
            return False
        identity = id(future)
        startup = None
        interrupted = False
        try:
            with self.ready:
                if time.monotonic() >= cutoff or driver_exit.exiting():
                    return False
                if any(job and job[0] == identity for job in self.jobs.values()):
                    return False
                if any(item.identity == identity for item in self.starting):
                    return False
                slot = next((key for key, job in self.jobs.items() if job is None), None)
                if slot is not None:
                    return self._accept(slot, identity, read, cutoff)
                if len(self.jobs) + len(self.starting) >= self.limit:
                    return False
                startup = _Startup(identity, cutoff)
                self.starting.add(startup)

            # Keep concurrent and nested launchers separate. The target gets
            # the reservation explicitly, independent of context inheritance.
            token = self.launch.set(startup)
            try:
                slot = self._start()
            except RuntimeError:
                return False
            finally:
                self.launch.reset(token)

            with self.ready:
                if startup not in self.starting:
                    return False  # The reader already retired.
                try:
                    if not self._accept(slot, identity, read, cutoff):
                        return False
                    self.starting.remove(startup)
                    return True
                finally:
                    if startup in self.starting:
                        self.jobs.pop(slot, None)
        except BaseException:
            interrupted = True
            raise
        finally:
            if startup is not None:
                try:
                    self._cancel_start(startup)
                except BaseException:
                    # Preserve the initiating exception if notification fails.
                    if not interrupted:
                        raise

    def _cancel_start(self, startup: _Startup) -> None:
        with self.ready:
            if startup not in self.starting:
                return
            if startup.attempted:
                startup.identity = None
                self.ready.notify_all()
            else:
                self.starting.remove(startup)

    def _accept(self, slot: threading.Thread, identity: int, read: Callable[[], None], cutoff: float) -> bool:
        # Notify under the lock before assignment so interruption cannot
        # strand a job in an idle slot between those two operations.
        callback = driver_exit.carrying_quiet(read)
        self.ready.notify_all()
        if time.monotonic() >= cutoff or driver_exit.exiting():
            return False
        self.jobs[slot] = (identity, callback)
        return True

    def _serve(self, startup: _Startup) -> None:
        slot = threading.current_thread()
        try:
            with self.ready:
                try:
                    while startup in self.starting and startup.identity is not None:
                        # Only the live target can retire a missed cancellation.
                        # Remove it before a late submitter can claim the slot.
                        left = startup.cutoff - time.monotonic()
                        if left <= 0:
                            self.starting.remove(startup)
                            return
                        self.ready.wait(timeout=min(0.5, left))
                    if startup.identity is None:
                        return
                except BaseException:
                    self.starting.discard(startup)
                    raise
            while True:
                with self.ready:
                    try:
                        while self.jobs[slot] is None:
                            self.ready.wait()
                    except BaseException:
                        self.jobs.pop(slot, None)
                        raise
                self._run(slot)
        finally:
            with self.ready:
                self.starting.discard(startup)
                self.jobs.pop(slot, None)

    def _run(self, slot: threading.Thread) -> None:
        # Separate frame so idle threads do not retain a previous future.
        with self.ready:
            job = self.jobs[slot]
        if job is not None:
            job[1]()
            # A failed callback stays busy until the loop retires the slot.
            with self.ready:
                self.jobs[slot] = None


# One full fleet plus the mesh name. Exhaustion fails closed immediately.
_READERS = _Readers(MAX_WORLD_SIZE + 1)


@dataclass(frozen=True)
class Observation:
    elapsed: float
    reply: Any = None
    failure: BaseException | None = None


class ReceiptFutures(dict[int, Any]):
    """One prequote round. Partial replies are for unsent cleanup only."""

    def __init__(self) -> None:
        super().__init__()
        self.partial: dict[int, Observation] = {}


def _snapshot_receipt(reply: Any) -> Any:
    """Detach bounded native data before the producer can reuse its reply."""
    from .dual_bake_binding import canonical
    from .mesh_safety import ArtifactBindingError

    try:
        return json.loads(canonical(reply))
    except ArtifactBindingError:
        # Keep a malformed answer invalid, distinct from unsupported (None)
        # and from a transport failure that must retain its original cause.
        return {}


def _priority(error: BaseException | None) -> int:
    if error is None:
        return 0
    if not isinstance(error, Exception) or isinstance(error, driver_exit.DriverExitingError):
        return 3
    return 2 if isinstance(error, CancelledError) else 1


def _interrupt(error: BaseException | None) -> bool:
    return _priority(error) >= 2


class _Batch:
    def __init__(self, receipts: dict[int, Observation] | None = None) -> None:
        self.changed = threading.Condition()
        self.receipts = receipts
        self.closed = False
        self.events: dict[int | None, Observation] = {}
        self._closed_events: dict[int | None, Observation] = {}

    def read(self, index: int | None, future: Any, cutoff: float) -> None:
        with self.changed:
            if self.closed or driver_exit.exiting():
                return
        reply: Any = None
        failure: BaseException | None = None
        start = time.monotonic()
        if start >= cutoff:
            return
        try:
            # Always inline on a slot without an event loop. No scratch join.
            result = mesh_helpers.get_off_loop(future, cutoff - start)
            if self.receipts is not None and index is not None and result is not None:
                # Charge capture to this read, outside the publication lock.
                if time.monotonic() > cutoff or driver_exit.exiting():
                    return
                reply = _snapshot_receipt(result)
            else:
                reply = result
        except BaseException as exc:
            failure = exc
        with self.changed:
            observed = time.monotonic()
            if not self.closed and (observed <= cutoff or _interrupt(failure)):
                self.events[index] = Observation(observed - start, reply, failure)
                # A peer interrupt or stale setup can preempt the collector
                # before it processes even the first event in this batch.
                receipts = self.receipts  # read once: close() clears it without this lock
                if receipts is not None and index is not None and failure is None and reply is not None:
                    receipts[index] = self.events[index]
                self.changed.notify()

    def _pause(self, seconds: float) -> None:
        self.changed.wait(seconds)

    def next_events(self, cutoff: float) -> dict[int | None, Observation]:
        with self.changed:
            if not self.events:
                left = cutoff - time.monotonic()
                if left > 0:
                    self._pause(min(delivery_faults.POLL_S, left))
            events, self.events = self.events, {}
            return events

    def close(self) -> dict[int | None, Observation]:
        # Mark closed before waiting on the condition so queued and in-flight
        # readers cannot start or publish if lock acquisition is interrupted.
        self.closed = True
        self.receipts = None
        with self.changed:
            events = dict(self.events)
            self._closed_events = events
            self.events = {}
            return events

    def snapshot_events(self) -> dict[int | None, Observation]:
        if self._closed_events:
            return dict(self._closed_events)
        for _ in range(3):
            try:
                return dict(self.events)
            except RuntimeError:
                continue
        return {}


def _strongest_interrupt(events: dict[int | None, Observation]) -> BaseException | None:
    winner: BaseException | None = None
    for observation in events.values():
        error = observation.failure
        if error is not None and _interrupt(error) and _priority(error) > _priority(winner):
            winner = error
    return winner


def _interrupts(events: dict[int | None, Observation]) -> None:
    winner = _strongest_interrupt(events)
    if winner is not None:
        raise winner


def _unchanged(current: Callable[[], bool], cutoff: float) -> bool:
    """``current``, with a deadline it met at the cutoff read as no change."""
    try:
        return current()
    except TimeoutError:
        if time.monotonic() < cutoff:
            raise
        return True


def observe(handle: Any, futures: dict[int, Any], watched: list[str], *,
            started: float, cutoff: float, current: Callable[[], bool]) -> dict[int, Observation]:
    """Collect locally dated outcomes. Missing or unobserved means unavailable.

    A ``current`` that shares the cutoff raises TimeoutError once it is spent.
    The wait ends there itself, so its caller can name the ranks it still misses.
    """
    current = partial(_unchanged, current, cutoff)
    batch = _Batch(futures.partial if isinstance(futures, ReceiptFutures) else None)
    answers: dict[int, Observation] = {}
    pending: set[int] = set()
    mesh = None
    checked = False
    primary: BaseException | None = None
    try:
        seen: set[int] = set()
        for index, future in futures.items():
            if id(future) in seen or not current():
                continue
            seen.add(id(future))
            if _READERS.submit(future, partial(batch.read, index, future, cutoff), cutoff):
                pending.add(index)
        if watched and pending and current() and not driver_exit.exiting() and time.monotonic() < cutoff:
            try:
                name = handle.workers._name
            except (CancelledError, driver_exit.DriverExitingError):
                raise
            except Exception:
                name = None
            if name is not None and id(name) not in seen:
                end = min(cutoff, time.monotonic() + delivery_faults.NAME_READ_S)
                _READERS.submit(name, partial(batch.read, None, name, end), end)
        while pending:
            events = batch.next_events(cutoff)
            _interrupts(events)
            if not current():
                return {}
            for target, observation in events.items():
                if target is None:
                    mesh = delivery_faults.mesh_uid(observation.reply)
                    continue
                pending.remove(target)
                answers[target] = observation
                error = observation.failure
                if isinstance(error, delivery_faults.WorkerDeliveryError):
                    raise error
                if (watched and not checked and isinstance(error, Exception)
                        and not isinstance(error, TimeoutError) and time.monotonic() < cutoff
                        and restart_reattach._supervised(error)):
                    checked = True
                    now = time.monotonic()
                    if now < cutoff and current():
                        restart_reattach.refuse_if_restarted(
                            handle, error, now - started, cutoff - started, cutoff=cutoff, current=current)
            driver_exit.refuse_new_call()
            if pending and mesh and time.monotonic() < cutoff:
                failed = delivery_faults.failed_since(started, watched, mesh, until=cutoff)
                if failed and current():
                    driver_exit.refuse_new_call()
                    now = time.monotonic()
                    if now < cutoff:
                        restart_reattach.refuse_undelivered(handle, failed, now - started, cutoff - started)
            with batch.changed:
                if not batch.events and time.monotonic() >= cutoff:
                    break
        return answers
    except BaseException as exc:
        primary = exc
        raise
    finally:
        # Close before inspecting trailing events. If acquiring the lock fails,
        # keep the batch closed and inspect any already-recorded peer interrupts
        # so caller/base interrupts beat peer cancellations and both beat faults.
        close_error: BaseException | None = None
        trailing: dict[int | None, Observation] = {}
        try:
            trailing = batch.close()
        except BaseException as exc:
            close_error = exc
            trailing = batch.snapshot_events()
        winner = primary
        for candidate in (close_error, _strongest_interrupt(trailing)):
            if candidate is not None and _priority(candidate) > _priority(winner):
                winner = candidate
        if winner is not None and winner is not primary:
            raise winner
