"""Read slots: a few buffers that the drive fills and the GPU empties, over and over.

A slot goes free, reading, ready, in use, and back to free. The last move is the
dangerous one: kernels run long after Python has queued them, so a slot that is
refilled when Python is done with it is refilled while the GPU still reads it.
Here a slot becomes free in one place only, ``SlotPool._sweep``, and only when
the events of the streams that used it have passed. The pool records those
events itself: an event that was never recorded reports that it has passed.
"""
from __future__ import annotations

import enum
import threading
import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

POLL_S = 0.0005  # how often a waiting thread asks the GPU events again


class SlotState(enum.Enum):
    """Who holds a slot."""

    FREE = "free"
    READING = "reading"
    READY = "ready"
    IN_USE = "in use"


class SlotError(RuntimeError):
    """A slot was used out of turn, or the pool has stopped."""


class SlotTimeout(SlotError):
    """No slot reached the wanted state in time."""


class GpuEvent(Protocol):
    """What the pool asks of an event that was recorded on a stream."""

    def query(self) -> bool:
        """Return whether everything queued before the event has finished."""
        ...


def _never() -> bool:
    return False


def record_cuda_event(stream: Any) -> GpuEvent:
    """Record a new event at the end of ``stream``; the pool's event source on a GPU."""
    import torch

    event = torch.cuda.Event()
    event.record(stream)
    return event


@dataclass(frozen=True)
class Lease:
    """The right to one slot for one filling. It ends for good when the slot is released."""

    slot: int
    filling: int
    key: Hashable


@dataclass
class _Slot:
    buffer: Any
    state: SlotState = SlotState.FREE
    filling: int = 0
    key: Hashable = None
    order: int = 0
    released: bool = False
    events: list[GpuEvent] = field(default_factory=list)


class SlotPool:
    """A fixed set of buffers and the rules of who may touch them. Safe to use from several threads."""

    def __init__(self, buffers: Sequence[Any], event_source: Callable[[Any], GpuEvent] = record_cuda_event) -> None:
        if not buffers:
            raise ValueError("a pool needs at least one slot")
        self._slots = [_Slot(buffer) for buffer in buffers]
        self._event_source = event_source
        self._changed = threading.Condition()
        self._fillings = 0
        self._error: BaseException | None = None
        self._closed = False

    def __len__(self) -> int:
        return len(self._slots)

    def states(self) -> tuple[SlotState, ...]:
        """Return the state of every slot after asking the events that are still open."""
        with self._changed:
            self._sweep()
            return tuple(slot.state for slot in self._slots)

    def begin_read(self, key: Hashable, timeout: float | None = None, stopped: Callable[[], bool] = _never) -> Lease:
        """Wait for a free slot and claim it for reading ``key`` into it.

        ``stopped`` ends this wait alone and leaves the pool as it is. Call ``wake`` after it has turned true.
        """
        with self._changed:
            slot = self._wait(lambda: self._first(SlotState.FREE), timeout, f"a free slot for {key!r}", stopped)
            self._fillings += 1
            slot.state, slot.key, slot.released = SlotState.READING, key, False
            slot.filling = slot.order = self._fillings
            return Lease(self._slots.index(slot), slot.filling, key)

    def finish_read(self, lease: Lease) -> None:
        """Say that every byte of the filling has arrived."""
        with self._changed:
            self._held(lease, SlotState.READING).state = SlotState.READY
            self._changed.notify_all()

    def drop(self, lease: Lease) -> None:
        """Give up a filling that the GPU never got, whether it is complete or not. ``lease`` is that of ``begin_read``.

        No read into the slot may be in flight any more.
        """
        with self._changed:
            slot = self._held(lease, SlotState.READING, SlotState.READY)
            slot.events, slot.released = [], True
            self._sweep()
            self._changed.notify_all()

    def wake(self) -> None:
        """Let every waiting thread look again at what it waits for."""
        with self._changed:
            self._changed.notify_all()

    def take(self, key: Hashable, timeout: float | None = None) -> Lease:
        """Wait until ``key`` has been read and claim its slot for the GPU. The oldest filling goes first."""
        with self._changed:
            slot = self._wait(lambda: self._first(SlotState.READY, key), timeout, f"{key!r} to be read")
            slot.state = SlotState.IN_USE
            return Lease(self._slots.index(slot), slot.filling, key)

    def release(self, lease: Lease, *streams: Any) -> None:
        """Say that no more kernels will be queued for the slot, and name every stream that used it.

        The slot stays in use until all kernels queued on those streams up to now have finished.
        """
        if not streams:
            raise SlotError("name the streams that used the slot; without one its last kernel is unknown")
        with self._changed:
            slot = self._held(lease, SlotState.IN_USE)
            events = [self._event_source(stream) for stream in streams]
            slot.events, slot.released = events, True
            self._changed.notify_all()

    def buffer(self, lease: Lease) -> Any:
        """Return the buffer of a slot that ``lease`` still holds."""
        with self._changed:
            return self._held(lease, SlotState.READING, SlotState.IN_USE).buffer

    def fail(self, error: BaseException) -> None:
        """Stop the pool: every present and later wait ends with ``error`` as its cause."""
        with self._changed:
            self._error = self._error or error
            self._changed.notify_all()

    def raise_error(self) -> None:
        """Raise what stopped the pool, if anything did. Otherwise only the next wait would tell."""
        with self._changed:
            if self._error is not None:
                raise SlotError("the pool has stopped") from self._error

    def close(self) -> None:
        """Stop the pool without an error. The caller frees the buffers after the GPU is idle."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def _held(self, lease: Lease, *states: SlotState) -> _Slot:
        slot = self._slots[lease.slot]
        if slot.filling != lease.filling or slot.state not in states or slot.released:
            raise SlotError(f"slot {lease.slot} no longer belongs to this lease of {lease.key!r}")
        return slot

    def _first(self, state: SlotState, key: Hashable = None) -> _Slot | None:
        found = [slot for slot in self._slots
                 if slot.state is state and (state is SlotState.FREE or slot.key == key)]
        return min(found, key=lambda slot: slot.order, default=None)

    def _sweep(self) -> None:
        """Free the slots whose last kernel has finished. Nothing else frees a slot."""
        for slot in self._slots:
            if slot.released and all(event.query() for event in slot.events):
                slot.state, slot.released, slot.events = SlotState.FREE, False, []

    def _wait(self, look: Callable[[], _Slot | None], timeout: float | None, what: str,
              stopped: Callable[[], bool] = _never) -> _Slot:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if self._error is not None:
                raise SlotError(f"the pool stopped while waiting for {what}") from self._error
            if self._closed:
                raise SlotError(f"the pool was closed while waiting for {what}")
            if stopped():
                raise SlotError(f"told to stop while waiting for {what}")
            self._sweep()
            slot = look()
            if slot is not None:
                return slot
            if deadline is not None and time.monotonic() >= deadline:
                raise SlotTimeout(f"waited {timeout} s for {what}")
            # GPU events do not wake a thread, so ask again shortly while one is open.
            polling = any(slot.released for slot in self._slots)
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            self._changed.wait(min(POLL_S, left if left is not None else POLL_S) if polling else left)
