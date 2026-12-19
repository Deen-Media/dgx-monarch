"""Two-ended unit scheduling for Worker-assisted VAE decode (stdlib leaf).

ComfyUI's own decode loop runs once on the driver and asks for its units in
its own order. The driver takes units from the front: a unit no Worker rank
has claimed is decoded here, by the stock function, at the moment the loop
reaches it. Worker ranks claim units from the back, one or two at a time, so
their results are ready by the time the loop arrives. A rank that fails,
declines or times out stops claiming. Its pending units are decoded here.
An invalid reply also disqualifies its other unaccepted results. The board
checks ownership while the driver checks the output for the requested unit.

A rank's result waits on the driver until the loop reaches it, so the board
caps those results with a byte budget. Each claim reserves its unit's
expected bytes, and the reservation ends when the loop finishes checking the result
or the unit fails. A rank claims only within a window ahead of the loop, as many units
as the budget holds at the largest unit's size, taking the window's back first;
results it finishes therefore drain as the loop advances, and the window moves
with the loop. While the next unit would not fit, the rank claims nothing and
waits, and it resumes once the loop drains results or moves the window. One
unit always fits an empty budget, so a unit larger than the budget still runs.
With no budget the window spans every unit.

The board knows no tensors, Monarch or ComfyUI, so CPU tests drive it with
plain callables (tests/test_vae_decode_schedule.py).
"""
from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

UNCLAIMED, LOCAL, CLAIMED, DONE, FAILED = "unclaimed", "local", "claimed", "done", "failed"
CHECKING, TAKEN, COMMITTED, ABANDONED = "checking", "taken", "committed", "abandoned"
# The loop polls this often while it waits on a rank, so an interrupt or a
# rank that dies silently is noticed within a fraction of a second.
_POLL_S = 0.25


@dataclass
class RankFailure:
    """Why one rank stopped taking units: the first cause wins."""

    rank: int
    cause: str


@dataclass
class BoardStats:
    """What the decode log line and telemetry report about one board."""

    units: int = 0
    local: int = 0
    remote: dict[int, int] = field(default_factory=dict)
    fallback: int = 0
    failures: list[RankFailure] = field(default_factory=list)
    budget_waits: int = 0  # times a rank stopped claiming because the budget was full
    peak_bytes: int = 0  # most reserved reply bytes at once


@dataclass(frozen=True)
class AfterPoll:
    """An accepted candidate needs one stability check if the interrupt hook runs."""

    check: Callable[[Any], str | None]


class UnitBoard:
    """Who decodes each unit of one decode call."""

    def __init__(self, count: int, *, lookahead: int = 1, unit_bytes: Sequence[int] | None = None,
                 budget_bytes: int | None = None) -> None:
        if count < 0:
            raise ValueError("a board needs a non-negative unit count")
        if unit_bytes is not None and len(unit_bytes) != count:
            raise ValueError("a board needs one byte size per unit")
        self._cond = threading.Condition()
        self._state = [UNCLAIMED] * count
        self._results: dict[int, Any] = {}
        self._owner: dict[int, int] = {}
        self._front = 0  # the next unit the loop will reach
        self._lookahead = max(0, int(lookahead))
        self._closed = False
        self._retired: set[int] = set()
        self._invalid: set[int] = set()
        self._unit_bytes = [max(0, int(n)) for n in unit_bytes] if unit_bytes is not None else [0] * count
        self._budget = None if budget_bytes is None else max(0, int(budget_bytes))
        largest = max(self._unit_bytes, default=0)
        # How many units ahead of the loop a rank may claim: what the budget
        # holds at the largest unit's size.
        self._window = (count if self._budget is None or not largest
                        else max(1, self._budget // largest))
        self._reserved = 0
        self._held: dict[int, int] = {}  # claimed unit -> its reserved bytes
        self.stats = BoardStats(units=count)

    def _next_claimable_locked(self) -> int | None:
        """The farthest unclaimed unit inside the window ahead of the loop, if any."""
        low = self._front + self._lookahead
        for unit in range(min(len(self._state) - 1, low + self._window - 1), low - 1, -1):
            if self._state[unit] == UNCLAIMED:
                return unit
        return None

    def _work_left_locked(self) -> bool:
        return UNCLAIMED in self._state[self._front + self._lookahead:]

    def _fits_locked(self, unit: int) -> bool:
        return (self._budget is None or not self._reserved
                or self._reserved + self._unit_bytes[unit] <= self._budget)

    def claim(self, rank: int) -> int | None:
        """The farthest free unit in the window for ``rank``, or None when none is free now.

        A rank never claims the unit the loop will reach next: that one stays
        here, so the driver's own GPU is never idle waiting for a transfer.
        None also means the budget is full; ``wait_for_room`` tells the cases
        apart.
        """
        with self._cond:
            if self._closed or rank in self._retired:
                return None
            unit = self._next_claimable_locked()
            if unit is None or not self._fits_locked(unit):
                return None
            self._state[unit] = CLAIMED
            self._owner[unit] = rank
            self._held[unit] = self._unit_bytes[unit]
            self._reserved += self._unit_bytes[unit]
            self.stats.peak_bytes = max(self.stats.peak_bytes, self._reserved)
            return unit

    def wait_for_room(self, rank: int) -> bool:
        """Block while the budget or the window holds ``rank`` back.

        True once it may claim again, False when no unit is left for any rank.
        """
        waited = False
        with self._cond:
            while True:
                if self._closed or rank in self._retired or not self._work_left_locked():
                    return False
                unit = self._next_claimable_locked()
                if unit is not None and self._fits_locked(unit):
                    return True
                if not waited:
                    waited = True
                    self.stats.budget_waits += 1
                self._cond.wait(_POLL_S)

    def _release_locked(self, unit: int) -> None:
        self._reserved -= self._held.pop(unit, 0)

    def deliver(self, unit: int, rank: int, result: Any) -> None:
        """Record one rank's result; a unit the loop already gave up on drops it."""
        with self._cond:
            if not self._closed and self._state[unit] == CLAIMED and self._owner.get(unit) == rank:
                self._state[unit] = DONE
                self._results[unit] = result
            self._cond.notify_all()

    def _running(self, rank: int) -> bool:
        """A pump rechecks this between callbacks, especially after a blocking wait."""
        with self._cond:
            return not self._closed and rank not in self._retired

    def fail(self, rank: int, cause: str, *, invalidate: bool = False) -> None:
        """An ordinary pump failure leaves independently delivered replies eligible."""
        with self._cond:
            if self._closed:
                return
            dropped = self._retire_locked(rank, cause, invalidate=invalidate)
            self._cond.notify_all()
        del dropped  # release final references outside the lock

    def _retire_locked(self, rank: int, cause: str, *, invalidate: bool = False) -> list[Any]:
        if rank not in self._retired:
            self._retired.add(rank)
            self.stats.failures.append(RankFailure(rank, cause))
        if invalidate:
            self._invalid.add(rank)
        dropped = []
        for unit, owner in self._owner.items():
            if owner != rank:
                continue
            state = self._state[unit]
            if state == DONE and invalidate:
                dropped.append(self._results.pop(unit))
            elif state != CLAIMED:
                continue  # a validator holds its own reservation until it finishes
            self._state[unit] = FAILED
            self._release_locked(unit)
        return dropped

    def reject(self, unit: int, cause: str) -> None:
        """Legacy post-take rejection applies once to that specific unvalidated take."""
        with self._cond:
            if self._closed or self._state[unit] != TAKEN:
                return
            rank = self._owner[unit]
            self._state[unit] = LOCAL
            self.stats.remote[rank] -= 1
            self.stats.local += 1
            self.stats.fallback += 1
            dropped = self._retire_locked(rank, cause, invalidate=True)
            self._cond.notify_all()
        del dropped

    def close(self) -> None:
        """End the board. A validator already outside the lock releases its own bytes."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            dropped, self._results = self._results, {}
            for unit in list(self._held):
                if self._state[unit] != CHECKING:
                    self._release_locked(unit)
            self._cond.notify_all()
        del dropped

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def reserved_bytes(self) -> int:
        with self._cond:
            return self._reserved

    def _require_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("decode board closed before the unit was accepted")

    def _local_locked(self, unit: int, *, fallback: bool) -> tuple[bool, Any]:
        self._state[unit] = LOCAL
        self.stats.local += 1
        if fallback:
            self.stats.fallback += 1
        return False, None

    def take(self, unit: int, *, max_wait_s: float,
             check_interrupt: Callable[[], None] | None = None,
             validate: Callable[[int, int, Any], str | AfterPoll | None] | None = None) -> tuple[bool, Any]:
        """Return a validated reply or ask the driver to decode this unit locally.

        The sole consumer checks the candidate outside the lock. Neither moving
        the window nor losing the pump frees its bytes during that check.
        """
        deadline = time.monotonic() + max(0.0, float(max_wait_s))
        with self._cond:
            self._require_open_locked()
            self._front = max(self._front, unit + 1)
            self._cond.notify_all()
            while self._state[unit] == CLAIMED:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._retire_locked(
                        self._owner[unit], f"no answer for unit {unit} within {max_wait_s:.0f} s")
                    self._cond.notify_all()
                    break
                self._cond.wait(min(_POLL_S, remaining))
                self._require_open_locked()
                if check_interrupt is not None:
                    self._cond.release()
                    try:
                        check_interrupt()
                    finally:
                        self._cond.acquire()
                self._require_open_locked()
            state = self._state[unit]
            if state == LOCAL:
                return False, None
            if state in (UNCLAIMED, FAILED):
                return self._local_locked(unit, fallback=state == FAILED)
            if state != DONE:
                raise RuntimeError("this decode unit has already been taken")
            rank = self._owner[unit]
            value = self._results.pop(unit)
            self._state[unit] = CHECKING

        try:
            decision = validate(unit, rank, value) if validate is not None else None
            if decision is not None and not isinstance(decision, AfterPoll):
                # An interrupt may raise or close the board. Retire the owner
                # first, keeping this CHECKING unit reserved until we exit.
                self.fail(rank, decision, invalidate=True)
            if check_interrupt is not None and not self.closed:
                check_interrupt()
                if isinstance(decision, AfterPoll):
                    with self._cond:
                        # Ordinary retirement preserves buffered replies.
                        eligible = not self._closed and rank not in self._invalid
                    if eligible:
                        problem = decision.check(value)
                        if problem is not None:
                            self.fail(rank, problem, invalidate=True)
        except BaseException:
            with self._cond:
                self._state[unit] = ABANDONED
                self._release_locked(unit)
                self._cond.notify_all()
            raise

        with self._cond:
            self._release_locked(unit)
            self._cond.notify_all()
            if self._closed:
                self._state[unit] = ABANDONED
                self._require_open_locked()
            if self._state[unit] != CHECKING or self._owner[unit] != rank:
                raise RuntimeError("the decode unit changed owner during validation")
            if rank in self._invalid:
                return self._local_locked(unit, fallback=True)
            self._state[unit] = TAKEN if validate is None else COMMITTED
            self.stats.remote[rank] = self.stats.remote.get(rank, 0) + 1
            return True, value


class PlainDecline(str):
    """A verified refusal with no contradictory evidence about other replies."""


class CensusMismatch(str):
    """The driver's optional mismatch notification follows rank invalidation."""


@dataclass
class ReplyCheck:
    """Separate the decision from its notification so a diagnostic cannot delay rejection."""

    check: Callable[[Any, int], str | None]
    differs: Callable[[str], None]

    def notify(self, problem: str) -> None:
        if isinstance(problem, CensusMismatch):
            self.differs(problem)

    def __call__(self, reply: Any, unit: int) -> str | None:
        problem = self.check(reply, unit)
        if problem is not None:
            self.notify(problem)
        return problem


Send = Callable[[int, int], Any]
Wait = Callable[[Any, float], Any]


def pump(board: UnitBoard, rank: int, send: Send, wait: Wait, *,
         first_timeout_s: float, unit_timeout_s: float, window: int = 2,
         accept: Callable[[Any, int], str | None] = lambda _reply, _unit: None,
         unwrap: Callable[[Any], Any] = lambda reply: reply) -> None:
    """Feed one rank from the back of ``board`` until nothing is left for it.

    ``send(rank, unit)`` dispatches without waiting and returns a handle;
    ``wait(handle, timeout_s)`` returns the rank's reply or raises.
    ``accept(reply, unit)`` returns None for a reply the loop may use for the
    unit that was asked, or the reason it may not (a decline, another unit, a
    wrong shape). A PlainDecline preserves independent completed replies.
    ``unwrap`` turns an accepted reply into what the loop
    receives. Up to ``window`` units are in flight, so the next unit's
    transfer overlaps this one's decode. The first wait gets
    ``first_timeout_s``: it may include loading the VAE on that rank. With the
    budget full and nothing in flight, the pump waits for the loop to drain
    results instead of ending.

    The pump never ends with its rank still holding units: whatever stops it,
    an error in ``accept`` or ``unwrap`` included, retires the rank first, so
    the loop decodes those units at once instead of waiting out a rank that
    no longer has a pump.
    """
    try:
        _feed(board, rank, send, wait, first_timeout_s, unit_timeout_s, window, accept, unwrap)
    except BaseException as exc:
        if board._running(rank):
            board.fail(rank, f"the driver could not go on with this rank: {_summary(exc)}")


def _feed(board: UnitBoard, rank: int, send: Send, wait: Wait, first_timeout_s: float,
          unit_timeout_s: float, window: int, accept: Callable[[Any, int], str | None],
          unwrap: Callable[[Any], Any]) -> None:
    inflight: deque[tuple[int, Any]] = deque()
    first = True
    while board._running(rank):
        while len(inflight) < max(1, window):
            unit = board.claim(rank)
            if unit is None:
                break
            try:
                inflight.append((unit, send(rank, unit)))
            except BaseException as exc:
                if board._running(rank):
                    board.fail(rank, f"could not send unit {unit}: {_summary(exc)}")
                return
        if not inflight:
            if board.wait_for_room(rank):
                continue
            return
        if not board._running(rank):
            return
        unit, handle = inflight.popleft()
        try:
            reply = wait(handle, first_timeout_s if first else unit_timeout_s)
        except BaseException as exc:
            if board._running(rank):
                board.fail(rank, f"unit {unit}: {_summary(exc)}")
            return
        first = False
        if not board._running(rank):
            return
        problem = accept.check(reply, unit) if isinstance(accept, ReplyCheck) else accept(reply, unit)
        if problem is not None:
            board.fail(rank, problem, invalidate=not isinstance(problem, PlainDecline))
            if isinstance(accept, ReplyCheck) and not board.closed:
                accept.notify(problem)
            return
        if not board._running(rank):
            return
        board.deliver(unit, rank, unwrap(reply))
        del reply


def _summary(exc: BaseException) -> str:
    try:
        text = str(exc).strip().splitlines()
    except BaseException:
        return "an exception with an unreadable message"
    first = text[0] if text else ""
    return f"{type(exc).__name__}: {first[:300]}" if first else type(exc).__name__
