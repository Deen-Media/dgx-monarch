"""Pair timed lock acquisitions for render sessions and dual dispatch."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .error_utils import prefer_error, raise_with_distinct_cause


def _increment(lock: Any) -> Callable[[], bool] | None:
    # Condition forwards _is_owned but keeps the depth on its inner RLock.
    inner = getattr(lock, "_lock", lock)
    depth = getattr(lock, "_recursion_count", None) or getattr(inner, "_recursion_count", None)
    if depth is not None:
        target = depth() + 1
        return lambda: depth() == target
    owned = getattr(inner, "_is_owned", None)
    if owned is not None and not owned():
        return owned
    # Primitive locks cannot identify the acquiring thread. A
    # locked() observation could belong to another caller after release.
    return None


def _release(lock: Any, increment: Callable[[], bool] | None) -> None:
    try:
        lock.release()
    except BaseException as first:
        try:
            if increment is not None and increment():
                lock.release()
        except BaseException as second:
            winner = prefer_error(first, second, "dual lock release recovery failed")
            if winner is not first:
                raise_with_distinct_cause(winner, first)
        raise


@contextmanager
def timed_acquire(lock: Any, timeout: float) -> Iterator[bool]:
    """Recover just this acquisition, including an interrupted return."""
    increment = _increment(lock)
    acquired = None
    primary = None
    try:
        acquired = lock.acquire(timeout=timeout)
        yield acquired
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            if increment is None:
                if acquired:
                    _release(lock, None)
            elif acquired is not False and increment():
                _release(lock, increment)
            elif acquired:
                raise RuntimeError("dual lock no longer has the acquired depth")
        except BaseException as cleanup:
            if primary is None:
                raise
            winner = prefer_error(primary, cleanup, "dual lock cleanup failed")
            if winner is not primary:
                raise_with_distinct_cause(winner, primary)


@contextmanager
def hold(lock: Any, left: Callable[[], float], now: Callable[[], float],
         until: float | None) -> Iterator[bool]:
    wait = left()
    if until is not None:
        wait = min(wait, max(0.0, until - now()))
    with timed_acquire(lock, wait) as acquired:
        left()
        if not acquired and until is None:
            raise TimeoutError("dual render timed out acquiring ownership")
        # A zero session timeout permits one nonblocking attempt.
        yield bool(acquired and (until is None or wait == 0 or now() < until))


@contextmanager
def session_transition(session: Any, conflict: type[RuntimeError], guard: Any = None) -> Iterator[None]:
    # Allow an outer lock depth, but never reuse or clear a half-published
    # binding. Registration callbacks run outside this transition.
    lock = session._state_lock
    with guard.hold(lock) if guard else lock:
        if session._transitioning:
            raise conflict("render session ownership change already in progress")
        try:
            session._transitioning = True
            yield
        finally:
            session._transitioning = False


def claim(guard: Any, state: Any, owner: object, timeout_s: float, publish: Any, clock: Any) -> bool:
    # Condition.wait_for reacquires its lock without a timeout. Even
    # reacquisition here must respect the original price deadline.
    stop = min(guard.deadline, clock.monotonic() + timeout_s)
    while True:
        with guard.hold(state.condition, until=stop) as acquired:
            if not acquired or (timeout_s > 0 and clock.monotonic() >= stop):
                return False
            if state.owner is None or state.owner is owner:
                publish(state, owner)
                return True
        delay = min(guard.left(), stop - clock.monotonic())
        if delay <= 0:
            return False
        clock.sleep(min(delay, 0.01))
