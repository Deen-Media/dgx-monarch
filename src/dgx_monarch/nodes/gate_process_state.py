"""Process-local state for the first-use gate, plus its two cleanup restores.

``nodes/auto_gate`` reaches every binding here through this module object, so
the denial map's copy-on-write publish and any test rebind stay visible to
every later reader. Nothing here imports ``nodes/common``.
"""
from __future__ import annotations

import math
import os
import threading

from ..log import get_logger

log = get_logger(__name__)

_AUTO_GATE_ACTIVE = threading.local()  # ceremony lifetime, per thread: re-entry guard, restored in a finally
_AUTO_GATE_SESSION: dict[tuple[str, ...], str] = {}  # session lifetime, FIFO-capped; nodes/gate_token_lifetimes
_PROCESS_GATE_DENIALS: dict[tuple[str, ...], str] = {}  # session lifetime, never evicted; same home
_AUTO_GATE_SESSION_LIMIT = 128
_AUTO_GATE_WAIT_DEFAULT_S = 1800.0
# None reads DGXM_AUTO_GATE_WAIT at each wait (auto_gate_wait_s); a test sets seconds here.
_AUTO_GATE_WAIT_S: float | None = None
_WAIT_WARNED: set[str] = set()  # process lifetime: each malformed wait setting warns once
_AUTO_GATE_RUNNING: set[tuple[str, ...]] = set()  # ceremony lifetime: one in-flight claim; same home
_AUTO_GATE_LOCK = threading.Lock()
_AUTO_GATE_CONDITION = threading.Condition(_AUTO_GATE_LOCK)


def auto_gate_wait_s() -> float:
    """How long a render waits for another thread's ceremony, in seconds.

    DGXM_AUTO_GATE_WAIT is read here, at use, not at import: a value read at
    import with a bare ``float()`` stopped the whole node pack from loading on
    a typo. A value that is not a finite number of seconds, zero or more (junk,
    nan, inf, a negative), takes the default of 1800 with one warning.
    """
    if _AUTO_GATE_WAIT_S is not None:
        return _AUTO_GATE_WAIT_S
    raw = os.environ.get("DGXM_AUTO_GATE_WAIT")
    if raw is None:
        return _AUTO_GATE_WAIT_DEFAULT_S
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and value >= 0:
        return value
    if raw not in _WAIT_WARNED:
        _WAIT_WARNED.add(raw)
        log.warning(
            "DGXM_AUTO_GATE_WAIT=%r is not a number of seconds, zero or more; a render "
            "waits the default %.0f s for another render's identity check", raw,
            _AUTO_GATE_WAIT_DEFAULT_S)
    return _AUTO_GATE_WAIT_DEFAULT_S


def raise_cleanup_cancellation(primary: BaseException | None, cleanup: BaseException,
                               label: str) -> None:
    """Raise a cleanup's own cancellation unless the primary error outranks it."""
    from ..transfer_utils import raise_with_distinct_cause, reconcile_error

    if primary is None:
        raise cleanup
    winner, cause = reconcile_error(primary, cleanup, label)
    if winner is cleanup:
        raise_with_distinct_cause(winner, cause)


def restore_auto_gate_active(previous: bool) -> BaseException | None:
    """Restore thread-local recursion state across a one-shot interruption."""
    first_error: BaseException | None = None
    first_cancel: BaseException | None = None
    for _attempt in range(2):
        try:
            _AUTO_GATE_ACTIVE.on = previous
        except BaseException as exc:
            first_error = exc if first_error is None else first_error
            if not isinstance(exc, Exception) and first_cancel is None:
                first_cancel = exc
        else:
            return first_cancel
    return first_cancel if first_cancel is not None else first_error


def release_auto_gate_claim(token: tuple[str, ...]) -> BaseException | None:
    """Atomically release a ceremony claim and wake every blocked waiter."""
    first_error: BaseException | None = None
    first_cancel: BaseException | None = None
    for _attempt in range(2):
        try:
            with _AUTO_GATE_CONDITION:
                _AUTO_GATE_RUNNING.discard(token)
                _AUTO_GATE_CONDITION.notify_all()
        except BaseException as exc:
            first_error = exc if first_error is None else first_error
            if not isinstance(exc, Exception) and first_cancel is None:
                first_cancel = exc
        else:
            return first_cancel
    return first_cancel if first_cancel is not None else first_error
