"""A Reset sent while an interrupt is still landing waits for it instead of refusing.

When the user interrupts a render, the driver tells every Worker to stop
(``mesh_rpc.cancel_sample``), and each one stops when it finishes the step in
hand: 5 to 6 s on the pair for Krea2. Until then the render's sample lease is
live, and a Reset pressed in that window was refused at once ("recycle is
blocked by active sample/result ownership ..."), with words that did not say
an interrupt was already on its way. The driver stamps the moment it sent the
interrupt on the fleet's handle; a Reset within ``LANDING_S`` of it waits,
holding no lock, for the live leases to retire, and only then decides. If they
have not retired by then, its refusal says the interrupt is still landing.

Standard library only.
"""
from __future__ import annotations

import time
from typing import Any

# How long after an interrupt a Reset waits for it to land: about three times
# the 5 to 6 s the pair measured on Krea2, for a slower step.
LANDING_S = 15.0
# How long after an interrupt a refused Reset still names it as the likely cause.
NAMED_S = 120.0
_POLL_S = 0.1
SENT_AT = "_dgxm_cancel_sent_at"


LEASES_AT = "_dgxm_cancel_leases"


class _SentAt(float):
    """Distinct sends can have equal clock readings. Compare by identity."""


class _Counts(dict[Any, int]):
    def __init__(self, sent: _SentAt, values: dict[Any, int]):
        super().__init__(values)
        self.sent = sent


def _same_interrupt(previous: Any, current: Any) -> bool:
    """A sibling's retirement replaces the counts but keeps the send."""
    return previous is current or (
        isinstance(previous, _Counts) and isinstance(current, _Counts)
        and previous.sent is current.sent)


def _from_that_interrupt(handle: Any, sent: float) -> bool:
    """Whether every live lease was already live when the interrupt went out.

    A render queued after the interrupt holds a lease the interrupt never
    touched: neither the wait nor the refusal's words may lay it on the interrupt.
    Each lease that retires since is taken off the interrupt's count
    (lease_retired), so a render that takes a lease on the same setup after the
    interrupted one retired is not counted as the interrupt's.
    """
    then = getattr(handle, LEASES_AT, None)
    now = _leases(handle)
    if not isinstance(then, _Counts) or then.sent is not sent:
        return False
    for generation, count in now.items():
        if count > then.get(generation, 0):
            return False
    return (bool(now) and getattr(handle, SENT_AT, None) is sent
            and getattr(handle, LEASES_AT, None) is then)


def still_landing_text(handle: Any) -> str | None:
    """The Reset's refusal while live leases follow an interrupt sent within NAMED_S, or None."""
    sent = getattr(handle, SENT_AT, None)
    if (not isinstance(sent, float) or not 0.0 <= time.monotonic() - sent <= NAMED_S
            or not _from_that_interrupt(handle, sent)):
        return None
    return (f"recycle is blocked: the interrupt this driver sent {time.monotonic() - sent:.0f} s "
            "ago has not landed yet (each Worker stops when it finishes the step in hand); "
            "retry when the render shows it stopped")


def note_sent(handle: Any) -> None:
    """Stamp the moment an interrupt went to this fleet, and the leases live then; never raises."""
    try:
        # The cancel has already gone out. Never wait for a render or a
        # lifecycle transition. On contention invalidate the old advice.
        sent = _SentAt(time.monotonic())
        setattr(handle, SENT_AT, sent)
        lock = handle.lock
        depth = getattr(lock, "_recursion_count", getattr(lock, "_is_owned", lambda: 0))
        before = depth()
        acquired = None
        try:
            acquired = lock.acquire(blocking=False)
            if not acquired:
                return
            counts = _Counts(sent, _leases(handle))
            if getattr(handle, SENT_AT, None) is sent:
                setattr(handle, LEASES_AT, counts)
        finally:
            # An interrupt during acquisition or release must neither
            # strand this level nor release one owned by our caller.
            if acquired or (acquired is None and depth() > before):
                try:
                    lock.release()
                except BaseException:
                    if depth() > before:
                        lock.release()
                    raise
    except Exception:
        pass


def lease_retired(handle: Any, generation: Any, snapshot: Any = None) -> None:
    """One lease of this setup generation retired: take it off the interrupt's count; never raises.

    Leases are counts, so which render's lease retired is not known. Taking it
    off either way never lays a later render on the interrupt; if a later
    render's lease retires first, a Reset refuses at once where it could have
    waited, as it did before the interrupt was stamped.
    """
    try:
        then = getattr(handle, LEASES_AT, None)
        if snapshot is not None and not _same_interrupt(snapshot, then):
            return
        if isinstance(then, dict) and int(then.get(generation, 0)) > 0:
            counts = {**then, generation: int(then[generation]) - 1}
            if isinstance(then, _Counts):
                counts = _Counts(then.sent, counts)
            if getattr(handle, LEASES_AT, None) is then:
                setattr(handle, LEASES_AT, counts)
    except Exception:
        pass


def landing(handle: Any) -> bool:
    """Whether an interrupt sent to this fleet within LANDING_S may still be landing on its leases."""
    sent = getattr(handle, SENT_AT, None)
    return (isinstance(sent, float) and 0.0 <= time.monotonic() - sent <= LANDING_S
            and _from_that_interrupt(handle, sent))


def _leases(handle: Any) -> dict[Any, int]:
    """The live sample leases by setup generation, from a private copy; empty when unreadable."""
    try:
        return {generation: int(count) for generation, count
                in dict(getattr(handle, "sample_leases", None) or {}).items() if int(count) > 0}
    except (TypeError, ValueError):
        return {}


def wait_for_landing(handle: Any) -> bool:
    """Wait, holding no lock, until the live leases retire or LANDING_S has passed; True when it waited."""
    from . import driver_exit

    waited = False
    while _leases(handle) and landing(handle) and not driver_exit.exiting():
        waited = True
        time.sleep(_POLL_S)
    return waited
