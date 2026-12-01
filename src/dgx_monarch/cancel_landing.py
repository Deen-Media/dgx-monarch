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


def still_landing_text(handle: Any) -> str | None:
    """The Reset's refusal while live leases follow an interrupt sent within NAMED_S, or None."""
    sent = getattr(handle, SENT_AT, None)
    if not isinstance(sent, float) or not 0.0 <= time.monotonic() - sent <= NAMED_S:
        return None
    return (f"recycle is blocked: the interrupt this driver sent {time.monotonic() - sent:.0f} s "
            "ago has not landed yet (each Worker stops when it finishes the step in hand); "
            "retry when the render shows it stopped")


def note_sent(handle: Any) -> None:
    """Stamp the moment an interrupt went to this fleet; never raises."""
    try:
        setattr(handle, SENT_AT, time.monotonic())
    except Exception:
        pass


def landing(handle: Any) -> bool:
    """Whether an interrupt sent to this fleet within LANDING_S may still be landing."""
    sent = getattr(handle, SENT_AT, None)
    return isinstance(sent, float) and 0.0 <= time.monotonic() - sent <= LANDING_S


def _live_leases(handle: Any) -> int:
    try:
        return sum(int(count) for count in dict(getattr(handle, "sample_leases", None) or {}).values())
    except (TypeError, ValueError):
        return 0


def wait_for_landing(handle: Any) -> bool:
    """Wait, holding no lock, until the live leases retire or LANDING_S has passed; True when it waited."""
    from . import driver_exit

    waited = False
    while _live_leases(handle) and landing(handle) and not driver_exit.exiting():
        waited = True
        time.sleep(_POLL_S)
    return waited
