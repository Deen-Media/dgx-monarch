"""How far this rank's render has come, which decides who still needs the rank.

``sample_fleet.tell_driver`` reads it when the render fails. The partial-load
guard notes that it passed on the render's last preparation, and the sampler
paths note that the sampler returned.
"""
from __future__ import annotations

import threading

# Render lifetime, per thread, as the guard's own exchange flag
# (partial_load_guard._EXCHANGED): begin() clears it ahead of every render.
_STAGE = threading.local()


def begin() -> None:
    """Forget how far the last render on this thread came."""
    _STAGE.passed = _STAGE.sampled = False


def note_guard_passed(*, last: bool) -> None:
    """The guard passed on a preparation; ``last`` says that this render prepares no other."""
    _STAGE.passed = last


def passed() -> bool:
    """Whether the guard passed on this render's last preparation: from here a rank needs only its call's ranks."""
    return bool(getattr(_STAGE, "passed", False))


def note_sampled() -> None:
    """The sampler returned on this rank: no rank needs it any more."""
    _STAGE.sampled = True


def sampled() -> bool:
    """Whether this render's sampler returned on this rank."""
    return bool(getattr(_STAGE, "sampled", False))
