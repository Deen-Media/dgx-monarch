"""Read a timeout in seconds from the environment when it is used, never at import.

A value read at import with a bare ``float()`` stopped ComfyUI loading every
node of the pack when an operator wrote ``10s``, and an infinite value reached
a timed lock acquisition, which raises ``OverflowError`` where it should wait.
Here a value that is not a number reads as the default with one warning per
variable and value; a negative one reads as 0; one past the platform's longest
timed wait (``inf`` included) reads as that wait, so it waits as long as the
platform can.

Leaf module: the standard library and the pack's logger only.
"""
from __future__ import annotations

import math
import os
import threading
from collections.abc import Mapping

from .log import get_logger

log = get_logger(__name__)

# The (variable, raw value) pairs already warned about: proc lifetime, at most one per spelling.
_WARNED: set[tuple[str, str]] = set()


def seconds(name: str, default: float, environ: Mapping[str, str] | None = None) -> float:
    """``name``'s value in seconds, read now, in ``[0, threading.TIMEOUT_MAX]``."""
    source = os.environ if environ is None else environ
    raw = source.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = math.nan
    if math.isnan(value):
        if (name, str(raw)) not in _WARNED:
            _WARNED.add((name, str(raw)))
            log.warning("%s=%r is not a number of seconds; using %g s", name, raw, default)
        return float(default)
    return min(max(0.0, value), threading.TIMEOUT_MAX)
