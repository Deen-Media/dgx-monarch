"""When the driver first heard from the ComfyUI request a render belongs to.

``dgxm top`` puts the load and gate notices before a render into that render's
run. A request cancelled before its render leaves its notices behind, and the
next request's render would take them as its own. Each render record therefore
says when its own request was first heard from, at its first notice or at the
render's start (``request_since``). A stage that began earlier was another
request's.

The prompt id is only compared here; the time alone is published.
"""
from __future__ import annotations

import time

from .driver_spend_marks import remember
from .raising_prompt import raising_prompt_id

# Process lifetime, capped by ``remember``, oldest first: when each prompt was first heard from.
# A lost entry reads as heard from now, so a run loses stages; it never gains another request's.
_SINCE: dict[str, float] = {}


def since() -> float | None:
    """Wall time the running request was first heard from, now included; None outside a request."""
    prompt = raising_prompt_id()
    if prompt is None:
        return None
    if prompt not in _SINCE:
        remember(_SINCE, prompt, time.time())
    return _SINCE.get(prompt)
