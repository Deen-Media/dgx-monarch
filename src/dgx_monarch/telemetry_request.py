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

from .driver_spend_marks import _prompt_queue, _running_task, remember
from .raising_prompt import raising_prompt_id

# Process lifetime, capped by ``remember``, oldest first: when each run of a prompt was first heard from.
# A lost entry reads as heard from now, so a run loses stages; it never gains another request's.
_SINCE: dict[str, float] = {}


def _run_key(prompt: str) -> str:
    """This run of this prompt: ComfyUI takes a client's own prompt id, so the id alone can come twice,
    and its running task's number is never used again. The id alone where the queue does not say."""
    try:
        task = _running_task(_prompt_queue(), prompt)
    except Exception:
        task = None
    return prompt if task is None else f"{prompt}\x00{task[0]}"


def since() -> float | None:
    """Wall time the running request was first heard from, now included; None outside a request."""
    prompt = raising_prompt_id()
    if prompt is None:
        return None
    key = _run_key(prompt)
    if key not in _SINCE:
        remember(_SINCE, key, time.time())
    return _SINCE.get(key)
