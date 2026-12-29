"""The prompt a consent card is raised for.

A pending card names the prompt whose refusal raised it, so that an automatic
client of the driver acts only on a card of its own prompt. The id comes from
ComfyUI's executing context, which is set around the node that is running.

A refusal raised on a thread that context does not reach (a mesh call's own
thread) finds none there. ``PromptServer.last_prompt_id`` cannot stand in by
itself: ComfyUI sets it when a prompt starts and never clears it, so it names
the last prompt long after that prompt ended. It is taken only while the
queue shows that prompt running and no other: where a ComfyUI runs several
prompts at once, the one started last need not be the one that raised the
card. A card raised while nothing runs, or while more than one prompt does
and the context names none, names no prompt.

The same queue item says which output nodes ComfyUI runs (``asked_outputs``).
"""
from __future__ import annotations

import sys
from collections.abc import Collection


def _sole_running_prompt(instance: object) -> str | None:
    """The id of the one prompt ComfyUI's queue shows running, or None for none or several."""
    try:
        queue = getattr(instance, "prompt_queue", None)
        if queue is None:
            return None
        running, _queued = queue.get_current_queue_volatile()
        ids = [item[1] for item in running if len(item) > 1]
    except Exception:
        return None
    return ids[0] if len(ids) == 1 and isinstance(ids[0], str) else None


def asked_outputs(node_ids: Collection[str]) -> list[frozenset[str]]:
    """The output nodes ComfyUI was asked to run for the prompt now executing, one set a queue item.

    A queue item is (number, prompt id, prompt, extra data, outputs to execute, ...).
    The last one named leaves out an output that failed validation and, where the
    page asked for some output nodes only, every other. ``node_ids`` are the nodes
    of the graph the caller holds: an item over another graph does not count. Two
    items of one id run at once where a client chose the id twice. Empty where the
    queue cannot be read.
    """
    prompt_id = raising_prompt_id()
    instance = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
    if prompt_id is None or instance is None:
        return []
    found = []
    try:
        running, _queued = instance.prompt_queue.get_current_queue_volatile()
        for item in running:
            if len(item) > 4 and item[1] == prompt_id and {str(key) for key in item[2]} == set(node_ids):
                outputs = frozenset(str(key) for key in item[4])
                if not outputs or not outputs <= set(node_ids):
                    return []
                found.append(outputs)
    except Exception:
        return []
    return found


def raising_prompt_id() -> str | None:
    """The id of the prompt now executing on this driver, or None where none can be named."""
    try:
        from comfy_execution.utils import get_executing_context

        context = get_executing_context()
    except Exception:
        context = None
    prompt_id = getattr(context, "prompt_id", None)
    if isinstance(prompt_id, str) and prompt_id:
        return prompt_id
    instance = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
    last = getattr(instance, "last_prompt_id", None)
    if isinstance(last, str) and last and _sole_running_prompt(instance) == last:
        return last
    return None
