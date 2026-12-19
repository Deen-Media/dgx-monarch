"""What the UNET loader charged for each spend of a prompt, so the driver spend price does not charge it twice.

Where the loader's graph price admits a prompt at the loader site on a graph it
read, ``graph_load_price.note_admitted`` records here, per (prompt id, term),
the figure it charged: the guide encode at the room the loader held for the
encode's window (the larger of the guide and the activations, or both), the
reference encode, and each driver load node's files, by node id, where no
held-model credit took them. ``driver_spend_price`` steps aside for a spend
charged at a figure at least its own, and prices every other spend live: a
spend charged at 0 (a guide on a checkpoint whose family the loader could not
read, another family's loader in a mixed graph, a load the held-model credit
took) is priced at the node.

A mark is keyed by ComfyUI's running task counter as well as the prompt id
(``queue_key``): ComfyUI takes a client's own prompt id, checking only its
form, and the queue item's number is the client's priority, so a client that
sends both again must not find the first queue's marks on the second. Where the
counter cannot be read, no mark matches and every spend prices live.
"""
from __future__ import annotations

import itertools
import sys
import threading
from collections.abc import Mapping
from typing import Any

GUIDE_TERM = "guide"
REFERENCE_TERM = "reference"
_LIMIT = 512
_LOCK = threading.Lock()
# Session lifetime, capped at _LIMIT, oldest first: what the loader charged per
# (prompt id, term). A lost entry prices a spend the loader held; it never
# skips one.
_CHARGED: dict[str, int] = {}
# Process lifetime: the next number of a queue key whose task counter could not be read (queue_key).
_UNREAD = itertools.count()


def remember(store: dict, key: str, value: Any) -> None:
    """Insert into a capped, insertion-ordered store, oldest entry evicted first."""
    with _LOCK:
        store[key] = value
        while len(store) > _LIMIT:
            store.pop(next(iter(store)), None)


def node_term(node_id: object) -> str:
    """The term a driver load node is recorded under."""
    return f"node\x00{node_id}"


def running_item(prompt_id: str | None) -> Any:
    """ComfyUI's running queue item, (number, prompt id, prompt, ...), for this prompt id; None where none is.

    ``PromptQueue.get`` puts the item in ``currently_running`` before the executor runs it, and
    only ``task_done`` takes it out.
    """
    if not prompt_id:
        return None
    try:
        server = sys.modules.get("server")
        queue = getattr(getattr(getattr(server, "PromptServer", None), "instance", None), "prompt_queue", None)
        if queue is None:
            return None
        running, _queued = queue.get_current_queue_volatile()
        return next((item for item in running if len(item) > 2 and item[1] == prompt_id), None)
    except Exception:
        return None


def _running_task_id(queue: Any, prompt_id: str) -> str | None:
    """ComfyUI's server-assigned task counter key for this running prompt, or None."""
    currently_running = getattr(queue, "currently_running", None)
    if not isinstance(currently_running, Mapping):
        return None
    mutex = getattr(queue, "mutex", None)
    if mutex is not None and hasattr(mutex, "__enter__"):
        with mutex:
            entries = list(currently_running.items())
    else:
        entries = list(currently_running.items())
    for task_id, item in entries:
        if isinstance(item, (list, tuple)) and len(item) > 2 and item[1] == prompt_id:
            return f"task:{task_id}"
    return None


def queue_key(prompt_id: str) -> str:
    """This execution of this prompt: its id and ComfyUI's running task counter.

    ``PromptQueue.currently_running`` keys the running item by the counter
    ``PromptQueue.get`` assigns, which a process never reuses, so two
    executions that reuse both a client's prompt id and its priority number
    get two keys. Where that counter cannot be read the key is one no later
    call returns, so no mark and no price record can match it: every spend
    then prices live, and a sampler prices its queue again. That costs a second
    price; it never skips one. The queue item's number is no fallback: a client
    chooses it, as it chooses the prompt id.
    """
    if prompt_id:
        try:
            server = sys.modules.get("server")
            queue = getattr(getattr(getattr(server, "PromptServer", None), "instance", None), "prompt_queue", None)
            if queue is not None:
                task_key = _running_task_id(queue, prompt_id)
                if task_key is not None:
                    return f"{prompt_id}\x00{task_key}"
        except Exception:
            pass
    return f"{prompt_id}\x00unread:{next(_UNREAD)}"


def _key(prompt_id: str, term: str) -> str:
    return f"{queue_key(prompt_id)}\x00{term}"


def load_bytes(inputs: Mapping[str, Any], class_type: str = "") -> int:
    """What the loader charges for a driver node's inputs: text encoders at the loader's ratio, models
    as ``driver_model_charge`` reads them."""
    from .nodes import loader_graph as lg
    from .nodes.driver_model_charge import driver_model_bytes

    te = model = 0
    for key, value in inputs.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value:
            continue
        if key.startswith(lg._TE_NAME_KEYS):
            te += lg._artifact_bytes(lg._TE_FOLDERS, value)
        elif key in lg._DRIVER_MODEL_KEYS:
            model += driver_model_bytes(class_type, key, value)
    return int(te * lg.TE_RESIDENT_RATIO) + model


def note_charged(prompt_id: str, terms: Any, prompt: object) -> None:
    """Record what an admitting loader charged for each spend of this prompt."""
    if getattr(terms, "guide_bytes", 0):
        record(prompt_id, GUIDE_TERM, int(terms.encode_and_render_bytes))
    if getattr(terms, "ref_bytes", 0):
        record(prompt_id, REFERENCE_TERM, int(terms.ref_bytes))
    if getattr(terms, "credited", True) or not isinstance(prompt, Mapping):
        return  # a held-model credit took the loads, at a figure no file names
    from .nodes.graph_live import live_nodes

    live = live_nodes(prompt)
    for node_id, node in prompt.items():
        if (str(node_id) in live and isinstance(node, Mapping)
                and not str(node.get("class_type", "")).startswith("DGXMonarch")):
            figure = load_bytes(node.get("inputs") or {}, str(node.get("class_type", "")))
            if figure:
                record(prompt_id, node_term(node_id), figure)


def record(prompt_id: str, term: str, figure: int) -> None:
    """Keep the larger figure the loader charged for this term in this queue of this prompt."""
    key = _key(prompt_id, term)
    remember(_CHARGED, key, max(figure, _CHARGED.get(key, 0)))


def charged(prompt_id: str, term: str) -> int:
    """What the loader charged for this term in this queue of this prompt; 0 where it charged nothing."""
    return _CHARGED.get(_key(prompt_id, term), 0)
