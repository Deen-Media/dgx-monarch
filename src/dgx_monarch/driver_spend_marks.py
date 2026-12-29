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

Nor does a mark count once another prompt runs beside this one, which ComfyUI's
``--max-concurrent-workflows`` above 1 allows while this one waits on an async
node: the loader priced the memory it found, and the other prompt has had the
turn since. A price taken after that prompt has ended counts again.
"""
from __future__ import annotations

import contextlib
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
# Session lifetime, capped at _LIMIT, oldest first: the runs that asked for a key while another prompt
# ran beside them. A lost entry credits a DiT its loader admitted as placed (requeue_price); it skips no price.
_OVERLAPPED: dict[str, None] = {}
# Process lifetime: the next number of a queue key that must match no other (queue_key).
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


def _prompt_queue() -> Any:
    """ComfyUI's prompt queue, or None where this process runs no server."""
    server = sys.modules.get("server")
    return getattr(getattr(getattr(server, "PromptServer", None), "instance", None), "prompt_queue", None)


def running_item(prompt_id: str | None, node: str = "") -> Any:
    """ComfyUI's running queue item, (number, prompt id, prompt, ...), for this prompt id; None where none is.

    ``PromptQueue.get`` puts the item in ``currently_running`` before the executor runs it, and
    only ``task_done`` takes it out. A client can have one id in flight twice, and a node's context
    names the id alone: then the newest run whose graph holds ``node``, else the newest.
    """
    if not prompt_id:
        return None
    try:
        queue = _prompt_queue()
        if queue is None:
            return None
        running, _queued = queue.get_current_queue_volatile()
        found = [item for item in running if len(item) > 2 and item[1] == prompt_id]
        holding = [item for item in found if isinstance(item[2], Mapping) and node in item[2]]
        return next(reversed(holding or found), None)
    except Exception:
        return None


def _running_tasks(queue: Any, prompt_id: str) -> tuple[list[Any], int, Any]:
    """The task ids of every run of this prompt in flight, oldest first, how many prompts run, and the counter."""
    currently_running = getattr(queue, "currently_running", None)
    if not isinstance(currently_running, Mapping):
        return [], 0, None
    mutex = getattr(queue, "mutex", None)
    with mutex if mutex is not None and hasattr(mutex, "__enter__") else contextlib.nullcontext():
        entries, following = list(currently_running.items()), getattr(queue, "task_counter", None)
    return ([task_id for task_id, item in entries
             if isinstance(item, (list, tuple)) and len(item) > 2 and item[1] == prompt_id], len(entries), following)


def _running_task(queue: Any, prompt_id: str) -> tuple[Any, bool | None, int | None] | None:
    """ComfyUI's task id for this running prompt, whether it has run alone since it started, and, where it is
    alone now, the counter's next number, which moves when any prompt starts.

    None where the queue shows no such prompt, and in a place where it does not say.

    ``PromptQueue.get`` gives each prompt the counter and adds one, so a prompt has run alone
    where it is the only one running and the counter stands one past its own. A prompt still
    queued has taken no counter; one that started counts as having run. With one id in flight
    twice nothing says which run asks: the newest is named, so that no run takes for its own
    what an older one was first with.
    """
    tasks, running, following = _running_tasks(queue, prompt_id)
    if not tasks:
        return None
    if running > 1:
        return tasks[-1], False, None
    if not isinstance(following, int):
        return tasks[-1], None, None
    return tasks[-1], following == tasks[-1] + 1, following


def void_reason(prompt_id: str | None) -> str:
    """Why what the loader priced for this prompt may not count; "" where it is alone now and asked for
    no key while another ran.

    A prompt that started first and has ended is gone from the queue, so ``queue_key`` remembers the overlap.
    One that asked for no key meanwhile reads as a re-queue does (docs/DESIGN.md section 5.9).
    """
    try:
        task = _running_task(_prompt_queue(), prompt_id) if prompt_id else None
    except Exception:
        task = None
    if task is None or task[1] is None:
        return "ComfyUI's queue does not say whether another prompt ran beside this one"
    alone = task[1] and f"{prompt_id}\x00{task[0]}" not in _OVERLAPPED
    return "" if alone else "another prompt ran beside this one"


def queue_key(prompt_id: str) -> str:
    """This execution of this prompt while no other starts: its id, its task id and the counter's next number.

    ``PromptQueue.currently_running`` keys the running item by the counter
    ``PromptQueue.get`` assigns, which a process never reuses, so two
    executions that reuse both a client's prompt id and its priority number
    get two keys. A prompt that starts moves the counter, so what was priced
    before it matches no key after it, and a price taken once it has ended
    counts. Where the counter cannot be read, or another prompt is in flight,
    the key is one no later call returns, so no mark and no price record can
    match it: every spend then prices live, and a sampler prices its queue
    again. That costs a second price; it never skips one. The
    queue item's number is no fallback: a client chooses it, as it chooses the
    prompt id.
    """
    if prompt_id:
        try:
            queue = _prompt_queue()
            task = _running_task(queue, prompt_id)
            if task is not None and task[2] is not None:
                return f"{prompt_id}\x00task:{task[0]}:{task[2]}"
            if task is not None and task[1] is False:
                # Every run of this id: which of two asked cannot be read, and both ran beside another.
                for task_id in _running_tasks(queue, prompt_id)[0]:
                    remember(_OVERLAPPED, f"{prompt_id}\x00{task_id}", None)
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


def why_live(prompt_id: str | None) -> str:
    """Why a spend of this prompt is priced where it happens, for its refusal."""
    from .nodes import graph_load_price

    if prompt_id is not None and graph_load_price.priced_any_this_prompt(prompt_id):
        return "This graph was priced for this prompt, but that price did not charge this at its size."
    void = void_reason(prompt_id)
    if void:
        return f"{void[0].upper()}{void[1:]}, so what the UNET Loader priced does not count here."
    return ("The UNET Loader has not priced this prompt: ComfyUI kept its output from an earlier queue, "
            "or runs this node before it.")
