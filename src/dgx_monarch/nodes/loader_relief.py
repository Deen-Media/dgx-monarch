"""What the driver host gets back before a load, tried before the loader refuses.

The loader preflight (``nodes/loader_preflight.py``) prices a DiT against the
driver host's MemAvailable as it reads now. When that price does not fit, this
module asks what the box will have at the moment of the load, before any card
is raised:

1. **The swap credit.** The Workers on the driver host answer the agreement's
   own quote, and where the load replaces a stock resident in its own slot the
   store drops that model first, so its copy counts as available: only what
   the Worker's own price credited, and only where this price charges the
   DiT's load (``swap_credit.py`` holds the rule). A deferred load must also leave room
   for the graph's driver models beside the old model, because they load on
   the driver before the first render drops it. In a dual-model graph the
   credit leaves the room the other slot's load takes (``other_slot_loads``).
   ``DGXM_DISABLE_SWAP_CREDIT=1`` turns this step off; the unload's switch
   does not, since the credit is a price and not a rescue.
2. **ComfyUI's own models on this host.** If the credit does not make room,
   the driver unloads what ComfyUI holds here, as the render-site checks do
   before they refuse (``driver_unload.py``): ComfyUI reloads each on demand.
   Never while a render is running in this driver, and never twice for one
   load. The loader then prices the whole load again from a fresh reading,
   with the graph's driver models charged whole, since none of them is held
   any more. The loader's price already counts held models against this
   graph's own (``loader_graph.credited_terms``), so the unload makes room
   only by what ComfyUI held beyond them: another graph's larger encoder. At
   a render site the encodes have run, so the price keeps those models out
   of the DiT's load window (``graph_load_price.load_window_models``), and
   there the unload makes room by all it frees.
   Where ComfyUI holds no model the same step still returns the allocator's
   cached blocks, and the load is priced again if the reading rose: the
   driver's ComfyUI keeps that cache for longer since its free-memory reading
   follows MemAvailable (``driver_uma_memory.py``), and on the driver host it
   counts against the Worker's load.

Every step is read-only or ComfyUI's own unload, and none clears a Worker:
the Worker drops the model it replaces as it always did. A fault anywhere means
no relief and the loader's own refusal. The refusal that still stands says
what was counted, and the Old model in the way card is weighed against the
uncredited price, because a cleared box holds no copy to drop
(``old_model_clear.loader_offer``).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .. import driver_unload, mesh_safety, old_model, swap_credit
from ..log import get_logger
from ..memory_amounts import reported_shortfall_gib
from ..mesh_runtime import fleet_key
from . import graph_load_price, loader_graph, old_model_clear
from .graph_live import live_nodes

log = get_logger(__name__)

_GIB = 2 ** 30
# A released allocator cache is priced again only where it moves the reading
# a refusal prints, a tenth of a GiB.
_CACHE_WORTH_BYTES = _GIB // 10
UNASKED = old_model_clear.UNASKED


def _gib(value: float) -> str:
    return f"{value / _GIB:.1f}"


@dataclass(frozen=True, slots=True)
class Relief:
    """What was counted for one load, and whether it fits with it."""

    fits: bool = False
    credit: swap_credit.SwapCredit = swap_credit.NONE
    # The driver host's Worker answers, for the card: ``UNASKED`` when nobody asked.
    asked: Any = UNASKED
    # After the credit: what the worst window is still short by, and what the
    # graph's driver models are short by beside the old model, before the drop.
    short_bytes: int = 0
    beside_short_bytes: int = 0
    box: str = ""
    # ComfyUI's models were unloaded just now: the loader prices the load again.
    unloaded: driver_unload.Unloaded | None = None
    # Why the driver kept ComfyUI's models although the load does not fit.
    kept: str = ""
    # An explicit preset: the load is eager unless one of nodes/loaders.py's reasons
    # defers it, so the driver models were checked beside the old model in case it waits.
    may_wait: bool = False
    # Local to the loader call. A refused price may still supply a remedy.
    current: Callable[[], bool] | None = None

    def checked(self) -> Relief:
        if self.current is not None and not self.current():
            # None means a spent question. UNASKED would ask again.
            return Relief(asked=None, unloaded=self.unloaded, kept=self.kept)
        return self

    def sentence(self, unet_name: str, unloaded: driver_unload.Unloaded | None = None) -> str:
        """What a refusal that still stands says was counted and freed, with a leading space."""
        parts = []
        if self.credit:
            old = old_model.display_name(self.credit.dropped) or "the old model"
            new = old_model.display_name(unet_name)
            freed = (f"The Worker on {self.box} drops {old} before this load, which frees at "
                     f"least {self.credit.gib} GiB{self.credit.note}")
            first = ("But this load may wait for the first render (an identity ceremony, a second diffusion "
                     "model, an attention kernel's waiver check or a Qwen Image 2.1 Cache node can defer "
                     "it), and this graph's driver models then "
                     f"load first, beside {old}" if self.may_wait else
                     f"But this graph's driver models load first, beside {old}")
            parts.append(
                f"{freed}, and {new} is still {reported_shortfall_gib(self.short_bytes)} GiB short after that."
                if self.short_bytes else
                f"{freed}, and that would make room for {new}. {first}, and they are "
                f"{reported_shortfall_gib(self.beside_short_bytes)} GiB short.")
        if unloaded is not None:
            parts.append(unloaded.refusal_sentence())
        elif self.kept:
            parts.append(self.kept)
        return "".join(f" {part}" for part in parts)


NONE = Relief()
# Read-only after import: the node classes that load a DiT on the Workers, and
# the slot each loads into.
_SLOT_OF_LOADER = {"DGXMonarchUNETLoader": "cond", "DGXMonarchUncondUNETLoader": "uncond"}


def other_slot_loads(prompt: Any, slot: str) -> list[dict[str, Any]] | None:
    """The DiT loads this graph makes into the other slot, as quote specs.

    Empty for a graph with none, and None when one is there and its checkpoint
    is not a plain name in the graph (a linked input), so nothing can be asked.
    Only the nodes ComfyUI will run are read, by the walk the graph price uses
    (``graph_live.live_nodes``): a loader behind a lazy switch's unselected
    branch, or one nothing consumes, never loads and takes no room. A slot
    holds one model, so two live loaders of one model are one load, asked
    once; two of different models load in turn, the slot keeping the last to
    run, and _less_the_other_slot asks each on its own.
    """
    specs: list[dict[str, Any]] = []
    if not isinstance(prompt, Mapping):
        return specs
    live = live_nodes(prompt)
    for key, node in prompt.items():
        if str(key) not in live or not isinstance(node, Mapping):
            continue
        other = _SLOT_OF_LOADER.get(str(node.get("class_type", "")))
        if other is None or other == slot:
            continue
        inputs = node.get("inputs")
        name = inputs.get("unet_name") if isinstance(inputs, Mapping) else None
        if not isinstance(inputs, Mapping) or not isinstance(name, str) or not name:
            return None
        dtype = inputs.get("weight_dtype")
        options = {"weight_dtype": dtype} if isinstance(dtype, str) and dtype != "default" else {}
        spec = {"unet_name": name, "options": options, "loras": [], "slot": other}
        if spec not in specs:
            specs.append(spec)
    return specs


def _less_the_other_slot(credit: swap_credit.SwapCredit, mesh: Any, own: dict[str, Any],
                         others: list[dict[str, Any]] | None) -> swap_credit.SwapCredit:
    """``credit`` less what the graph's loads into the other slot add to this host.

    Each price here charges one DiT alone, so a credit for its slot must leave
    the room the other slot's load takes (``swap_credit.growth``). The Workers
    are asked once more, with this load and the others in one question as the
    sample-time agreement asks it, so a rank that holds one slot only answers
    for that slot. No answer, or a load that cannot be read, means no credit
    and the price as it was.
    """
    if not credit or others == []:
        return credit
    left = swap_credit.NONE
    # One question per model the other slot takes, each asking every slot once:
    # the slot holds one at a time, so the largest growth is the one set aside.
    # The first unanswered question already means no credit, so none after it is asked.
    answered: list[Any] = []
    for other in others or ():
        answer = old_model_clear.driver_host_answers(
            mesh, own["unet_name"], own["options"], own["slot"], loras=own["loras"], beside=[other])
        if answer is None:
            break
        answered.append(answer)
    asked = answered[0] if others and len(answered) == len(others) else None
    if asked is not None:
        # Only cfg2 can run one model a rank (dm-cfg2). Under any other explicit
        # preset every rank loads both, whatever topology the fleet last held.
        every = str(getattr(mesh, "topology_preset", "auto") or "auto") not in ("auto", "cfg2")
        left = swap_credit.from_answers(asked.mine, own["slot"], box=credit.box)
        for slot in sorted({spec["slot"] for spec in others or ()}):
            grows = [swap_credit.growth(answer.mine, slot, every_rank=every)
                     for answer, spec in zip(answered, others or (), strict=True) if spec["slot"] == slot]
            known = [grow for grow in grows if grow is not None]
            left = swap_credit.less(left, max(known) if len(known) == len(grows) else None)
    if not left:
        log.info("the drop of %s is not counted for %s, because this graph also loads a model "
                 "into the other slot and that load %s", credit.dropped or "the old model",
                 own["unet_name"], "takes the room the drop frees" if asked is not None
                 else "could not be priced")
    return left


def _unload_driver_models(mesh: Any) -> tuple[driver_unload.Unloaded | None, str]:
    """Unload what ComfyUI holds on this host and release its allocator cache, or say why the driver kept them."""
    if mesh_safety.env_enabled(driver_unload.DRIVER_UNLOAD_DISABLE_ENV):
        return None, ""
    mm = driver_unload.comfy_model_management()
    if mm is None:
        return None, ""
    held = driver_unload.held_models(mm)
    busy = driver_unload.busy_reason(getattr(mesh, "handle", None))
    if busy:
        count = len(held)
        return None, "" if not held else (
            f"The driver did not unload the {count} model{'' if count == 1 else 's'} "
            f"ComfyUI holds on this host before refusing, because {busy}; queue again "
            "once that work ends.")
    # ComfyUI's own /free sequence. With no model held it still returns the
    # allocator's cached blocks, which the driver's ComfyUI keeps for longer
    # since its free-memory reading follows MemAvailable (driver_uma_memory.py).
    # It empties the loader's charge memo where a model left (driver_unload.unload).
    outcome = driver_unload.unload(mm, held)
    if outcome.names:
        return outcome, ""
    # No model left ComfyUI: worth a second price only where the released cache shows in the reading.
    return (outcome if outcome.gain >= _CACHE_WORTH_BYTES else None), ""


def quote_guard(mesh: Any) -> Callable[[], bool]:
    """Check the live fleet again at consumption, without another Worker call."""
    from .. import box_names, capacity_reply
    from . import recycle_drain, residency_record

    def state() -> tuple | None:
        try:
            handle = recycle_drain.attached_fleet(getattr(mesh, "handle", None))
            if handle is not None and getattr(handle, "workers", None) is not None and handle.setup_key is not None:
                return id(handle), capacity_reply.setup_stamp(handle), box_names.actor_layout(handle), residency_record.drops()
        except Exception:
            pass  # no trustworthy quote on an incomplete or retiring fleet
        return None

    before = state()
    return lambda: before is not None and before == state()


def _consistent_swap(row: Any, requested: str) -> bool:
    """Stock drop bytes and the clear's resident must describe the same copy."""
    if row.would_load != "swap":
        return True
    block = row.measured
    if not isinstance(block, dict) or not block:
        return not row.priced and block is None
    if row.priced and any(type(block.get(key)) is not int or block[key] < 0
                          for key in ("required_bytes", "mem_available_bytes")):
        return False
    if "dropped" not in block and "credit_bytes" not in block:
        return True  # a clear can help where no drop was credited
    size = block.get("credit_bytes")
    name = block.get("dropped")
    held = row.resident_bytes.get(row.slot)
    if (type(size) is not int or size <= 0 or type(held) is not int or held <= 0
            or row.holds_resident.get(row.slot) != "stock"):
        return False
    if "dropped" not in block:
        # A stack change can credit a base it keeps. Only the independently
        # measured resident contributes to the gain, never that stack credit.
        return old_model.changes_in_place(row, requested)
    return isinstance(name, str) and bool(name) and row.resident_names.get(row.slot) == name and held == size


def _ask(mesh: Any, name: str, options: Any, slot: str) -> Relief:
    from . import residency_record

    same_group = quote_guard(mesh)
    same_store = residency_record.store_guard()
    asked = old_model_clear.driver_host_answers(mesh, name, options, slot)
    if asked is None or not all(_consistent_swap(row, name) for answer in asked.mine for row in answer.quotes):
        return Relief(asked=None)
    valid = True

    def current() -> bool:
        nonlocal valid
        valid = valid and same_group() and same_store()
        return valid

    return Relief(asked=asked, current=current).checked()


def held_after_refusal(relief: Relief, mesh: Any, name: str, options: Any, slot: str, *,
                       windows: tuple, keep: Iterable[str], window: str, message: Callable[[], str]) -> str:
    """Keep the original question through the last clear decision, even without a credit."""
    if relief.asked is UNASKED:
        relief = _ask(mesh, name, options, slot)
    relief = relief.checked()
    if relief.asked is None:
        return ""
    offer = old_model_clear.loader_offer(mesh, name, options, windows=windows, keep=keep,
                                         window=window, asked=relief.asked, credit=relief.credit)
    if offer is None or relief.checked().asked is None:
        return ""
    if offer.helps:
        old_model_clear.refuse_at_loader(offer, message(), current=relief.current)
        return ""
    text = old_model_clear.held_text(offer)
    return f" {text}" if relief.checked().asked is not None else ""


def relieve(shape: Any, windows: Callable[[Any], tuple[Any, ...]], *, mesh: Any,
            unet_name: str, options: Any, slot: str,
            tried: driver_unload.Unloaded | None = None, prompt: Any = None,
            stack: int = 0) -> Relief:
    """Count, then free, what the box gets back before this load; never raises.

    ``shape`` is the loader's own (``loader_preflight._Shape``) and ``windows``
    prices one. ``slot`` is the slot the load goes into; with none known the
    Workers are not asked and nothing is credited. ``tried`` is the unload an
    earlier pass of this load made, so it is not made again. A result with
    ``unloaded`` set tells the loader to price the load again from the start.

    ``stack`` is the driver models this graph still has to build
    (``graph_load_price.load_window_models``). The Worker drops the old model
    when it loads the new one. An eager load does that at the loader node. A
    deferred load does it at the first render, after the driver has built the
    graph's text encoder and VAEs beside the old model. Under ``auto`` the
    load is deferred and ``shape`` already says so. Under an explicit preset
    it is eager unless one of five reasons defers it
    (``nodes/loaders.py``), which is decided after this price, on the live
    fleet. So there the credit must hold both ways: the load is priced as a
    deferred one, and ``stack`` must fit beside the old model on the reading
    as it is, with no credit.
    """
    relief = NONE
    try:
        # A price that reads the weights as resident (the loader's memo, or a
        # first Worker on another box) charges no load, so it has no drop to count.
        pending = (slot and not mesh_safety.env_enabled(swap_credit.DISABLE_ENV)
                   and any(window.weight_bytes for window in windows(shape)))
        if pending:
            relief = _ask(mesh, unet_name, options, slot)
        asked, current = relief.asked, relief.current
        box = graph_load_price.driver_box(mesh)
        credit = (swap_credit.from_answers(asked.mine, slot, box=box)
                  if pending and asked is not None else swap_credit.NONE)
        relief = replace(relief, box=box)
        credit = _less_the_other_slot(
            credit, mesh, {"unet_name": unet_name, "options": options, "loras": [], "slot": slot},
            other_slot_loads(prompt, slot))
        if credit and current is not None and current():
            # What the driver builds before the drop if the load waits for the first render.
            waits = max(int(shape.load_stack_bytes), int(stack))
            priced = windows(replace(shape, mem_available=shape.mem_available + credit.bytes,
                                     load_stack_bytes=waits))
            short = max((window.shortfall for window in priced
                         if not graph_load_price.fits_box(window)), default=0)
            # A deferred load: the driver builds this graph's models before the
            # first render, while the Worker still holds the old model.
            beside = max(shape.floor_reserve + waits - shape.mem_available, 0)
            if current():
                relief = Relief(fits=not short and not beside, credit=credit, asked=asked, current=current,
                                short_bytes=short, beside_short_bytes=beside, box=box,
                                may_wait=waits > shape.load_stack_bytes)
        if relief.fits or tried is not None:
            return relief.checked()
        unloaded, kept = _unload_driver_models(mesh)
        return replace(relief, unloaded=unloaded, kept=kept).checked()
    except Exception as exc:
        log.info("loader preflight could not count what the driver host gets back before "
                 "this load (%r); its own price stands", exc)
        return Relief(asked=None)


def memo_fleet(fleet: Any) -> str:
    """The end of a loader memo's key: the fleet that took the load, by its handle or
    its cache key; empty for one that names no configuration."""
    key = fleet_key(fleet)
    return "" if key is None else f"\x00{key!r}"


def forget(cleared: dict[str, None], fleet: Any, unet_name: str | None = None) -> None:
    """Drop what the loader memo credits to this fleet, of one file or of all.

    Another attached fleet keeps its own. An entry with no fleet goes with any of them,
    and a fleet that names no configuration takes every entry: a lost one only charges again.
    """
    mine = memo_fleet(fleet)
    with loader_graph._MEMO_LOCK:
        for key in list(cleared):
            if ((unet_name is None or key.split("\x00", 1)[0] == unet_name)
                    and (key.endswith(mine) or "\x00(" not in key)):
                cleared.pop(key, None)


def admitted(relief: Relief, cleared: dict[str, None], unet_name: str, mem_available: int,
             unloaded: driver_unload.Unloaded | None = None, fleet: Any = None) -> None:
    """Record a load the relief let through: a journal line for an unload that
    made the room, and for a credit one more, with the dropped model's "already
    loaded" memo forgotten for this fleet, since its Worker no longer holds it."""
    if unloaded is not None:
        log.info(unloaded.log_line(unet_name))
    if not relief.fits:
        return
    dropped = relief.credit.dropped
    if dropped:
        forget(cleared, fleet, dropped)
    log.info(
        "loader footprint preflight: %s fits on %s once the Worker there drops %s, which "
        "frees at least %s GiB%s; MemAvailable read %s GiB",
        unet_name, relief.box, old_model.display_name(dropped) or "the old model",
        relief.credit.gib, relief.credit.note, _gib(mem_available))


def render_credit(model: Any, request: Any) -> swap_credit.SwapCredit:
    """The swap credit for a render whose DiT load is still pending; never raises.

    The render-site prices for a pending load read it through
    ``driver_unload.check_with_unload``. The question carries the model's own
    spec, LoRA stack included (``pending_load_relief.model_spec``: no request
    carries it while these checks run), so the Worker's answer is the one its
    sample-time agreement will give.
    """
    from . import pending_load_relief

    try:
        mesh = getattr(model, "mesh", None)
        spec = pending_load_relief.model_spec(model)
        if (mesh is None or not spec.get("unet_name")
                or mesh_safety.env_enabled(swap_credit.DISABLE_ENV)):
            return swap_credit.NONE
        name = str(spec["unet_name"])
        current = quote_guard(mesh)
        asked = old_model_clear.driver_host_answers(
            mesh, name, spec.get("options"), "cond", loras=spec.get("loras"))
        if asked is None:
            return swap_credit.NONE
        credit = swap_credit.from_answers(asked.mine, "cond", box=graph_load_price.driver_box(mesh))
        # A dual-model guider's second DiT, as the request carries it.
        uncond = request.get("uncond_model") if isinstance(request, dict) else None
        others: list[dict[str, Any]] | None = [] if uncond is None else None
        if isinstance(uncond, dict) and isinstance(uncond.get("unet_name"), str) and uncond["unet_name"]:
            others = [{"unet_name": uncond["unet_name"], "options": uncond.get("options"),
                       "loras": uncond.get("loras") or [], "slot": "uncond"}]
        own = {"unet_name": name, "options": spec.get("options"),
               "loras": spec.get("loras") or [], "slot": "cond"}
        credit = _less_the_other_slot(credit, mesh, own, others)
        return credit if current() else swap_credit.NONE
    except Exception as exc:
        log.info("render preflight could not count what the driver host gets back before "
                 "this load (%r); its own price stands", exc)
        return swap_credit.NONE
