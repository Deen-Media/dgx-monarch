"""Free the driver's own models before a model load that is still to come and will not fit.

On a pair under ``uly2``, p-h3-image's first use staged its text encoder and
prompt upsampler on the driver (about 25 GiB) before its 37.7 GiB file loaded,
since the first-use check defers an explicit preset's placement, and the head's
Worker then priced the stock load at 84.1 GiB against 74.0 available: the
ranks' load agreement offered the slab card and the check could not complete
(a release test, 2026-11-13). The same graph rendered when the model loaded
before those text models. Under ``auto`` the loader already charges those
models beside the load and refuses p-h3-image there, as before.

After the render checks pass, relief compares MemAvailable with the
Worker's stock or slab price. Stock includes the original host copy,
the settled weights at the requested dtype and the host floor. A short
price or an unread input, such as a classic bake, calls for one Worker
quote. A local Worker must confirm the shortfall before the driver frees
ComfyUI models and asks the actors to trim. Before setup, a complete
status reply proving all local stores empty can replace the quote only
when the local price is a known lower bound.

The render and the gate ask the same residency question. A matching
placement or dispatch skips relief. A failed attempt needs confirmation
from all local Workers. An unload or process stop leaves the load pending
until placement, even if a caller claims otherwise. The no-render path
passes ``weights_loaded=False`` for its pending load.

An unreadable or timed-out reply frees nothing. A busy driver, a disabled
rescue, a dual-model request, an FSDP preset, Comfy-managed residency or
a driver with no local Worker skips relief. The load agreement and each
Worker still decide whether to admit the load.

With no quote to ask, the step frees only where the price, read whole, is
short at the smallest price a fresh Worker could choose (``no_quote_floor``).
Every route by which a fresh Worker could price lower, taken from its code
(``actor/capacity_quote.price``, ``actor/store_load``, ``actor/comfy_bridge``),
and what this path does with it (the review of 2026-11-14):

- the persisted family memo under ``auto`` (``actor/store_family``): a
  vouched family is priced at slab; a family outside the vouched set reaches
  slab by no route, the load-time retry included, so stock is its floor;
- the vouched set: the same ``capacity_fit.SLAB_VOUCHED_FAMILIES`` on both
  sides;
- a family compile leaves eager: slab asked for is priced at slab, compile_dit
  on or off;
- a forced family: the Worker turns ``auto`` off and reads no memo, so it is
  stock unless slab is asked for, and the floor is at or below that;
- a loader cast: the same mapping and ``stock_load_fit``; a slab price under a
  cast makes no claim, so nothing is freed;
- a file that cannot take slab: the Worker goes stock, at or above the floor;
- ``lora_low_rss`` off: the Worker turns slab off, so stock is the floor, and a
  LoRA stack's classic bake is unread, so nothing is freed;
- comfy-managed residency and an FSDP preset: the step returns before any
  price;
- one Spark and a local mesh: the same rules, the status read covering every
  rank here;
- a capacity-rescue consent: projected into the worker args as slab asked
  for, so the floor is slab;
- the slab floor's reserve: clamped the same way on both sides;
- a setting or family it cannot place: no floor, and nothing is read or
  freed.

It rests on one agreement, as the loader's price does: the family read from
the checkpoint header here is the family the Worker detects on the live model.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from .. import box_names, capacity_reply
from ..log import get_logger
from ..transfer_utils import safe_call
from . import recycle_drain, residency_record

log = get_logger(__name__)

# A status read before setup, on the short path only (nodes/routes.py reads it at 10 s too).
_STATUS_TIMEOUT_S = 10.0


class PendingLoadShort(Exception):
    """The pending load does not fit this box now. A rescue trigger, never a refusal."""


def note_unloaded(fleet: Any = None) -> tuple | None:
    """Every rank of this fleet unloaded its models or stopped: its record empties and
    the load waits for one that completes (``residency_record.note_unloaded``)."""
    return residency_record.note_unloaded(fleet)


def all_ranks_unload(handle: Any, *args: Any, endpoint: str = "unload",
                     timeout_s: float = 600, validate: Callable[[Any], None] | None = None) -> Any:
    """Send every rank an unload (or a hard Clear VRAM) and keep the record true
    whatever comes back. Every all-rank unload goes through here.

    A validated answer empties the record. A call that raises proves nothing either way:
    a Worker drops both slots before its own cleanup can raise, one rank can
    drop while another refuses, and a call refused before it was sent dropped
    nothing. So the record then doubts every slot, and the render site credits
    only a name this box's Workers confirm (``residency_record.credit``).
    """
    try:
        replies = handle.call_all(endpoint, *args, timeout_s=timeout_s)
        if validate is not None:
            validate(replies)
    except BaseException:
        residency_record.unload_unanswered(handle)
        raise
    note_unloaded(handle)
    return replies


def reset() -> None:
    """Forget the record and the unload mark (tests only)."""
    residency_record.reset()


def model_spec(model: Any) -> dict:
    """The model spec this render dispatches, LoRA stack included: ``render_submit``
    sets ``request["model"]`` from the model only after the render-site checks
    ran, so every check that asks the Workers reads it here (``ModelSpec.request_dict``)."""
    request_dict = getattr(model, "request_dict", None)
    if callable(request_dict):
        return dict(request_dict())
    return {"unet_name": getattr(model, "unet_name", None),
            "options": dict(getattr(model, "options", None) or {}),
            "loras": list(getattr(model, "loras", None) or ())}


def credit(model: Any) -> tuple[bool, str]:
    """Ask the local ranks only if a failed load or unload, or another fleet's use, left the slot in doubt."""
    mesh = getattr(model, "mesh", None)
    return residency_record.credit(
        getattr(model, "unet_name", None), lambda: status_rows_here(mesh),
        options=getattr(model, "options", None), fleet=getattr(mesh, "handle", None))


def load_pending(model: Any, weights_loaded: bool | None) -> bool:
    """Whether the render's model load is still to come, as described above.

    The unload mark comes first: no word, the capacity check's included, can
    say a load placed what every rank has since dropped.
    """
    if residency_record.unloaded():
        return True
    if weights_loaded is not None:
        return not weights_loaded
    return not residency_record.held(getattr(model, "unet_name", None),
                                     options=getattr(model, "options", None),
                                     fleet=getattr(getattr(model, "mesh", None), "handle", None))


def workers_stop(mesh: Any, spec: dict, unet_name: str, options: Any, *,
                 sure: bool = True) -> bool:
    """Whether a Worker on this box would stop this load at its own price.

    Where the fleet completed its distributed setup: one read-only quote, the
    one the ranks' agreement reads, carrying the render's own model spec
    (``model_spec``), LoRA stack included. A
    reuse, a swap the Worker's credit covers, a rank that cannot price and a
    fleet that cannot be asked all say no. Before setup (``auto`` sets up at
    the first render) the quote cannot be asked (``mesh_setup.require_endpoint``),
    and a stopped fleet with none attached in its place has no one to ask. A
    rank that holds no model then prices no lower than the local price only
    where the caller says that price is ``sure``: every input read, and the
    smallest price any fresh Worker could choose (``no_quote_floor``). Only
    then is the answer whether every rank on this box holds none
    (``_holds_nothing``), or yes after a stop; otherwise it is no, with nothing
    read.

    It fails open: a read that raises or times out answers no, so nothing is
    freed and the render goes on. Each read is logged at DEBUG with its
    milliseconds, so a run can show what it cost.
    """
    started = time.monotonic()
    try:
        stop, read = _workers_stop(mesh, spec, unet_name, options, sure)
    except Exception as exc:
        stop, read = False, f"a read that failed ({type(exc).__name__})"
    safe_call(log.debug, "pending load: %s for %s took %.0f ms and %s the load", read,
              unet_name, (time.monotonic() - started) * 1000.0,
              "would stop" if stop else "would not stop")
    return stop


def _workers_stop(mesh: Any, spec: dict, unet_name: str, options: Any,
                  sure: bool = True) -> tuple[bool, str]:
    """``workers_stop``'s answer, and which read gave it."""
    from ..actor.capacity_quote import VERDICT_REFUSE, VERDICT_RESCUE
    from . import old_model_clear, recycle_drain

    handle = getattr(mesh, "handle", None)
    fleet = recycle_drain.attached_fleet(handle)
    unsure = ", with no quote to ask and a local price that is not a sure floor"
    if fleet is None:
        stopped = bool(getattr(handle, "teardown_complete", False))
        return (stopped and sure,
                "no fleet attached since the last one stopped" + ("" if sure else unsure))
    if getattr(fleet, "setup_key", None) is None:
        if not sure:
            return False, "before setup" + unsure
        empty = _holds_nothing(fleet) and recycle_drain.attached_fleet(handle) is fleet
        return empty, "the status read before setup"
    spec = spec if isinstance(spec, dict) else {}
    asked = old_model_clear.driver_host_answers(
        mesh, unet_name, spec.get("options", options), "cond", loras=spec.get("loras"))
    if asked is None:
        return False, "the quote, with no answer from this box"
    stop = any(getattr(row, "slot", None) == "cond"
               and getattr(row, "verdict", None) in (VERDICT_REFUSE, VERDICT_RESCUE)
               for answer in asked.mine for row in getattr(answer, "quotes", ()) or ())
    return stop, "the quote"


def _holds_nothing(fleet: Any) -> bool:
    """Whether every rank on this box reports no model in either slot.

    A status read needs no distributed setup. Any other answer, a retained
    slab, or a row that cannot be read says no.
    """
    try:
        mine = _rows_here(fleet, allow_unconfigured=True)
        return bool(mine) and all(
            row["models"]["cond"] is None and row["models"]["uncond"] is None
            and not row["models"].get("retained_failed_load_slabs") for row in mine)
    except Exception:
        return False


def _matches_actor(row: dict, index: int, world: int, independent: bool, ready: bool) -> bool:
    """The group rank identifies the setup, not which host answered."""
    if row.get("setup_in_progress") is not False or row.get("setup_cleanup_failed") is not False:
        return False
    if not _complete_store(row.get("models")):
        return False
    if not ready:
        return row["rank"] is None and row["world"] is None
    rank, size = row["rank"], row["world"]
    expected = (0, 1) if independent else (index, world)
    return type(rank) is int and type(size) is int and (rank, size) == expected


def _complete_store(models: Any) -> bool:
    """Validate the shape of ModelStore.snapshot even for a remote actor."""
    if not isinstance(models, dict) or type(models.get("failed_load_cleanup_pending")) is not bool:
        return False
    for slot in ("cond", "uncond"):
        if slot not in models:
            return False
        held = models[slot]
        if held is not None and residency_record.request_base(held) is None:
            return False
    for key in ("gpu_evicted", "cleanup_failed_slots"):
        slots = models.get(key)
        if not isinstance(slots, list) or any(item not in ("cond", "uncond") for item in slots):
            return False
    return all(type(models.get(key)) is int and models[key] >= 0
               for key in ("retained_failed_load_slabs", "retained_failed_load_resources"))


def _clean_store(models: dict) -> bool:
    return not any(models.get(key) for key in (
        "cleanup_failed_slots", "failed_load_cleanup_pending", "retained_failed_load_slabs",
        "retained_failed_load_resources"))


def _rows_here(fleet: Any, *, allow_unconfigured: bool = False) -> list:
    """Validate the whole ordered reply before selecting this box's actor positions.

    Fleet gives each actor a separate rank-zero group. Before setup a Worker
    has no group at all and can confirm only that its store is empty.
    """
    layout = box_names.actor_layout(fleet)
    stamp = capacity_reply.setup_stamp(fleet)
    rows = fleet.call_all("status", timeout_s=_STATUS_TIMEOUT_S)
    if (box_names.actor_layout(fleet) != layout or (layout.setup is None and not allow_unconfigured)
            or not isinstance(rows, list) or len(rows) != layout.world):
        return []
    independent = bool(layout.setup and layout.setup[-1] == "fleet")
    if not all(_matches_actor(row, i, layout.world, independent, layout.setup is not None)
               for i, row in enumerate(rows)):
        return []
    mine = [rows[index] for index in layout.local]
    if capacity_reply.setup_stamp(fleet) != stamp:
        return []
    if layout.setup is not None:
        # call_all preserves the ValueMesh item order. Actors on one host
        # share their group identity, so only that order separates its GPUs.
        if not all(capacity_reply.status_matches(fleet, i, rows[i]) for i in layout.local):
            return []
    return mine if all(_clean_store(row["models"]) for row in mine) else []


def status_rows_here(mesh: Any) -> list | None:
    """Only a complete status read with local Workers can settle a doubtful slot."""
    fleet = recycle_drain.attached_fleet(getattr(mesh, "handle", None))
    if fleet is None:
        return None
    rows = _rows_here(fleet)
    if recycle_drain.attached_fleet(getattr(mesh, "handle", None)) is not fleet:
        return None
    return rows or None


def _resolve_lora(name: str) -> str:
    """This box's path for a LoRA named as its loader shows it, as the Worker
    resolves it (``actor/comfy_bridge.resolve_model_path``)."""
    import folder_paths

    found = folder_paths.get_full_path("loras", name)
    if found is None:
        raise FileNotFoundError(name)
    return str(found)


def _short(fit: Any) -> bool:
    """Whether a local price was read whole and reads short."""
    return (fit is not None and bool(fit.applies) and fit.avail_bytes is not None
            and fit.avail_bytes < fit.required_bytes)


FLOOR_SLAB = "slab"
FLOOR_STOCK = "stock"


def no_quote_floor(worker_args: Any, family: object) -> str | None:
    """The price that may stand for a fresh Worker's where no quote can be asked.

    It must be the smallest price any fresh Worker could choose for this load,
    or the step would free the driver for a load the Worker admits. So this is
    a list of what is known, not of exceptions: a fresh Worker reads its
    persisted family memo (``actor/store_family.memoized_family``), and its
    ladder (``actor/capacity_quote.price``) can choose slab by more than one
    route. Anything not in the table answers None, and the step frees nothing.

    ============  ==============  ===================================  =====
    lora_low_rss  slab_weights    family                               floor
    ============  ==============  ===================================  =====
    off           any             any                                  stock
    on            False           any                                  stock
    on            True            any, compile_dit on or off           slab
    on            auto (or unset) in ``SLAB_VOUCHED_FAMILIES``         slab
    on            auto (or unset) a known family outside that set      stock
    on            anything else   (an unknown spelling)                None
    on            auto (or unset) unknown or unread                    None
    ============  ==============  ===================================  =====

    Slab needs ``lora_low_rss``: without it the Worker turns slab off
    (``actor/comfy_bridge.py``). With slab asked for, compile_dit keeps a load
    stock only for a family compile does not leave eager, which a memo may
    name, so slab stays possible. Under auto only a vouched family's memo, or
    the retry after a first stock load that found one, reaches slab; a forced
    family never does, so a known family outside the set is stock either way.
    """
    from .. import residency_mode
    from ..capacity_fit import SLAB_VOUCHED_FAMILIES

    mode = residency_mode.slab_request(worker_args, "auto")  # off wherever lora_low_rss is off
    if mode is False:
        return FLOOR_STOCK
    if mode is True:
        return FLOOR_SLAB
    if mode != "auto" or not isinstance(family, str) or family in ("", "unknown"):
        return None
    return FLOOR_SLAB if family in SLAB_VOUCHED_FAMILIES else FLOOR_STOCK


def _local_fit(path: str, options: dict, slab: bool, lora_stack: list | None,
               reserve_bytes: int) -> Any:
    """The Worker's own price function on this box, with the Worker's inputs, or
    None where an input cannot be read.

    The options go through the Worker's own mapping
    (``actor/store_detect._to_comfy_model_options``), so a loader cast is
    priced at the copy it builds. A slab load under ``lora_low_rss`` carries
    the stack and the resolver, as the Worker passes them to ``slab_load_fit``
    for the bake's memory; a LoRA it cannot read is priced as the whole
    checkpoint there (``capacity_lora_bake.lora_bake_bytes``). The credit the
    Worker takes for a stack it already holds is left out, which only raises
    this price.
    """
    from .. import capacity_fit

    try:
        from ..actor.store_detect import _to_comfy_model_options

        comfy_options = _to_comfy_model_options(options)
    except Exception:
        return None
    if slab:
        return capacity_fit.slab_load_fit(
            path, comfy_options, reserve_bytes=reserve_bytes, lora_stack=lora_stack,
            resolve_lora_path=_resolve_lora if lora_stack else None)
    return capacity_fit.stock_load_fit(path, comfy_options)


def relieve(model: Any, request: dict, *, family: str, path: str,
            weights_loaded: bool | None = None) -> None:
    """Run the driver's rescue where the pending load will not fit; never raise.

    Any fault here leaves the render to the ranks' agreement, as before.
    """
    try:
        _relieve(model, request, family=family, path=path, weights_loaded=weights_loaded)
    except Exception as exc:
        safe_call(log.debug, "pending load relief skipped (%r)", exc)


def _relieve(model: Any, request: dict, *, family: str, path: str,
             weights_loaded: bool | None) -> None:
    from .. import driver_footprint, driver_unload, mesh_safety, residency_mode
    from ..topology import declares_fsdp
    from . import loader_preflight

    mesh = getattr(model, "mesh", None)
    if (mesh_safety.env_enabled(driver_unload.DRIVER_UNLOAD_DISABLE_ENV)
            or request.get("uncond_model") is not None
            or declares_fsdp(str(getattr(mesh, "topology_preset", "auto") or "auto"))
            or not box_names.driver_has_worker(mesh)
            or not load_pending(model, weights_loaded)):
        return
    # The unload mark stays until a load completes (``residency_record``): this check
    # does not place anything, and a load it lets through may still fail.
    handle = box_names.pricing_handle(mesh)
    if driver_unload.busy_reason(handle):
        return  # the rescue keeps every model while work runs: nothing to ask for
    worker_args = dict(getattr(mesh, "worker_args", None) or {})
    if handle is not None:
        from .gate_identity import resolve_effective_worker_args

        worker_args = resolve_effective_worker_args(
            model, handle, requested_worker_args=worker_args)
    if loader_preflight._effective_slab(worker_args, family) == residency_mode.MODE_COMFY_MANAGED:
        return
    # The price the quote path tests first, the larger where the Worker could
    # take either: slab only where slab_weights is on outright, compile_dit does
    # not keep it stock and lora_low_rss leaves slab on (actor/comfy_bridge.py).
    # Under auto a vouched family is priced stock on the first load of a file,
    # from a family memo this driver cannot read.
    slab = (worker_args.get("slab_weights") is True and not worker_args.get("compile_dit")
            and worker_args.get("lora_low_rss") is not False)
    options = dict(getattr(model, "options", None) or {})
    unet_name = str(getattr(model, "unet_name", "") or "")
    spec = model_spec(model)
    loras = list(spec.get("loras") or ())
    # The Worker's policy: lora_low_rss is on unless set off (actor/comfy_bridge.py).
    low_rss = worker_args.get("lora_low_rss") is not False
    floor = no_quote_floor(worker_args, family)
    stack = loras if low_rss and loras else None
    reserve = driver_footprint.reserve_bytes(worker_args)

    def price() -> None:
        fit = _local_fit(path, options, slab, stack, reserve)
        if fit is not None and not fit.applies:
            return  # the Worker's price makes no claim here either
        # What only the Workers can price is asked of them, never read as a fit:
        # an option this price cannot map, and a stock load's LoRA stack with
        # lora_low_rss off, whose classic bake the Worker prices from its own
        # store. Under lora_low_rss the Worker's stock price takes no LoRA term
        # (actor/in_place_fallback.route returns None), so this one is whole.
        unread = fit is None or (not slab and bool(loras) and not low_rss)
        short = fit is not None and fit.avail_bytes is not None and fit.avail_bytes < fit.required_bytes
        if not unread and not short:
            return  # the local price first, so a load that fits pays no quote
        reading = (f"the pending load of {unet_name} could not be priced here" if fit is None else
                   f"the pending {'slab' if slab else 'stock'} load of {unet_name} needs "
                   f"{fit.required_bytes / 2**30:.1f} GiB"
                   f"{' before its LoRA stack' if unread else ''} and this box has "
                   f"{(fit.avail_bytes or 0) / 2**30:.1f} GiB")
        # Where no quote can be asked, only the smallest price a fresh Worker
        # could choose may stand for it, and only read whole (``no_quote_floor``).
        sure = False
        if floor is not None and not unread:
            floor_fit = (fit if (floor == FLOOR_SLAB) == slab
                         else _local_fit(path, options, floor == FLOOR_SLAB, stack, reserve))
            sure = _short(floor_fit)
        if not workers_stop(mesh, spec, unet_name, options, sure=sure):
            safe_call(log.info if short else log.debug, "pending load: %s, but no Worker on "
                      "this box would stop it, so the driver frees nothing more", reading)
            return
        raise PendingLoadShort(reading)

    try:
        # No swap: the Worker's answer above already counts what it drops.
        driver_unload.check_with_unload(
            [price], handle=handle, subject=f"the pending load of {unet_name}",
            is_refusal=lambda exc: isinstance(exc, PendingLoadShort))
    except Exception as short:
        # driver_unload hands back the trigger with what it tried added, as a
        # rewrapped StockLoadCapacityError whose cause is the trigger.
        if not isinstance(short if isinstance(short, PendingLoadShort) else short.__cause__,
                          PendingLoadShort):
            raise
        # The rescue ran out of things to free, or a render kept them: the
        # Workers' agreement decides the load, with its card or refusal.
        safe_call(log.info, "pending load: %s; the Workers' load agreement decides it", short)
