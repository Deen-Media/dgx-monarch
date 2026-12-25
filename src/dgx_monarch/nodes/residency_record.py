"""What the driver knows the Workers on its own box hold in each model slot.

Every check that credits a DiT as already loaded reads this one record: the
render-site checks (the driver footprint, MiniMax H3, and the reference and pose
checks), the gate's capacity stop and the pre-load relief
(``pending_load_relief.load_pending``). It describes this box's ranks, since
those checks price this box's memory, and each reads the slot its model loads
into (the conditional one), since a Worker never serves a load from the other.
Two cluster files keep two fleets attached in one session, each with its own slots, so every
load, price and unload names its fleet; the drain after a stopped one means the last named.

A slot is written only at a load or dispatch boundary, and nowhere before:

- ``placed``: a load into the slot completed (``loading`` enters before
  the loader's eager ``call_all``, ``compute_sigmas``, and the no-render load);
- ``dispatched``: a render's sample is dispatched (``render_submit`` records
  the token before ``submit_sample``, Fleet at the first local job of a wave).
  A Fleet wave waits for local coverage before granting credit. A collective
  names its checkpoint from dispatch onward, in flight, and drops the prior
  name: a Worker drops a slot before loading another file into it
  (``actor/store_load.fresh_load``). A reuse takes a token too, because the
  Worker can drop and rebuild the base even on the same request;
- ``settled``: that render returned. The slot is settled only if it still
  names that dispatch, so a later dispatch of another file wins;
- ``failed``: that dispatch failed or ended with no result. The slot may hold
  the old checkpoint, the new one, or nothing, so it turns ``MAY_HOLD`` and
  credits nothing until this box's Workers confirm it (``credit``);
- ``note_unloaded``: a confirmed all-rank unload or stop completed (each
  all-rank unload, a hard Clear VRAM, the rescue's slot drop, a recycle, a
  defunct or replaced fleet, a configuration or topology change, a failed
  setup's rollback). The record empties, whatever preset the render names;
- ``unload_unanswered``: an all-rank unload raised. A Worker drops both
  slots before its own cleanup can raise, one rank can drop while another
  refuses, and a call refused before it was sent dropped nothing, so every
  slot turns ``MAY_HOLD`` rather than clearing (``pending_load_relief.all_ranks_unload``);
- another fleet is named: what this one's slots named is kept as ``MAY_HOLD``,
  so its own Workers confirm it when a render comes back to it.

Under an explicit preset a loader that defers its load writes nothing, so the
render site charges that load as ``auto`` charges its first load. A render
refused before dispatch, by a check, the gate or a failed setup, writes
nothing either.

Each dispatch carries its own token, so nothing here is keyed by a prompt:
ComfyUI may hold several prompts in flight, and the record follows the
Workers, not the prompt. Every pack node runs synchronously and ComfyUI
changes prompts only between nodes, so a sampler node's checks and its
dispatch never interleave with another prompt's; the record's own lock keeps
each read and write whole.
"""
from __future__ import annotations

import ast
import math
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from ..mesh_runtime import fleet_key
from ..residency_mode import normalize_options

HOLDS = "holds"
MAY_HOLD = "may hold"

# The weights note a capacity refusal carries where the record could not credit a
# model the Workers may still hold.
DOUBT_NOTE = (
    "charged in full: a render or an unload ended with no answer from the "
    "Workers, or this session used another Worker fleet since, "
    "so they may or may not still hold this model, and they did not "
    "answer when asked now; a Clear VRAM (DGX Monarch) node at recycle stops "
    "the Worker processes with whatever they hold, and the next queue reads "
    "it as free memory")
# A slot whose content a load leaves unknown: the record drops it.
UNKNOWN = object()


@dataclass(frozen=True)
class _Slot:
    state: str
    names: frozenset[str]
    options: tuple[tuple[str, str], ...] = ()
    token: object | None = None          # the dispatch still out, None once settled
    before: frozenset[str] = frozenset()  # what the slot named before that dispatch


class Dispatch:
    """One dispatch's claim on the slots it changed."""

    def __init__(self, slots: dict[str, str]) -> None:
        self.slots = slots


_LOCK = threading.Lock()
# Session lifetime: per model slot, what this box's ranks hold, emptied by
# note_unloaded at every door through which every rank's models go.
_SLOTS: dict[str, _Slot] = {}
# Session lifetime: the fleet those slots belong to, None until a call names one.
_FLEET: tuple | None = None
# Session lifetime: by ``fleet_key``, what each other fleet's slots named when it was left.
_LEFT: dict[tuple, dict[str, _Slot]] = {}
# Session lifetime: every rank unloaded or stopped since the last load that
# completed; a load that completes clears it.
_UNLOADED = False
# Session lifetime: how often a door emptied the record or put it in doubt.
_DROPS = 0
# Render lifetime: that count as the render being submitted was priced with its
# DiT credited, None where its price credited nothing (``credited_at``).
_CREDITED_AT: ContextVar[int | None] = ContextVar("dgxm_dit_credited_at", default=None)


def _turn_locked(key: tuple | None) -> None:
    """Make the slots those of the fleet with this key."""
    global _FLEET
    if key is None or key == _FLEET:
        return
    if _FLEET is not None:
        _LEFT[_FLEET] = {slot: _Slot(MAY_HOLD, now.names | now.before) for slot, now in _SLOTS.items()}
        _SLOTS.clear()
        _SLOTS.update(_LEFT.pop(key, {}))
    _FLEET = key


def _spec_name(spec: Any) -> str | None:
    name = spec.get("unet_name") if isinstance(spec, Mapping) else getattr(spec, "unet_name", spec)
    return name if isinstance(name, str) and name else None


def _options(spec: Any) -> tuple[tuple[str, str], ...]:
    if isinstance(spec, Mapping):
        return normalize_options(spec.get("options"))
    return normalize_options(getattr(spec, "options", None))


_UNSET = object()


def _local_ranks(handle: Any) -> tuple[int, ...] | None:
    if handle is None:
        return None
    from .. import box_names

    try:
        return box_names.local_actor_indices(handle)
    except (AttributeError, TypeError, ValueError):
        return None


def _split_cfg2(topo: Any) -> bool:
    """Whether ``topo`` is (or may be) the two-rank split dm-cfg2 placement."""
    if topo is None:
        return False
    get = topo.get if isinstance(topo, Mapping) else lambda key, default=None: getattr(topo, key, default)
    try:
        cfg = int(get("cfg", 1) or 1)
    except (TypeError, ValueError):
        return True
    if cfg <= 1:
        return False
    try:
        uly = int(get("ulysses", 1) or 1)
        ring = int(get("ring", 1) or 1)
        dp = int(get("dp", 1) or 1)
        world = get("world", None)
        fsdp = bool(get("fsdp", False))
    except (TypeError, ValueError):
        return True
    if world is None:
        return True
    return cfg == 2 and uly * ring == 1 and dp == 1 and int(world) == 2 and not fsdp


def _cond_owner(local_ranks: Any, handle: Any) -> bool:
    """Whether every local rank is confirmed to be rank 0 (the sole dm-cfg2 cond owner)."""
    if local_ranks is not None:
        try:
            ranks = tuple(local_ranks)
        except TypeError:
            return False
        return len(ranks) == 1 and type(ranks[0]) is int and ranks[0] == 0
    if handle is _UNSET:
        return True
    return _local_ranks(handle) == (0,)


def render_slots(request: Mapping[str, Any], topo: Any, *,
                 handle: Any = _UNSET, local_ranks: Any = None) -> dict[str, Any]:
    """The slots a render's dispatch loads on this box's ranks. Under dual-model
    cfg parallelism rank 0 holds the conditional model and rank 1 holds the
    unconditional model, so conditional credit requires confirmed local rank-0
    ownership alone; unsupported slots invalidate prior evidence via UNKNOWN."""
    cond: Any = request.get("model")
    uncond: Any = request.get("uncond_model")
    cfg = getattr(topo, "cfg", None) or (topo.get("cfg") if isinstance(topo, Mapping) else 1)
    if uncond is not None and int(cfg or 1) > 1:
        uncond = UNKNOWN
        if _split_cfg2(topo) and not _cond_owner(local_ranks, handle):
            cond = UNKNOWN
    return {"cond": cond, "uncond": uncond}


@contextmanager
def publication() -> Iterator[Dispatch]:
    """Own the writes before dispatch starts, through the caller's handoff.

    The caller may never receive the return value or finish assigning it.
    Keep the token here until the render guard or wave takes over, or for
    the whole synchronous attempt. No record lock spans the caller's work.
    """
    owner = Dispatch({})
    try:
        yield owner
    except BaseException:
        failed(owner)
        raise


def dispatched(slots: Mapping[str, Any], *, independent: bool = False,
               owner: Dispatch | None = None, fleet: Any = None) -> Dispatch | None:
    """Publish a load. Production callers supply a fresh publication owner and the fleet's handle."""
    token = owner if owner is not None else Dispatch({})
    # Finish reading caller data before changing any slot or taking the lock.
    prepared: dict[str, tuple[str, tuple[tuple[str, str], ...]] | None] = {}
    for slot, spec in slots.items():
        if spec is UNKNOWN:
            prepared[slot] = None
        elif (name := _spec_name(spec)) is not None:
            prepared[slot] = (name, _options(spec))
    key = fleet_key(fleet)
    with _LOCK:
        if token.slots:
            raise RuntimeError("A residency dispatch cannot reuse an owner")
        _turn_locked(key)
        try:
            for slot, entry in prepared.items():
                if entry is None:
                    _SLOTS.pop(slot, None)
                    continue
                name, options = entry
                now = _SLOTS.get(slot)
                # A store can commit and then raise. Record its claim first.
                token.slots[slot] = name
                _SLOTS[slot] = _Slot(MAY_HOLD if independent else HOLDS, frozenset({name}), options,
                                     token, now.names if now is not None else frozenset())
            return token if token.slots else None
        except BaseException:
            _failed_locked(token)
            raise


def settled(token: Dispatch | None) -> None:
    """That dispatch returned: its loads completed."""
    global _UNLOADED
    if token is None:
        return
    with _LOCK:
        for slot in token.slots:
            now = _SLOTS.get(slot)
            if now is not None and now.token is token:
                entry = _Slot(HOLDS, now.names, now.options)
                try:
                    _SLOTS[slot] = entry
                finally:
                    if _SLOTS.get(slot) is entry:
                        _UNLOADED = False


def failed(token: Dispatch | None) -> None:
    """That dispatch failed or ended without a confirmed result."""
    if token is None:
        return
    with _LOCK:
        _failed_locked(token)


def _failed_locked(token: Dispatch) -> None:
    for slot, name in token.slots.items():
        now = _SLOTS.get(slot)
        if now is not None and now.token is token:
            _SLOTS[slot] = _Slot(MAY_HOLD, now.before | {name})


@contextmanager
def loading(slots: Mapping[str, Any], *, provisional: bool = False, fleet: Any = None) -> Iterator[None]:
    """Each synchronous attempt owns its token. After a heal, eager_load
    enters this context again. An older return cannot undo a later drop."""
    with publication() as owner:
        token = dispatched(slots, independent=provisional, owner=owner, fleet=fleet)
        yield
        settled(token)


def placed(slots: Mapping[str, Any]) -> None:
    """A load of each slot's model completed."""
    global _UNLOADED
    with _LOCK:
        for slot, spec in slots.items():
            name = None if spec is UNKNOWN else _spec_name(spec)
            if name is not None:
                entry = _Slot(HOLDS, frozenset({name}), _options(spec))
                try:
                    _SLOTS[slot] = entry
                finally:
                    if _SLOTS.get(slot) is entry:
                        _UNLOADED = False


def note_unloaded(fleet: Any = None) -> tuple | None:
    """Every rank of this fleet unloaded its models or stopped: its slots empty. Returns its key."""
    global _UNLOADED, _DROPS
    key = fleet_key(fleet)
    with _LOCK:
        _turn_locked(key)
        _SLOTS.clear()
        _UNLOADED = True
        _DROPS += 1
        return _FLEET


def unload_unanswered(fleet: Any = None) -> None:
    """An all-rank unload ended with no answer: each slot may hold what it named
    or nothing, so none credits until the Workers are asked (``credit``). A
    dispatch still out loses its claim, since its return says nothing of a
    drop that came after its load."""
    global _DROPS
    key = fleet_key(fleet)
    with _LOCK:
        _turn_locked(key)
        for slot, now in list(_SLOTS.items()):
            _SLOTS[slot] = _Slot(MAY_HOLD, now.names | now.before)
        _DROPS += 1


def store_guard() -> Callable[[], bool]:
    """A clear returns both slots. Any newer load can change its gain."""
    with _LOCK:
        before = dict(_SLOTS)
        count = _DROPS

    def current() -> bool:
        with _LOCK:
            return count == _DROPS and len(_SLOTS) == len(before) and all(
                _SLOTS.get(slot) is entry for slot, entry in before.items())

    return current


def drops() -> int:
    """How often a door has emptied or doubted the record (``note_unloaded``,
    ``unload_unanswered``). A price that credited a DiT is good only while
    this stands where the price read it."""
    return _DROPS


@contextmanager
def credited_at(drops_then: int | None) -> Iterator[None]:
    """Carry a price's word to the submit it belongs to: ``drops_then`` is what
    the render-site checks returned, the count where they credited the DiT or
    None where they credited nothing. Set around that one submit, so a render
    nested before it (the gate's ceremony) never reads another's price."""
    token = _CREDITED_AT.set(drops_then)
    try:
        yield
    finally:
        _CREDITED_AT.reset(token)


def dropped_since_credit() -> bool:
    """Whether a door opened since the price of the render being submitted
    credited its DiT. The submit asks once its own setup is done, which can
    open such a door, and prices again before it dispatches."""
    at = _CREDITED_AT.get()
    return at is not None and at != _DROPS


def unloaded() -> bool:
    return _UNLOADED


def held(unet_name: object, slot: str = "cond", *, options: Mapping[str, Any] | None = None,
         fleet: Any = None) -> bool:
    """Whether this box's Workers hold this checkpoint in ``slot``, or are loading
    it there now. A Worker reuses only what the slot it loads into holds, so a
    file in the other slot loads again, whole."""
    key = fleet_key(fleet)
    with _LOCK:
        _turn_locked(key)
        now = _SLOTS.get(slot)
        return isinstance(unet_name, str) and now is not None \
            and now.state == HOLDS and unet_name in now.names and now.options == normalize_options(options)


def credit(unet_name: object, ask: Callable[[], Any], slot: str = "cond", *,
           options: Mapping[str, Any] | None = None, fleet: Any = None) -> tuple[bool, str]:
    """Whether the render-site prices credit this checkpoint in ``slot``, and the
    weights note a refusal carries when they cannot.

    Where a failed dispatch or another fleet's turn left the slot maybe holding
    it, ``ask`` reads this box's Workers. Only unanimous, non-evicted base keys settle the slot.
    A reply to an older question cannot settle a newer dispatch."""
    key = fleet_key(fleet)
    with _LOCK:
        _turn_locked(key)
        asked = _SLOTS.get(slot)
    if asked is None or not isinstance(unet_name, str) or unet_name not in asked.names:
        return False, ""
    if asked.state == HOLDS:
        return asked.options == normalize_options(options), ""
    if asked.token is not None:
        return False, ""  # a status read cannot settle a wave that is still running
    try:
        rows = list(ask() or ())
    except Exception:
        rows = []
    if not rows:
        return False, DOUBT_NOTE
    bases = {_row_base(row, slot) for row in rows}
    global _UNLOADED
    with _LOCK:
        if _SLOTS.get(slot) is not asked:
            return False, ""
        base = bases.pop() if len(bases) == 1 else None
        if base is None:
            _SLOTS.pop(slot, None)
            return False, ""
        name, normalized = base
        entry = _Slot(HOLDS, frozenset({name}), normalized)
        try:
            _SLOTS[slot] = entry
        finally:
            if _SLOTS.get(slot) is entry:
                _UNLOADED = False
        return base == (unet_name, normalize_options(options)), ""


def _row_base(row: Any, slot: str) -> tuple[str, tuple[tuple[str, str], ...]] | None:
    """Read the base part of a Worker snapshot's request key."""
    try:
        return resident_base(row["models"], slot)
    except (KeyError, TypeError):
        return None


def resident_base(models: Any, slot: str, *, base_only: bool = False) -> tuple[str, tuple[tuple[str, str], ...]] | None:
    """Require a resident, non-evicted slot on a load or status reply."""
    try:
        evicted = models["gpu_evicted"]
        if not isinstance(evicted, list) or slot in evicted or any(
                item not in ("cond", "uncond") for item in evicted):
            return None
        return request_base(models[slot], base_only=base_only)
    except (KeyError, TypeError):
        return None


def request_base(held: Any, *, base_only: bool = False) -> tuple[str, tuple[tuple[str, str], ...]] | None:
    """Read the literal tuple emitted by ModelStore.snapshot, independent of eviction."""
    if not isinstance(held, dict):
        return None
    raw = held.get("request_key")
    if not isinstance(raw, str) or not raw.startswith("(") or not raw.endswith(")"):
        return None
    try:
        key = ast.literal_eval(raw)
        if not isinstance(key, tuple) or len(key) != 4 or repr(key) != raw:
            return None
        name, options, stack, kind = key
        if not isinstance(name, str) or not name or not isinstance(kind, str) or not kind:
            return None
        if not isinstance(stack, tuple) or not isinstance(options, tuple):
            return None
        if base_only and stack:
            return None
        for entry in stack:
            if not isinstance(entry, tuple) or len(entry) != 2:
                return None
            file, strength = entry
            if not isinstance(file, str) or not file or type(strength) not in (int, float):
                return None
            if not math.isfinite(strength):
                return None
        if options != normalize_options(dict(options)):
            return None
        return name, options
    except (KeyError, TypeError, ValueError, SyntaxError, RecursionError, OverflowError):
        return None


def reset() -> None:
    """Forget every slot of every fleet and the unload mark (tests only)."""
    global _UNLOADED, _FLEET
    with _LOCK:
        _SLOTS.clear()
        _LEFT.clear()
        _FLEET = None
        _UNLOADED = False
