"""Distribute separate conditioning calls at ComfyUI's CALC_COND_BATCH wrapper.

When conditionings do not concatenate, or ComfyUI's memory rule splits a group
that does, ``cfg_parallel`` has a call it cannot split. Give each CFG rank a
contiguous group of condition indices and mask the rest with ``None``. Stock
``_calc_cond_batch`` returns zeros for a masked index, so masked indices remain
zero while active calls retain single-GPU semantics. Gather outputs back in
condition order.

Each step costs one all-gather of ``world * ceil(conds / world)`` latent-sized
tensors plus the local stack. ``multigpu_clones`` and ``context_handler`` remain
unchanged. Use ComfyUI's ``can_concat_cond`` and each condition object's
``can_concat`` rules for shapes, repeats, and constants rather than inferring
compatibility from text length alone, and its ``memory_required`` rule for how
many of them share a call. See docs/ADAPTERS.md.
"""
from __future__ import annotations

import contextlib
import inspect
import math
from collections.abc import Iterator
from functools import partial
from typing import NamedTuple, NoReturn

import torch

from ..log import get_logger
from ..refusal import RefusalClass, refusal
from .attention_patches import assert_cfg_attention_output_patches_safe
from .base import Adapter, UnsupportedModelError, cfg_rank, cfg_world
from .qwen_image21_cache_agreement import run_own_calls

log = get_logger(__name__)

# Comfy applies this seam itself for every family, so no adapter declares it.
CFG_DISPATCH_SEAM = "calc_cond_batch"

# No value for the family's constant: a unique object, so it never equals a published value.
_ABSENT = object()

# Keys comfy tests by presence that ``comfy_calls`` does not read: a default cond
# runs only where the rest of its slot leaves the latent uncovered, and a gligen
# patch is a new object on every call. A cond carrying one keeps the slice path,
# unless the family's declared constants differ: ``conds_fold`` asks them first.
_UNREAD_COND_KEYS = ("default", "gligen")

CFG_PATHS = ("slice", "dispatch")
_last_path: str | None = None


def cfg_path_taken() -> str | None:
    """The path the most recent cond batch took. The gate ledger records
    identity verdicts, not per-render traces, so the path is kept here."""
    return _last_path


def _record_path(path: str) -> None:
    global _last_path
    if path == _last_path:
        return
    _last_path = path
    log.info("cfg-parallel cond batch takes the %s path", path)


class _CallState:
    """What this rank's model call in progress is to the calls ComfyUI makes on one
    GPU. Compute is serialized on one thread, so one object a process suffices."""

    dispatching = False  # inside this rank's own per-cond call
    pair_folds = True    # the split call's conditionings share one call on one GPU


_state = _CallState()


def dispatch_in_progress() -> bool:
    """Whether this rank is inside its own per-cond call. The slice wrapper
    reads it and passes such a call through: the rank owns every row already."""
    return _state.dispatching


@contextlib.contextmanager
def _dispatch_scope() -> Iterator[None]:
    previous, _state.dispatching = _state.dispatching, True
    try:
        yield
    finally:
        _state.dispatching = previous


def cross_attn_pair_folds(a: int, b: int) -> bool:
    """Comfy's `CONDCrossAttn.can_concat` length rule (comfy/conds.py): equal
    folds; unequal folds only at an LCM repeat of 4 or less. Models the length
    axis alone, not that method's shape/device checks. The rule a cfg record or a
    cfg pad needs before a family with such a text can take either (docs/DESIGN.md)."""
    if a == b:
        return True
    lo, hi = (a, b) if a < b else (b, a)
    if lo <= 0:
        return False
    return math.lcm(lo, hi) // lo <= 4


def record_cfg_pair_lengths(lengths: list[int]) -> None:
    """Set `cfg_pair_folds` for the model call the cfg ranks are about to split,
    from each of its rows' text length before the Worker's pad. Every family whose
    cfg-pad forward restores ComfyUI's own call holds its text as `CONDRegular`,
    which joins equal lengths only. An empty list, a call the Worker did not pad,
    folds. adapters/cfg_scale_calls.py records it around each split call."""
    _state.pair_folds = len(set(lengths)) < 2


def cfg_pair_folds() -> bool:
    """The last `record_cfg_pair_lengths` answer; true (fold) by default."""
    return _state.pair_folds


def cond_group_bounds(count: int, world: int, rank: int) -> tuple[int, int]:
    """The half-open cond-index group this rank runs. Contiguous, so the
    gathered order is the original order: slot ``j`` is global index
    ``rank * size + j``. A rank past the end owns nothing."""
    size = -(-count // world)
    start = min(rank * size, count)
    return start, min(start + size, count)


def _present_conds(conds: list) -> list[dict]:
    """Every conditioning dict in the list, flattened over the slots."""
    return [item for entry in conds or [] if entry for item in entry
            if isinstance(item, dict)]


def _constant_values(entries: list[dict], key: str) -> list:
    """Every value the entries publish for one ``CONDConstant`` key. A
    constant holds its value on ``cond``, which reads with no comfy import."""
    values = []
    for item in entries:
        found = (item.get("model_conds") or {}).get(key)
        values.append(getattr(found, "cond", _ABSENT) if found is not None else _ABSENT)
    return values


def _constants_agree(entries: list[dict], key: str) -> bool:
    """The declared constant, read on its own and first: a family publishing
    the caption's real length has that one value decide the whole question. It
    is the comparison ``CONDConstant.can_concat`` makes."""
    values = _constant_values(entries, key)
    return all(value is values[0] or value == values[0] for value in values)


def _readable(model_conds) -> bool:
    """Whether every cond object here answers the two methods comfy calls."""
    return isinstance(model_conds, dict) and all(
        hasattr(value, "process_cond") and hasattr(value, "can_concat")
        for value in model_conds.values())


def _in_its_window(item: dict, timestep: torch.Tensor) -> bool:
    """Whether comfy runs this conditioning at this step. The timestep range is
    the first thing ``get_area_and_mult`` reads, and outside it the cond drops out."""
    if "timestep_start" in item and timestep[0] > item["timestep_start"]:
        return False
    return not ("timestep_end" in item and timestep[0] < item["timestep_end"])


def _running_conds(conds: list, timestep: torch.Tensor) -> list[list[dict]]:
    """The conditionings each slot runs at this step."""
    return [[item for item in entry or [] if isinstance(item, dict)
             and _in_its_window(item, timestep)] for entry in conds]


def _leaves_some(side: list[dict], x_in: torch.Tensor) -> bool:
    """Whether the other conditionings of a side leave its default ones a part of the latent.
    ComfyUI runs those only there (samplers.py ``finalize_default_conds``)."""
    if not any("default" in item for item in side):
        return False
    from comfy import samplers

    left = torch.ones_like(x_in)
    for item in side:
        if "default" not in item:  # it runs at this step, so its timestep range is not asked
            read = samplers.get_area_and_mult(
                {key: value for key, value in item.items() if key not in ("timestep_start", "timestep_end")},
                x_in, None)
            part, dims = left, len(read.area or ()) // 2
            for dim in range(dims):
                part = part.narrow(dim + 2, read.area[dims + dim], read.area[dim])
            part -= read.mult
    return bool(left.max() > 0)


def in_running_order(running: list[list[dict]], x_in: torch.Tensor) -> list[dict]:
    """The conditionings of a step as ComfyUI batches them: the default ones after all others,
    and none that has nothing left to it."""
    return [item for side in running for item in side if "default" not in item] + [
        {key: value for key, value in item.items() if key != "default"}
        for side in running if _leaves_some(side, x_in) for item in side if "default" in item]


def _area_of(item: dict, x_in: torch.Tensor) -> list[int] | None:
    """The part of the latent this conditioning covers, one size and then one
    offset a dimension, cut to the latent as ``get_area_and_mult`` cuts it."""
    if "area" not in item:
        return None
    dims, area = tuple(x_in.shape[2:]), list(item["area"])
    half = len(area) // 2
    lead = max(len(dims) - half, 0)  # comfy fills a missing leading dimension whole
    sizes = ([2147483648] * lead + area[:half])[:len(dims)]
    offsets = ([0] * lead + area[half:])[:len(dims)]
    return [min(dim - offset, size)
            for dim, size, offset in zip(dims, sizes, offsets, strict=True)] + offsets


class _Read(NamedTuple):
    """What comfy compares and prices of one conditioning."""

    hooks: object     # comfy groups by hook group before it compares anything
    control: object
    shape: list[int]  # of the part of the latent it covers
    conds: dict       # its model conds, processed to the latent batch


def _read(item: dict, x_in: torch.Tensor) -> _Read:
    area = _area_of(item, x_in)
    shape = list(x_in.shape) if area is None else [*x_in.shape[:2], *area[:len(area) // 2]]
    conds = {name: value.process_cond(batch_size=int(x_in.shape[0]), area=area)
             for name, value in item["model_conds"].items()}
    return _Read(item.get("hooks"), item.get("control"), shape, conds)


def _concatenates(first: _Read, other: _Read) -> bool:
    """One hook group, then comfy's ``can_concat_cond``: one control object, the
    same part of the latent, the same keys and each cond's own ``can_concat``,
    which comfy asks of the conditioning that may join, not of the first."""
    return (first.hooks is other.hooks and first.control is other.control
            and first.shape == other.shape and first.conds.keys() == other.conds.keys()
            and all(value.can_concat(first.conds[name]) for name, value in other.conds.items()))


def _sides_match(conds: list) -> bool:
    """Whether every slot carries the same hook groups and the same control
    objects. A group or a control on one side only has no measurement on the
    dispatch, so it keeps the slice path. Read by value: the keys can hold None."""
    return all(len({frozenset(id(item.get(key)) for item in entry) for entry in conds if entry}) < 2
               for key in ("hooks", "control"))


def comfy_calls(model, entries: list[dict], x_in: torch.Tensor) -> list[list[int]] | None:
    """The model calls comfy makes for these conditionings, each a list of indices.

    None where the rules here do not read one of them. This is the loop of
    comfy/samplers.py ``_calc_cond_batch``: take the first conditioning still
    waiting, find every one that concatenates with it, and call the model on the
    largest share of those whose ``memory_required``, half as much again, is
    under the free memory. Every rank gets one answer, because
    ``actor/cond_batch_agreement.py`` runs outside this seam and holds
    ``get_free_memory`` at the leanest rank's figure. It holds none for a model
    without a patcher, whose memory is then not read here either.
    """
    if len(entries) < 2:
        return [[0]] if entries else []
    if any(name in item for item in entries for name in _UNREAD_COND_KEYS) or not all(
            _readable(item.get("model_conds")) for item in entries):
        return None
    read = [_read(item, x_in) for item in entries]
    patcher = getattr(model, "current_patcher", None)

    def fits(call: list[int]) -> bool:
        if patcher is None:
            return True
        shapes: dict[str, list] = {}
        for index in call:
            for name, value in read[index].conds.items():
                shapes.setdefault(name, []).append(value.size())
        batch, *rest = read[call[0]].shape
        needed = model.memory_required([len(call) * batch, *rest], cond_shapes=shapes)
        return needed * 1.5 < patcher.get_free_memory(x_in.device)

    waiting, calls = list(range(len(entries))), []
    while waiting:
        first = waiting[0]
        alike = [index for index in reversed(waiting)
                 if index == first or _concatenates(read[first], read[index])]
        shares = (alike[:len(alike) // parts] for parts in range(1, len(alike)))
        call = next((share for share in shares if fits(share)), alike[:1])
        waiting = [index for index in waiting if index not in call]
        calls.append(call)
    return calls


def conds_fold(conds: list, x_in: torch.Tensor, key: str | None = None) -> bool:
    """Whether comfy's concat rule lets these conditionings share one model call.

    The declared constant answers first and alone; after it, a cond the rules
    here do not read counts as folding, which keeps the slice path.

    Rank-replicated by construction: the cond tensors and constants, the latent
    shape and the family's key, all shipped identically to every rank. Free
    memory decides how many of them share one call, which ``comfy_calls`` reads
    with a model.
    """
    entries = _present_conds(conds)
    if key is not None and not _constants_agree(entries, key):
        return False
    calls = comfy_calls(None, entries, x_in) if _sides_match(conds) else None
    return calls is None or len(calls) < 2


def rank_groups(running: list[list[dict]], world: int) -> list[list[dict]]:
    """The conditionings of each rank's slots, in order."""
    return [[item for entry in running[slice(*cond_group_bounds(len(running), world, rank))]
             for item in entry] for rank in range(world)]


def takes_dispatch(model, running: list[list[dict]], x_in: torch.Tensor, key: str | None,
                   world: int, sharded_weights: bool) -> bool:
    """Whether each rank runs its own group of conditionings at this step.

    Read off the calls comfy would make on one GPU and the calls each rank would
    make for its group:

    * the ranks' calls are comfy's own, equally many each: the dispatch;
    * every call of comfy's holds a number of conditionings the ranks can share
      out evenly: the slice path. It gives a rank whole conditionings, so the
      latent batch does not count: one conditioning of two latents stays whole;
    * one call that does not split and holds several ranks' conditionings (three
      in one, say): the slice path, which refuses it;
    * anything else: the dispatch. A rank's calls can then hold fewer
      conditionings than comfy's.

    Under fsdp every model call gathers weights over all ranks, so the dispatch
    also needs the same number of calls on each. Without that the slice path
    keeps the step, and every rank refuses alike a call that does not split.

    adapters/cfg_step.py asks here, for the Worker and for the driver.
    """
    groups = rank_groups(running, world)
    per_rank = [comfy_calls(model, group, x_in) for group in groups]
    equally_many = None not in per_rank and len({len(calls or []) for calls in per_rank}) == 1
    entries = [item for group in groups for item in group]
    calls = comfy_calls(model, entries, x_in) if _sides_match(running) else None
    if calls is None:
        dispatch = not conds_fold(running, x_in, key)
    else:
        ranks_calls, start = [], 0
        for group, own in zip(groups, per_rank, strict=True):
            ranks_calls += [[start + index for index in call] for call in own or []]
            start += len(group)
        comfys_own = sorted(calls) == sorted(ranks_calls)
        if comfys_own and equally_many:
            dispatch = bool(calls)
        elif all(len(call) % world == 0 for call in calls):
            dispatch = False
        else:
            dispatch = comfys_own or len(calls) > 1
    return dispatch and (equally_many or not sharded_weights)


def _present_cond_indices(conds: list) -> list[int]:
    """Slots carrying work: at CFG 1.0 comfy passes ``[cond, None]``."""
    return [index for index, entry in enumerate(conds) if entry]


def _gather_cond_outputs(local: list, count: int, world: int,
                         start: int, stop: int, like: torch.Tensor) -> list:
    """Reassemble the sampler's output list from every rank's group. Each
    output is ``zeros_like(x_in)``, so the entries share one shape whatever the
    conditionings looked like and the stack is always legal."""
    from .cfg_parallel import _all_gather_cfg

    size = -(-count // world)
    slots = [local[index] for index in range(start, stop)]
    slots.extend(torch.zeros_like(like) for _ in range(size - len(slots)))
    gathered = _all_gather_cfg(torch.stack(slots))
    return [gathered[index] for index in range(count)]


def hook_groups_differ(running: list[list[dict]]) -> bool:
    """Whether a dispatch would run different hook groups, which ranks sharing shards cannot.

    Stock patches each conditioning's hook group (a hook LoRA, say) into the
    weights before that call (comfy/samplers.py, ``apply_hooks``). Under fsdp
    the cfg ranks hold one set of weights between them, each rank a shard, so
    a rank patching its own conditioning's group would leave the gathered
    weights holding two groups' patches. Read from the conditionings of this
    step, which every rank holds, before any collective of the call. comfy keys
    hook groups by identity.
    """
    groups = [item.get("hooks") for item in _present_conds(running)]
    return not (all(group is None for group in groups) or all(group is groups[0] for group in groups))


def refuse_split_hook_groups(family: str) -> NoReturn:
    """Refuse, class P, the dispatch ``hook_groups_differ`` names."""
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{family}: cfg-parallel with fsdp would run conditionings that carry different "
        "conditioning hook groups (weight-patching hooks such as a hook LoRA) on different "
        "ranks. Under fsdp the ranks share one set of sharded weights, so each rank patching "
        "its own group would mix the two patches in every rank's weights. Run this workflow "
        "on cfg2 without fsdp, on a uly* topology, or on topology 'single' (mode=local with "
        "gpus_per_host=1).",
    ))


def make_cond_dispatch_wrapper(adapter: Adapter, *, sharded_weights: bool = False):
    """Build the keyed CALC_COND_BATCH wrapper for `adapter`'s family.

    ``sharded_weights`` is true under fsdp, where the cfg ranks share one set
    of weight shards (``hook_groups_differ``).
    """
    from . import cfg_scale_calls, cfg_step

    family = getattr(adapter, "family", "model")
    length_of = partial(cfg_scale_calls.text_length, adapter)

    def cond_dispatch_wrapper(executor, *args, **kwargs):
        bound = inspect.signature(executor.original).bind_partial(*args, **kwargs)
        conds = bound.arguments["conds"]
        x_in = bound.arguments["x_in"]
        world = cfg_world()
        if world <= 1 or len(_present_cond_indices(conds)) < 2:
            _record_path("slice")
            return executor(*bound.args, **bound.kwargs)
        model, timestep = bound.arguments["model"], bound.arguments["timestep"]
        rules = cfg_step.rules_of(adapter, model, world, sharded_weights)
        # Decided before any collective of the call, from facts every rank
        # holds: the cond list the sampler built, the step, cfg_world() and the
        # agreed free memory. Both ranks reach the same branch, so neither
        # enters a gather the other skipped.
        answer = cfg_step.step(model, _running_conds(conds, timestep), x_in, rules, length_of)
        # On the slice path the call itself refuses what it can see. It cannot see the others.
        if answer.refused and (answer.dispatch or answer.refused == cfg_step.SCALE):
            cfg_step.refuse(answer, family)
        if not answer.dispatch:
            _record_path("slice")
            return executor(*bound.args, **bound.kwargs)

        _record_path("dispatch")
        if any(len(entry) > 1 for entry in conds if entry):
            # One entry per slot is stock's own split: each rank runs one of
            # the calls stock runs, so an output hook sees what it sees on one
            # GPU. A slot of several entries lets stock batch one of them with
            # the other slot's entry while a third forces separate calls; the
            # contiguous groups below would split that batch, so a hook that
            # compares conditions refuses, as on the slice path.
            transformer_options = (bound.arguments.get("model_options") or {}).get(
                "transformer_options") or {}
            assert_cfg_attention_output_patches_safe(transformer_options, family)
        count = len(conds)
        start, stop = cond_group_bounds(count, world, cfg_rank())
        bound.arguments["conds"] = [
            entry if start <= index < stop else None
            for index, entry in enumerate(conds)
        ]

        def own_calls():
            with _dispatch_scope():
                return executor(*bound.args, **bound.kwargs)

        local = run_own_calls(own_calls, bound.arguments, sharded_weights)
        return _gather_cond_outputs(local, count, world, start, stop, x_in)

    return cond_dispatch_wrapper


def install_cond_dispatch_wrapper(adapter: Adapter, model_options: dict, *,
                                  sharded_weights: bool = False) -> str:
    """Install per-condition dispatch for every family on a CFG topology.

    ComfyUI's concatenation and memory rules decide eligibility without a family
    opt-in. Calls the ranks can split pass through to batch slicing. Check the
    existing key first because ``add_wrapper_with_key`` appends rather than replaces.
    ``sharded_weights`` is the topology's fsdp switch.
    """
    import comfy.patcher_extension as pe

    from ..constants import CFG_DISPATCH_WRAPPER_KEY

    if not pe.get_wrappers_with_key(
            pe.WrappersMP.CALC_COND_BATCH, CFG_DISPATCH_WRAPPER_KEY,
            model_options, is_model_options=True):
        pe.add_wrapper_with_key(
            pe.WrappersMP.CALC_COND_BATCH, CFG_DISPATCH_WRAPPER_KEY,
            make_cond_dispatch_wrapper(adapter, sharded_weights=sharded_weights),
            model_options, is_model_options=True)
    return pe.WrappersMP.CALC_COND_BATCH
