"""Whether cfg2 can run a list of prompts at every step, asked on the driver.

The Worker settles each step from the conditionings ComfyUI is about to run
(adapters/cfg_step.py). The driver has the list before ComfyUI has made anything of it, so
``read_list`` keeps what decides: each entry's text length, its part of the schedule and of
the latent, its hook group and its ControlNet, and which entries hold the same other inputs.
ComfyUI's own functions add what it adds to a list before sampling. The record travels on the
sampler's tag (nodes/called_rows.py), and the same ``cfg_step.step`` answers for stand-ins
made of it once the family, the file and the topology are known.

Three things stay unknown: how much memory is free, which steps the schedule has, and
whether two entries with unlike other inputs share a call. ``leaves_cfg2`` asks for every
answer they can lead to, and one refusal among them is a yes: a step can fall exactly on the
end of a timestep range, where the entries of both sides of it run (ComfyUI's ``simple``
scheduler often lands there), so those moments count too. A list that cannot be read cannot
be shown to run either.

tests/test_cfg2_list_routes_comfy.py holds the answer to what the Worker does.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sized
from functools import lru_cache
from typing import Any, NamedTuple

import torch

from ..cfg_pair import NEVER_JOINED_BY, compared, sides_alike, unpadded_because
from . import cfg_scale_calls, cfg_step

TAG = "cfg2_list"
WORLD = 2  # the cfg degree of every preset and of every cfg row in auto's table
# How a family takes prompts of different length on cfg2: its ``cfg_cond_padding``, or
# this for one that never pads because ComfyUI joins no two caption lengths.
PER_COND = "per_cond"
_WINDOW = ("start_percent", "end_percent", "clip_start_percent", "clip_end_percent")
# The Worker does not read these, so a list with one takes the path of a call it cannot share out.
_NEVER_READ = ("default", "gligen")
_READ = frozenset({*NEVER_JOINED_BY, *_WINDOW, "area", "hooks", "control", "attention_mask"})


class Entry(NamedTuple):
    rows: int | None
    start: float
    end: float
    hooks: int | None
    control: int | None
    area: tuple[int, ...] | None
    others: int   # one number for each set of other inputs that ComfyUI joins


Sides = tuple[tuple[Entry, ...], tuple[Entry, ...]]


class ListPlan(NamedTuple):
    dims: tuple[int, ...]
    sides: Sides | None          # as ComfyUI samples them; None for a list that cannot be read
    copied: Sides | None         # the same where the Worker copies each entry's ControlNet to split a batch
    padded: tuple[str, ...]      # the pad rules under which the Worker pads the list
    stays_unpadded: bool         # not padded all the same where NVFP4 layers share a scale


UNREAD = ListPlan((), None, None, (), False)


class _Input:
    """A model input as ComfyUI compares it, by a rule of its own."""

    def __init__(self, cond: object, joins: Callable[[Any, Any], bool]) -> None:
        self.cond, self.joins = cond, joins

    def process_cond(self, **_kwargs: object) -> _Input:
        return self

    def can_concat(self, other: _Input) -> bool:
        return self.joins(self.cond, other.cond)

    def size(self) -> list[int]:
        return []


class _Holds:
    """A model whose free memory holds ``conditionings`` in one call and no more."""

    def __init__(self, conditionings: int) -> None:
        self.conditionings, self.current_patcher = conditionings, self

    def memory_required(self, shape: list[int], cond_shapes: object) -> int:
        return shape[0]

    def get_free_memory(self, _device: object) -> float:
        return self.conditionings * 1.5 + 0.5


def _equal(first: object, second: object) -> bool:
    return first == second


def _window(extras: Mapping[str, Any]) -> tuple[float, float]:
    """The part of the schedule an entry runs in (samplers.py ``calculate_start_end_timesteps``)."""
    start, end = float(extras.get("start_percent", 0.0)), float(extras.get("end_percent", 1.0))
    if "clip_start_percent" in extras:
        start, end = max(start, float(extras["clip_start_percent"])), min(end, float(extras["clip_end_percent"]))
    if math.isnan(start) or math.isnan(end):
        raise ValueError("a timestep range is no number")
    return start, end


def _facts(entry: Any, alone: bool) -> dict:
    """What of an entry decides, or ValueError where it cannot be told. ``alone`` says that
    each side holds one entry: the pair then runs whichever of its texts and windows meet."""
    extras = entry[1] if len(entry) > 1 else {}
    shape = tuple(getattr(entry[0], "shape", ()))
    if not isinstance(extras, Mapping) or any(key in extras for key in _NEVER_READ):
        raise ValueError("an entry the Worker does not read")
    mask = extras.get("attention_mask")
    gaps = mask is not None and not (torch.is_tensor(mask) and bool(torch.all(mask != 0)))
    window = (0.0, 1.0)
    if len(shape) != 3 or gaps or "timestep_start" in extras or "timestep_end" in extras:
        if not alone:  # which rows count, or when the entry runs, is not known here
            raise ValueError("an entry the driver does not read")
    else:
        window = _window(extras)
    others = tuple(sorted((str(key), compared(value) or str(id(value)))
                          for key, value in extras.items() if key not in _READ and value is not None))
    found = {"model_conds": {"rows": int(shape[1]) if len(shape) == 3 else None,
                             "others": (others, mask is not None, gaps)}, "window": window}
    kept = ["area", "hooks", "control", "control_apply_to_uncond"]
    if extras.get("set_area_to_bounds"):  # ComfyUI makes an area of this mask
        kept += ["mask", "set_area_to_bounds"]
    return {**found, **{key: extras[key] for key in kept if extras.get(key) is not None}}


def _registers_a_hook(cond: Mapping[str, Any]) -> bool:
    """Whether an entry brings ComfyUI a hook, in its group or on its ControlNet."""
    group = cond.get("hooks")
    empty = group is None or (isinstance(group, Sized) and not len(group))
    return not empty or bool(getattr(cond.get("control"), "get_extra_hooks", tuple)())


def _as_sampled(sides: list[list[dict]], dims: tuple[int, ...]) -> list[list[dict]]:
    """The two sides with what ComfyUI adds to them (samplers.py ``process_conds``): the
    opposite of each area, and the ControlNet that the prompt alone was given."""
    sides = [[dict(cond) for cond in side] for side in sides]
    conds = [cond for side in sides for cond in side]
    areas = any("area" in cond or "mask" in cond for cond in conds)
    if not areas and not any(cond.get("control_apply_to_uncond") for cond in conds):
        return sides
    from comfy import samplers

    if areas:
        for side in sides:
            samplers.resolve_areas_and_cond_masks_multidim(side, dims, "cpu")
        for side, other in (sides, sides[::-1]):
            for cond in side:
                samplers.create_cond_with_same_area_if_none(other, cond)
    applied = [cond for cond in sides[0] if cond.get("control_apply_to_uncond")]
    samplers.apply_empty_x_to_equal_area(applied, sides[1], "control", lambda controls, index: controls[index])
    return sides


def read_list(positive: Any, negative: Any, shape: tuple[int, ...] | None) -> ListPlan | None:
    """The record of a KSampler's pair or a CFG guider's, or None for one plain prompt a
    side, which runs on every family and file. ``shape`` is the latent's."""
    if not all(isinstance(side, list | tuple) and side for side in (positive, negative)):
        return None
    alone = len(positive) == len(negative) == 1
    try:
        sides = [[_facts(entry, alone) for entry in side] for side in (positive, negative)]
        conds = [cond for side in sides for cond in side]
        if not any(map(_registers_a_hook, conds)):  # samplers.py ``filter_registered_hooks_on_conds``
            for cond in conds:  # a hook LoRA at strength 0 is an empty group
                cond.pop("hooks", None)
        given = {key for side in sides for cond in side for key in cond}
        if alone and given == {"model_conds", "window"}:
            return None
        kinds: dict[object, int] = {}
        for cond in conds:
            held = cond["model_conds"]
            held["others"] = kinds.setdefault(held["others"], len(kinds))
        if len(kinds) > 2 and not sides_alike(positive, negative):
            return UNREAD  # too many ways to share the calls
        dims = tuple(shape or ())[2:]
        copies = [[{**cond, "control": object()} if "control" in cond else cond for cond in side] for side in sides]
        same: dict[int, int] = {}

        def one(value: object) -> int | None:
            return None if value is None else same.setdefault(id(value), len(same))

        def entries(processed: list[list[dict]]) -> Sides:
            first, second = (tuple(Entry(
                cond["model_conds"]["rows"], cond["window"][0], cond["window"][1],
                one(cond.get("hooks")), one(cond.get("control")),
                tuple(map(int, cond["area"])) if "area" in cond else None,
                cond["model_conds"]["others"]) for cond in side) for side in processed)
            return first, second

        padded = tuple(rule for rule in ("pad", "pad+mask")
                       if unpadded_because(rule, list(positive), list(negative)) is None)
        return ListPlan(dims, entries(_as_sampled(sides, dims)), entries(_as_sampled(copies, dims)), padded,
                        cfg_scale_calls.list_stays_unpadded(list(positive), list(negative)))
    except Exception:  # a value of another kind, or a ComfyUI without one of the functions
        return UNREAD


def _running(sides: Sides) -> Iterator[Sides]:
    """The entries of each side that run together, for every stretch of the schedule between
    two ends of a timestep range, and at each of those ends."""
    ends = sorted({edge for side in sides for entry in side for edge in (entry.start, entry.end)} | {0.0, 1.0})
    parts = [*itertools.pairwise(ends), *((end, end) for end in ends[1:-1])]
    for start, end in dict.fromkeys(parts):
        first, second = (tuple(entry for entry in side if entry.start <= start and end <= entry.end)
                         for side in sides)
        yield first, second


def _answers(plan: ListPlan, sides: Sides, rules: cfg_step.Rules, pads: bool) -> Iterator[cfg_step.Step]:
    """What the step rule says for every state the driver cannot tell apart."""
    x_in = torch.empty((1, 1, *plan.dims), device="meta")
    unlike = len({entry.others for side in sides for entry in side}) > 1
    for running in _running(sides):
        held = sum(map(len, running))
        for together in (False, True) if unlike else (False,):
            conds = [[{"hooks": entry.hooks, "control": entry.control, "rows": entry.rows if pads else None,
                       **({} if entry.area is None else {"area": entry.area}),
                       "model_conds": {
                           "text": _Input(0 if pads else entry.rows, _equal),
                           "others": _Input(0 if together else entry.others, _equal),
                           **({rules.key: _Input(entry.rows, _equal)} if rules.key else {})}}
                      for entry in side] for side in running]
            for conditionings in range(1, held + 1):
                yield cfg_step.step(_Holds(conditionings), conds, x_in, rules, lambda cond: cond["rows"])


@lru_cache(maxsize=256)
def _may_refuse(plan: ListPlan, rule: str, shares_scale: bool, splits_a_batch: bool) -> bool:
    sides = plan.copied if splits_a_batch else plan.sides
    rules = cfg_step.Rules(PER_COND if rule == PER_COND else None, WORLD, False, shares_scale, rule == "pad+mask")
    pads = rule in plan.padded and not (shares_scale and plan.stays_unpadded)
    return sides is None or any(answer.refused for answer in _answers(plan, sides, rules, pads))


def leaves_cfg2(plan: ListPlan | None, rule: str, world: int, scales_each_call: Callable[[], bool]) -> bool:
    """Whether auto skips its cfg rows for a list, for a family of this rule.
    On more than two machines a cfg row splits the batch too. ``scales_each_call`` reads the
    file's kind, and only where the kind decides."""
    if plan is None:
        return False
    plain, nvfp4 = (_may_refuse(plan, rule, shared, world > WORLD) for shared in (False, True))
    return plain if plain == nvfp4 else scales_each_call() is nvfp4
