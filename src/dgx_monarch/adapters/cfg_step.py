"""What cfg2 does with the conditionings that run at one step, or why it refuses them.

One answer for both ends. The Worker asks ``step`` in its CALC_COND_BATCH wrapper
(adapters/cfg_dispatch.py), with the conditionings ComfyUI is about to run. The driver
asks it for auto, with stand-ins (adapters/cfg_list_plan.py), and takes another row where
a step can refuse.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, NoReturn

import torch

from . import cfg_dispatch, cfg_scale_calls
from .chroma_cfg_pad import one_length, refuse_two_lengths

SPLIT = "split"              # a call that the ranks cannot share out evenly
SCALE = "scale"              # a rank would take an NVFP4 scale that no call of one GPU has
LENGTHS = "lengths"          # Chroma's forward cuts one text length off a rank's whole call
HOOK_GROUPS = "hook groups"  # two groups patch one set of sharded weights


class Rules(NamedTuple):
    """What of the family, the file and the topology decides a step."""

    key: str | None      # the family's ``cfg_batch_constant``
    world: int           # the cfg degree
    sharded: bool        # fsdp
    shares_scale: bool   # NVFP4 layers that take one activation scale over each call
    trims_a_call: bool   # the family's pad is "pad+mask", which its forward trims per call


class Step(NamedTuple):
    dispatch: bool               # each rank runs its own conditionings, not a slice of each call
    refused: str | None = None


def rules_of(adapter: Any, model: Any, world: int, sharded: bool) -> Rules:
    return Rules(getattr(adapter, "cfg_batch_constant", None), world, sharded, cfg_scale_calls.shares_scale(model),
                 getattr(adapter, "cfg_cond_padding", None) == "pad+mask"
                 and bool(getattr(adapter, "cfg_pad_restores_stock_call", False)))


def step(model: Any, running: list[list[dict]], x_in: torch.Tensor, rules: Rules,
         length_of: Callable[[dict], int | None]) -> Step:
    """The path of one step and whether it refuses. ``running`` holds the conditionings of
    each side that run at it, and ``length_of`` reads the text length one had before the
    Worker's pad, None where it was not padded. Entries that ``comfy_calls`` does not read
    refuse nothing here: the call itself then answers."""
    def mixed(call: list[dict]) -> bool:
        return rules.trims_a_call and len(call) > 1 and not one_length(map(length_of, call))

    if cfg_dispatch.takes_dispatch(model, running, x_in, rules.key, rules.world, rules.sharded):
        if rules.shares_scale and not cfg_scale_calls.ranks_run_own_calls(
                model, running, x_in, rules.world, length_of):
            return Step(True, SCALE)
        if rules.sharded and cfg_dispatch.hook_groups_differ(running):
            return Step(True, HOOK_GROUPS)
        for group in cfg_dispatch.rank_groups(running, rules.world):
            if any(mixed([group[index] for index in call])
                   for call in cfg_dispatch.comfy_calls(model, group, x_in) or []):
                return Step(True, LENGTHS)
        return Step(True)
    entries = [item for side in running for item in side]
    for indices in cfg_dispatch.comfy_calls(model, entries, x_in) or []:
        call = [entries[index] for index in indices]
        each, uneven = divmod(len(call), rules.world)
        if uneven:
            return Step(False, SPLIT)
        if rules.shares_scale and not cfg_scale_calls.ranks_hold_whole_scales(
                [length_of(item) for item in call], rules.world):
            return Step(False, SCALE)
        if any(mixed(call[start:start + each]) for start in range(0, len(call), each)):
            return Step(False, LENGTHS)
    if rules.shares_scale and not cfg_scale_calls.padded_calls_hold_one_gpus(
            model, running, x_in, length_of):
        return Step(False, SCALE)
    return Step(False)


def refuse(answer: Step, family: str) -> NoReturn:
    """Raise the refusal of a dispatched step. On the slice path the call itself refuses."""
    if answer.refused == SCALE:
        cfg_scale_calls.refuse_scale(family)
    if answer.refused == LENGTHS:
        refuse_two_lengths()
    cfg_dispatch.refuse_split_hook_groups(family)
