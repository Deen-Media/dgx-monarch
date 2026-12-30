"""On a cfg topology NVFP4 activation scales follow the calls ComfyUI makes at each step.

An NVFP4 layer without a static input scale takes one scale over each model call
(adapters/quant_activation_scale.py), so the cfg ranks must take theirs over the
calls one GPU makes. ComfyUI settles those step by step: the conditionings that run
at the step, and among them the ones that hold the same text length and otherwise
agree. A fact read once from the whole list of prompts is wrong wherever a timestep
range changes which of them run.

* A call the ranks split (adapters/cfg_parallel.py) is ComfyUI's own unless the
  Worker padded it, and the ranks share its scale. A padded one stands for one call
  a text length: the ranks share the scale where it holds one length, and each keeps
  its own where each rank holds one length and no other rank holds it.
* On the per-cond dispatch (adapters/cfg_dispatch.py) each rank keeps its own scale,
  which is right where its calls are the ones one GPU makes.

Any other step refuses, from facts every rank holds and before a collective of the
call. A model that shares no activation scale over the cfg ranks is not read.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NoReturn

import torch

from ..refusal import RefusalClass, refusal
from . import cfg_dispatch, cfg_pad_rows
from .base import Adapter, UnsupportedModelError
from .chroma_cfg_pad import padded_text_lengths


def shares_scale(model: Any) -> bool:
    """Whether Linears of this model take one activation scale over the cfg ranks.
    ``model`` is a diffusion model or the model base around it."""
    from .quant_activation_scale import coverage_of

    coverage = coverage_of(getattr(model, "diffusion_model", model))
    return coverage is not None and coverage.wrapped > 0 and "cfg" in coverage.reducers


def keeps_own_calls(model: Any, positive: list, negative: list) -> bool:
    """Whether two sides stay unpadded because Linears of ``model`` share a scale over the
    cfg ranks."""
    return shares_scale(model) and list_stays_unpadded(positive, negative)


def list_stays_unpadded(positive: list, negative: list) -> bool:
    """The rule of ``keeps_own_calls`` for a model that shares a scale. With more than one
    prompt a side the pad would hold several of ComfyUI's calls in one, and a rank several
    scales. Entries with a hook group, gligen boxes or the default mark keep the pad,
    without which cfg2 refuses them."""
    entries = [*positive, *negative]
    return len(entries) > 2 and not any(
        len(entry) > 1 and any(entry[1].get(key) is not None for key in ("hooks", "gligen", "default"))
        for entry in entries)


def refuse_scale(family: str) -> NoReturn:
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{family}: this NVFP4 file has layers that take one activation scale from each model "
        "call. At this step cfg-parallel cannot give each rank whole calls of ComfyUI's, or an "
        "equal part of one, so the picture would differ from one GPU's. This happens to a list "
        "of prompts where ComfyUI joins some entries of the two sides in one call and runs the "
        "others apart. Entries part by their text length, by the size of an area or of a mask "
        "set to its bounds, by reference images and other inputs, by a default mark, and where "
        "free memory does not hold them all. Give the negative the same entries as the prompts "
        "that run at the same steps, with their text lengths, areas and other inputs, as a "
        "Conditioning Zero Out copy does, and keep more memory free. Or use a ulysses topology, "
        "topology 'single' (mode=local with gpus_per_host=1), or an FP8 or INT8 file of the "
        "model.",
    ))


def _lengths_before_the_pad(adapter: Adapter, arguments: Mapping[str, Any]) -> list[int]:
    """Each batch row's text length before the Worker's pad; empty for a call it did
    not pad. Chroma's pad leaves a bias to read it from, the other families' a stamp."""
    stamp = arguments.get(cfg_pad_rows.TEXT_ROWS)
    if stamp is not None:
        return stamp.reshape(-1).tolist()
    text, bias = arguments.get("context"), arguments.get("attention_mask")
    if (getattr(adapter, "cfg_cond_padding", None) != "pad+mask" or bias is None or not torch.is_tensor(text)
            or not getattr(adapter, "cfg_pad_restores_stock_call", False)):
        return []
    lengths = padded_text_lengths(int(text.shape[1]), bias)
    return [] if lengths is None else lengths.tolist()


def ranks_hold_whole_scales(lengths: Sequence[int | None], world: int) -> bool:
    """Whether a split call of these text lengths, before the pad, gives each rank the scale
    of one of ComfyUI's calls: one length in all, which the ranks share, or one a rank and
    no two alike."""
    each = len(lengths) // world
    held = [set(lengths[rank * each:(rank + 1) * each]) for rank in range(world)]
    return len(set(lengths)) < 2 or (all(len(rows) == 1 for rows in held)
                                     and len(set().union(*held)) == world)


def ranks_hold_one_length(lengths: Sequence[int | None], world: int) -> bool:
    """Whether each rank's share of a split call held one text length before the pad."""
    each = len(lengths) // world
    return all(cfg_pad_rows.one_length(lengths[rank * each:(rank + 1) * each]) for rank in range(world))


@contextlib.contextmanager
def split_call(model: Any, adapter: Adapter, arguments: Mapping[str, Any], world: int) -> Iterator[None]:
    """Hold the scale rule of one call the ranks split while each runs its rows.
    ``arguments`` are the whole call's, by name, so a call that one rank could not run is
    refused on every rank, and none waits for it in the gather."""
    family, x = getattr(adapter, "family", "model"), arguments.get("x")
    if (getattr(adapter, "cfg_pad_cuts_one_length", False) and torch.is_tensor(x) and x.shape[0] > world
            and not ranks_hold_one_length(_lengths_before_the_pad(adapter, arguments), world)):
        cfg_pad_rows.refuse_two_lengths(family)
    lengths = _lengths_before_the_pad(adapter, arguments) if shares_scale(model) else []
    if not ranks_hold_whole_scales(lengths, world):
        refuse_scale(family)
    cfg_dispatch.record_cfg_pair_lengths(lengths)
    try:
        yield
    finally:
        cfg_dispatch.record_cfg_pair_lengths([])


def text_length(adapter: Adapter, item: dict) -> int | None:
    """The text length a conditioning had before the Worker's pad; None where it was not padded."""
    held = {name: getattr(item["model_conds"].get(key), "cond", None) for name, key in (
        (cfg_pad_rows.TEXT_ROWS, cfg_pad_rows.TEXT_ROWS), ("context", "c_crossattn"),
        ("attention_mask", "attention_mask"))}
    lengths = _lengths_before_the_pad(adapter, held)
    return lengths[0] if lengths else None


def ranks_run_own_calls(model: Any, running: list[list[dict]], x_in: torch.Tensor, world: int,
                        length_of: Callable[[dict], int | None]) -> bool:
    """Whether every call a rank makes on the dispatch is a call one GPU makes.

    ``running`` holds the conditionings of each side that run at this step, and
    ``length_of`` reads the text length of one before the pad: one GPU makes a call a
    length. Where the rules of ``comfy_calls`` do not read one of them, a dispatch means
    that ComfyUI joins no two sides (the family's declared constant), so one conditioning
    a rank is a call of its own, and more are not known to be.
    """
    entries: list[dict] = []
    ranks_calls: list[list[int]] = []
    for group in cfg_dispatch.rank_groups(running, world):
        own = cfg_dispatch.comfy_calls(model, group, x_in)
        if own is None:  # two or more, one of them unread
            return False
        ranks_calls += [[len(entries) + index for index in call] for call in own]
        entries += group
    calls = _one_gpus_calls(model, entries, x_in, length_of)
    if calls is None:
        return len(entries) <= world
    return calls == sorted(map(sorted, ranks_calls))


def _by_length(entries: list[dict], indices: Iterable[int],
               length_of: Callable[[dict], int | None]) -> list[list[int]]:
    parts: dict[int | None, list[int]] = {}
    for index in indices:
        parts.setdefault(length_of(entries[index]), []).append(index)
    return list(parts.values())


def _one_gpus_calls(model: Any, entries: list[dict], x_in: torch.Tensor,
                    length_of: Callable[[dict], int | None]) -> list[list[int]] | None:
    """The calls one GPU makes of these conditionings, whose texts it does not pad: it parts
    the entries of each length by its free memory. None where ``comfy_calls`` does not read
    two that may share one."""
    found: list[list[int]] = []
    for alike in _by_length(entries, range(len(entries)), length_of):
        calls = cfg_dispatch.comfy_calls(model, [entries[index] for index in alike], x_in)
        if calls is None:
            return None
        found += [sorted(alike[index] for index in call) for call in calls]
    return sorted(found)


def padded_calls_hold_one_gpus(model: Any, running: list[list[dict]], x_in: torch.Tensor,
                               length_of: Callable[[dict], int | None]) -> bool:
    """Whether the calls the ranks split hold whole calls of one GPU, for the lengths before
    the pad. The pad lets entries of several lengths share a call, so where free memory
    does not hold them all, it can part two of one length that one GPU runs together.
    True beside gligen boxes, the one entry not read here: ComfyUI joins it to no other, and
    a call of one conditioning refuses by itself."""
    entries = cfg_dispatch.in_running_order(running, x_in)
    calls = cfg_dispatch.comfy_calls(model, entries, x_in)
    if calls is None:
        return True
    parted = [sorted(part) for call in calls for part in _by_length(entries, call, length_of)]
    return sorted(parted) == _one_gpus_calls(model, entries, x_in, length_of)
