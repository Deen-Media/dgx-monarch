"""Worker application of MiniMax H3 context windows on the per-render clone.

The windows are ComfyUI's own: ``MiniMaxH3ContextWindowsNode.execute`` puts its
context handler and its two sampling wrappers on the clone, stock
``calc_cond_batch`` runs each window as one ordinary model call on a shorter
clip, and the sharded H3 forward splits that call's packed sequence as it
splits a whole clip, rebuilding the layout from the windowed payload
(adapters/minimax_h3.py). Windows are cut above the forward and sequence
parallelism splits inside it, so the two never cut the same axis twice.

This module adds only the belt in front of it. ``assert_supported`` runs inside
run_sample's load guard (actor/sample_protocol.py): a checkpoint that is not
MiniMax H3 and a two-checkpoint guider read the same request and header on
every rank, while a Worker whose ComfyUI lacks the stock node is a host fact,
so a one-sided refusal there takes the readiness exchange and the healthy peer
refuses too rather than waiting at the first collective.
``assert_sequential_supported`` runs before this sample loads models. An
explicit topology can load them earlier. An older stock node has no
sequential input. The sharded forward refuses the latent mask that
sequential steps use to hold the carried frames.
"""
from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from typing import Any

from ..h3_context_windows import (
    DUAL_MODEL_REASON,
    FIELD,
    SEQUENTIAL_KEYS,
    STOCK_NODE_MISSING,
    ContextWindowsWire,
    family_refusal_reason,
    is_sequential,
    normalize_context_windows,
    sequential_refusal_reason,
)
from ..h3_guidance import check_window_guidance, refuse_whole_clip_negative, separate_negative
from ..refusal import RefusalClass, refusal

TROUBLESHOOTING = 142


def spec_of(request: dict) -> ContextWindowsWire | None:
    """The request's context-window wire value, or None without the node."""
    return normalize_context_windows((request.get("model") or {}).get(FIELD))


def stock_node() -> Any:
    """ComfyUI's MiniMax H3 context-window node, or None on ComfyUI 0.43 and older."""
    try:
        from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode
    except ImportError:
        return None
    return MiniMaxH3ContextWindowsNode


def stock_takes_sequential(node: Any) -> bool:
    """Whether the stock node's execute takes the sequential inputs (ComfyUI master from 2026-12-06)."""
    if node is None:
        return False
    parameters = inspect.signature(node.execute).parameters
    return all(name in parameters for name in SEQUENTIAL_KEYS)


def assert_sequential_supported(request: dict, topology: Mapping[str, Any]) -> None:
    """Refuse unsupported sequential steps inside the sample load guard."""
    wire = spec_of(request)
    sp = int(topology.get("ulysses", 1)) * int(topology.get("ring", 1))
    reason = sequential_refusal_reason(
        wire, sp=sp, stock_takes_input=stock_takes_sequential(stock_node()))
    if reason is not None:
        from ..adapters.base import UnsupportedModelError

        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS, f"{reason} Or set sequential_steps to 0 to sample every step of "
            "the windows jointly instead.", troubleshooting=TROUBLESHOOTING))
    check_window_guidance(wire, request)


def _check_window_shapes(executor, x, *args, **kwargs):
    """Stock can skip a negative entirely, so check the call it actually makes.

    Every sequence rank has the same packed input and shapes. Stock has
    already grouped the conditions after the free-memory exchange. This
    runs before unpacking and before the forward splits rows or gathers weights.
    """
    shapes = kwargs.get("latent_shapes")
    if shapes and sum(math.prod(s[1:]) for s in shapes) > math.prod(x.shape[1:]):
        refuse_whole_clip_negative()
    return executor(x, *args, **kwargs)


def assert_supported(request: dict, family: str | None) -> None:
    """Refuse, class P, a windowed render this Worker cannot run as stock does."""
    uncond = request.get("uncond_model") or {}
    reason = DUAL_MODEL_REASON if uncond.get(FIELD) is not None else None
    if reason is None and spec_of(request) is not None:
        reason = family_refusal_reason(family)
        if reason is None and stock_node() is None:
            reason = STOCK_NODE_MISSING
    if reason is not None:
        from ..adapters.base import UnsupportedModelError

        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS, f"{reason} Without the node, the graph samples the clip whole "
            "instead.", troubleshooting=TROUBLESHOOTING))


def apply(render_patcher: Any, request: dict) -> Any:
    """Return ``render_patcher`` with the request's windows on a clone, or unchanged."""
    wire = spec_of(request)
    if wire is None:
        return render_patcher
    node = stock_node()
    # The belts refused both of these inside the load guard; never hand stock
    # a render it would sample otherwise.
    if node is None:
        from ..adapters.base import UnsupportedModelError

        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS, f"{STOCK_NODE_MISSING} Without the node, the graph samples the "
            "clip whole instead.", troubleshooting=TROUBLESHOOTING))
    reason = sequential_refusal_reason(wire, sp=1, stock_takes_input=stock_takes_sequential(node))
    if reason is not None:
        from ..adapters.base import UnsupportedModelError

        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS, f"{reason} Or set sequential_steps to 0 to sample every step of "
            "the windows jointly instead.", troubleshooting=TROUBLESHOOTING))
    sequential =({"sequential_steps": wire["sequential_steps"], "carry_frames": wire["carry_frames"]}
                  if "sequential_steps" in wire else {})
    clone = node.execute(
        render_patcher, wire["context_length"], wire["context_overlap"], wire["fuse_method"],
        wire["freenoise"], split_conds_to_windows=wire["split_conds_to_windows"], **sequential)[0]
    if is_sequential(wire) and separate_negative(request):
        from comfy.patcher_extension import WrappersMP

        clone.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "dgxm_h3_window_shapes", _check_window_shapes)
    return clone
