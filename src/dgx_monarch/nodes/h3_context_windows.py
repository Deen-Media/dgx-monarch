"""Driver-side node that carries ComfyUI's MiniMax H3 context windows to the Workers."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from ..constants import MODEL_TYPE, NODE_CATEGORY
from ..h3_context_windows import (
    ContextWindowsWire,
    freeze_context_windows,
    graph_windows,
    is_sequential,
    normalize_context_windows,
)
from .common import ModelSpec


class DGXMonarchMiniMaxH3ContextWindows:
    """Stock MiniMaxH3ContextWindows's widgets, applied on every Worker.

    The names, order, defaults and ranges are stock's (ComfyUI 0.44.0,
    comfy_extras/nodes_context_windows.py), so a graph advisor swap keeps every
    value; the two optional inputs are the ones ComfyUI master added on
    2026-12-06. Each Worker applies ComfyUI's own node to its render clone
    (actor/context_windows_render.py). Chained nodes behave as stock's do: the
    stock node replaces the one context handler a model holds, so a later node
    replaces an earlier one. The schema stays literal for the Studio inventory;
    tests/test_h3_context_windows.py holds it to h3_context_windows.py's
    constants, and the comfy test to stock's.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MODEL_TYPE,),
                "context_length": ("INT", {"default": 124, "min": 22, "max": 16384, "step": 17}),
                "context_overlap": ("INT", {"default": 39, "min": 5, "step": 17}),
                "fuse_method": (["pyramid", "relative", "flat", "overlap-linear"], {"default": "pyramid"}),
                "freenoise": ("BOOLEAN", {"default": True, "advanced": True}),
                "split_conds_to_windows": ("BOOLEAN", {"default": False, "advanced": True}),
            },
            "optional": {
                "sequential_steps": ("INT", {"default": 0, "min": 0, "max": 10000}),
                "carry_frames": ("INT", {"default": 5, "min": 5, "max": 16384, "step": 17}),
            },
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Samples a long MiniMax H3 clip as overlapping windows on every Worker, as ComfyUI's "
        "MiniMax H3 Context Windows node does: each window is one model call on a shorter "
        "clip, and sequence parallelism splits each window as it splits a whole clip. Lengths "
        "are frames of the form 17n + 5. Sequential steps above 0 need a ComfyUI newer than "
        "0.47 and a single-GPU render, since they hold the carried frames with a latent mask. "
        "It needs ComfyUI 0.44.0 or newer on every host, and it refuses on a checkpoint that is "
        "not MiniMax H3 (docs/TROUBLESHOOTING.md #142)."
    )

    def patch(self, model: ModelSpec, context_length: int, context_overlap: int,
              fuse_method: str, freenoise: bool, split_conds_to_windows: bool = False,
              sequential_steps: int = 0, carry_frames: int = 5):
        spec = freeze_context_windows(graph_windows(
            context_length=context_length,
            context_overlap=context_overlap,
            fuse_method=fuse_method,
            freenoise=freenoise,
            split_conds_to_windows=split_conds_to_windows,
            sequential_steps=sequential_steps,
            carry_frames=carry_frames,
        ))
        return (replace(model, context_windows=spec),)


def proven_windows(prompt: object) -> list[tuple[Mapping, ContextWindowsWire]] | None:
    """The windows each DGX Monarch node that takes a model or a guider runs,
    or None where any one of them runs none, its windows do not read, or they
    sample sequential steps (``h3_activation.model_windows`` says why).

    A node runs the windows of the nearest windows node on its model chain,
    since a later one replaces an earlier one, as stock's does. Only nodes
    ComfyUI will run count (``graph_live.live_nodes``). The loader site prices
    the largest window only on this proof: anything short of it is the whole clip.
    """
    from .graph_live import is_link, live_nodes
    from .render_validation import _MODEL_LINK_KEYS, _MODEL_WALK_LIMIT, _SAMPLER_MODEL_KEYS

    if not isinstance(prompt, Mapping):
        return None
    nodes = {str(key): node for key, node in prompt.items() if isinstance(node, Mapping)}

    def windows_on(link: Any) -> ContextWindowsWire | None:
        for _ in range(_MODEL_WALK_LIMIT):
            node = nodes.get(str(link[0])) if is_link(link) else None
            inputs = node.get("inputs") if node is not None else None
            if node is None or not isinstance(inputs, Mapping):
                return None
            kind = node.get("class_type")
            if kind == DGXMonarchMiniMaxH3ContextWindows.__name__:
                try:  # the widgets as the node's own patch reads them
                    wire = normalize_context_windows(graph_windows(**inputs))
                except (KeyError, TypeError, ValueError):
                    return None
                return None if is_sequential(wire) else wire  # no record of that pass's peak
            keys = _MODEL_LINK_KEYS.get(str(kind), ())
            if not keys:
                return None
            link = inputs.get(keys[0])   # a guider's windows ride on its positive model
        return None

    found: list[tuple[Mapping, ContextWindowsWire]] = []
    for key in live_nodes(nodes):
        kind, inputs = nodes[key].get("class_type"), nodes[key].get("inputs")
        if (not str(kind).startswith("DGXMonarch") or kind in _MODEL_LINK_KEYS
                or not isinstance(inputs, Mapping)):
            continue
        for link in (inputs.get(name) for name in _SAMPLER_MODEL_KEYS):
            if is_link(link):
                wire = windows_on(link)
                if wire is None:
                    return None
                latent = inputs.get("latent_image")
                if latent is None or not is_link(latent):
                    return None
                canvas = nodes.get(str(latent[0]))
                if canvas is None:
                    return None
                found.append((canvas, wire))
    return found or None


def graph_activation_bytes(prompt: object, sp_degree: int, *, family: str) -> tuple[int, str]:
    """The loader site's MiniMax H3 activation charge, at the largest window
    wherever the graph proves every sampler runs windows (``proven_windows``)."""
    from .. import h3_activation

    try:
        windows = proven_windows(prompt)
    except Exception:  # an unread graph proves no windows: the whole clip
        windows = None
    return h3_activation.graph_activation_bytes(prompt, sp_degree, family=family, windows=windows)
