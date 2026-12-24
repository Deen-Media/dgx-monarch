"""Which LTX samplers run the prompt and the negative in one model call, read from the prompt graph.

At any CFG but 1.0, and at 1.0 under a CFG++ sampler, ComfyUI runs both. It joins them in
one call of two clips where their conditionings agree in shape and 1.5 times its estimate
for that call is free (``comfy/samplers.py``, ``_calc_cond_batch``), and every rank then
holds both clips. For a video-only latent on LTX 2.3 or 2.5 the estimate is about 5 KB a
video row, less than one clip alone costs a rank, so ComfyUI always joins the pair where
one clip fits, and ``ltx25_activation`` charges two.

It does so only where the graph shows the pair. ComfyUI's estimate for LTXV and for video
packed with audio is far larger and splits the pair where memory is short, a cfg layout
gives each rank one clip, and a two-model guider makes two calls: one clip each. Whatever
the walk cannot read is priced as one clip, counted, and named in a refusal.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final

from .driver_spend_settings import INIT_CLASS
from .ltx25_noise_mask import (
    _CLEAR_VRAM,
    _SAMPLER_LATENT,
    _SWITCHES,
    _file_facts,
    _inputs,
    _kind,
    _one_row_a_token,
    _resolve,
    _upstream,
    link_target,
)
from .topology import sampler_keeps_uncond_at_cfg1

# This pack's samplers that carry the CFG and both conditionings themselves.
_CFG_SAMPLERS: Final[tuple[str, ...]] = (
    "DGXMonarchKSampler", "DGXMonarchKSamplerAdvanced", "DGXMonarchKSamplerPipeline")
_CUSTOM_SAMPLER: Final = "DGXMonarchSamplerCustom"
_CFG_GUIDER: Final = "DGXMonarchCFGGuider"
_ONE_CLIP_GUIDERS: Final[tuple[str, ...]] = ("DGXMonarchBasicGuider", "DGXMonarchDualModelGuider")
_SAMPLER_SELECT: Final = "KSamplerSelect"

# Nodes that hand the same clip on, or a larger one. A node with two latent outputs is not
# here: the walk does not see which one a sampler takes.
LTX_CLIP_KEEPERS: Final[tuple[str, ...]] = (
    "SetLatentNoiseMask", "LTXVFreezeLatent", "LTXVImgToVideoInplace", "LTXVAddGuide",
    "LTXVCropGuides", "LTXVLatentUpsampler")
_STOCK_SAMPLERS: Final[tuple[str, ...]] = ("KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced")
# Nodes that take the prompt and the negative and write the same facts on both, as outputs 0 and 1.
LTX_PAIR_NODES: Final[tuple[str, ...]] = ("LTXVConditioning", "LTXVAddGuide", "LTXVImgToVideo", "LTXVCropGuides")
_PAIR_CHAIN_LIMIT: Final = 32
_TEXT_ENCODE: Final = "CLIPTextEncode"
_ZERO_OUT: Final = "ConditioningZeroOut"
LTX_TEXT_LOADERS: Final[tuple[str, ...]] = ("CLIPLoader", "DualCLIPLoader", "LTXAVTextEncoderLoader")
# ComfyUI fills either text to 1024 rows, and one longer than that to more. A token holds at
# least one byte of its text, so a text of this many bytes stays within the 1024 with room for
# the encoder's own marks. An embedding's rows cannot be read from its name.
LTX_SURE_TEXT_BYTES: Final = 1000
_EMBEDDING: Final = "embedding:"


@dataclass(frozen=True, slots=True)
class CfgPair:
    """One sampler that holds two clips of ``canvas``, the guides its latent carries, and
    whether its noise mask gives each video token a timestep row."""

    canvas: str | int
    guides: tuple[str | int, ...]
    masked: bool


def cfg_pairs(prompt: Mapping[str | int, Any], grids: Mapping[str | int, int],
              sp_degree: int) -> tuple[list[CfgPair], int]:
    """The samplers of this graph that hold two clips a call, and how many on a canvas of
    ``grids`` may do so without the graph showing it.

    ``sp_degree`` carries the layout of the one loader being priced. With two Init nodes a
    sampler can run on the other one's, so no pair is sure there."""
    layout = getattr(sp_degree, "layout", None)
    if layout is not None and layout.cfg > 1:
        return [], 0
    known = layout is not None and sum(_kind(node) == INIT_CLASS for node in prompt.values()) < 2
    pairs: list[CfgPair] = []
    unread = 0
    for node in prompt.values():
        path = list(_upstream(prompt, node, _SAMPLER_LATENT))
        if not path or path[-1][0] not in grids:
            continue
        sure = _holds_two_clips(prompt, node, [_kind(passed) for _key, passed in path[:-1]])
        if sure and known:
            pairs.append(CfgPair(path[-1][0], tuple(_guides(path)),
                                 _one_row_a_token(prompt, path, grids, video_only=False)))
        elif sure is not False:
            unread += 1
    return pairs, unread


def _guides(path: list[tuple[str | int, object]]) -> Iterator[str | int]:
    """The guides on the latent a sampler takes: those added since the last crop."""
    for key, node in path:
        if _kind(node) == "LTXVCropGuides":
            return
        if _kind(node) == "LTXVAddGuide":
            yield key


def _holds_two_clips(prompt: Mapping[str | int, Any], node: object, passed: list[str]) -> bool | None:
    """Whether this sampler runs two clips in one call, or None where the graph does not show it.

    ``passed`` names the nodes between it and its canvas, nearest first."""
    kind = _kind(node)
    if kind in _STOCK_SAMPLERS:
        return False                                       # it renders on this machine, outside the mesh
    if kind in _CFG_SAMPLERS:
        guidance, sampler = _inputs(node), _inputs(node).get("sampler_name")
    elif kind == _CUSTOM_SAMPLER:
        guider, select = (prompt[key] if key is not None else None
                          for key in (link_target(prompt, node, name) for name in ("guider", "sampler")))
        if _kind(guider) in _ONE_CLIP_GUIDERS:
            return False
        if _kind(guider) != _CFG_GUIDER:
            return None
        guidance = _inputs(guider)
        sampler = _inputs(select).get("sampler_name") if _kind(select) == _SAMPLER_SELECT else None
    else:
        return None
    cfg = guidance.get("cfg")
    if isinstance(cfg, bool) or not isinstance(cfg, (int, float)) or not -1e6 < cfg < 1e6:
        return None                                        # ComfyUI's nodes take 0 to 100
    if math.isclose(cfg, 1.0) and not sampler_keeps_uncond_at_cfg1(sampler):
        return False if isinstance(sampler, str) else None
    joined = next((name for name in passed if name in ("LTXVConcatAVLatent", "LTXVSeparateAVLatent")), None)
    video_only, _factor, dual_stream = _model_facts(prompt, guidance)
    if joined == "LTXVConcatAVLatent" or video_only:
        return False
    known = (*LTX_CLIP_KEEPERS, *_STOCK_SAMPLERS, *_CFG_SAMPLERS, _CUSTOM_SAMPLER, _CLEAR_VRAM, *_SWITCHES)
    if dual_stream and all(name in known for name in passed) and _texts_join(prompt, guidance):
        return True
    return None


def _model_facts(prompt: Mapping[str | int, Any], guidance: Mapping[str, Any]) -> tuple[bool, int, bool]:
    """What the header says of the checkpoint this guidance samples (``_file_facts``)."""
    seen: set[str | int] = set()
    key = _resolve(prompt, guidance.get("model"))
    while key is not None and key not in seen and _kind(prompt[key]).startswith("DGXMonarch"):
        seen.add(key)
        name = _inputs(prompt[key]).get("unet_name")
        if name is not None:
            return _file_facts("diffusion_models", name)
        key = link_target(prompt, prompt[key], "model")
    return _file_facts("diffusion_models", None)


def _texts_join(prompt: Mapping[str | int, Any], guidance: Mapping[str, Any]) -> bool:
    """Whether ComfyUI can join the prompt and the negative: the same nodes wrote on both,
    and both texts come from one encoder at one count of rows."""
    sides = [guidance.get("positive"), guidance.get("negative")]
    for _ in range(_PAIR_CHAIN_LIMIT):
        keys = [_resolve(prompt, link) for link in sides]
        node = prompt[keys[0]] if keys[0] is not None else None
        if keys[0] != keys[1] or _kind(node) not in LTX_PAIR_NODES or [_slot(link) for link in sides] != [0, 1]:
            break
        sides = [_inputs(node).get("positive"), _inputs(node).get("negative")]
    encoders = [_text_encoder(prompt, link) for link in sides]
    return encoders[0] is not None and encoders[0] == encoders[1]


def _slot(link: object) -> object:
    return link[1] if isinstance(link, (list, tuple)) and len(link) > 1 else None


def _text_encoder(prompt: Mapping[str | int, Any], link: object) -> str | int | None:
    """The loader behind a prompt of a sure row count, or behind its zeroed copy, else None."""
    key = _resolve(prompt, link)
    if key is not None and _kind(prompt[key]) == _ZERO_OUT:
        key = link_target(prompt, prompt[key], "conditioning")
    if key is None or _kind(prompt[key]) != _TEXT_ENCODE:
        return None
    text = _inputs(prompt[key]).get("text")
    if not isinstance(text, str) or _EMBEDDING in text or len(text.encode(errors="replace")) > LTX_SURE_TEXT_BYTES:
        return None
    loader = link_target(prompt, prompt[key], "clip")
    return loader if loader is not None and _kind(prompt[loader]) in LTX_TEXT_LOADERS else None
