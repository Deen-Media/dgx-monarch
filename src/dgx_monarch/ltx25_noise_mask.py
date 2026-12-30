"""What a latent noise mask makes an LTX render hold, read from the prompt graph.

ComfyUI keeps LTX 2.3 and 2.5's video modulation one row a latent frame while every
frame of the latent noise mask holds one value, and one row a token once any frame holds
two (``LTXAVModel._process_input``, ``has_spatial_mask``). Even then it makes a part of it
one row a token first, and cuts that to one a frame after
(``LTXAVModel._prepare_timestep``). The older video-only LTXV has no per-frame form: any
noise mask gives it one row a token (``LTXBaseModel._prepare_timestep``). Every rank makes
those rows for the whole clip, and ``ltx25_activation`` charges them.

The walk goes back from each sampler's latent to its canvas. Image to video, guides and a
frozen latent set a mask of their own, which is even. A mask on the audio latent gives the
video one of ones. A mask that a later node replaces or drops charges nothing. A mask
counts as uneven unless the graph shows it is even. A node this walk does not know ends
it: a mask set after that node is counted and not charged, and one set before it is
neither. Pure but for two safetensors headers: only a file says that its model is LTXV,
or that its IC-LoRA takes a reduced guide.
"""
from __future__ import annotations

import enum
import functools
import os
from collections.abc import Iterator, Mapping
from typing import Any, Final

# The input a video latent comes in by, for each node that hands it on. A sampler's is
# ``latent_image``, which also ends the walk at a node that has none.
LTX_LATENT_INPUTS: Final[Mapping[str, str]] = {
    "SetLatentNoiseMask": "samples", "LTXVFreezeLatent": "latent",
    "LTXVImgToVideoInplace": "latent", "LTXVAddGuide": "latent",
    "LTXVAddLatentGuide": "latent", "LTXVAddGeneratedKeyframes": "latent",
    "LTXVGeneratedKeyframesToGuides": "latent", "LTXVSeparateGeneratedKeyframes": "latent",
    "LTXVCropGuides": "latent", "LTXVLatentUpsampler": "samples",
    "LTXVConcatAVLatent": "video_latent", "LTXVSeparateAVLatent": "av_latent",
}
_SAMPLER_LATENT: Final = "latent_image"
# This pack's own node that hands a latent on, by ``samples``. Not in the table above,
# whose names a canary contract looks up in ComfyUI.
_CLEAR_VRAM: Final = "DGXMonarchClearVRAM"
# ComfyUI's If/Else Switch and Soft Switch hand on one branch.
_SWITCHES: Final[tuple[str, ...]] = ("ComfySwitchNode", "ComfySoftSwitchNode")
_CONCAT: Final = "LTXVConcatAVLatent"
_UPSAMPLER: Final = "LTXVLatentUpsampler"
# Nodes that only hand the latent on, and the upsampler, which drops the mask. Every other
# node above leaves a mask on it.
_NO_MASK_OF_ITS_OWN: Final[tuple[str, ...]] = (_CONCAT, "LTXVSeparateAVLatent", _UPSAMPLER)
# Nodes that start a latent with a mask on it, and nodes that set the mask they are given.
_MASKED_STARTS: Final[tuple[str, ...]] = ("LTXVImgToVideo", "VAEEncodeForInpaint")
_MASK_SETTERS: Final[tuple[str, ...]] = ("SetLatentNoiseMask", "VAEEncodeForInpaint")

# Nodes whose mask or image holds one value everywhere, and the nodes that keep every
# plane even when all they read is, by the prefix of the inputs they read.
LTX_EVEN_MASK_SOURCES: Final[tuple[str, ...]] = ("SolidMask", "EmptyImage")
LTX_EVEN_MASK_KEEPERS: Final[Mapping[str, str]] = {
    "InvertMask": "mask", "ThresholdMask": "mask", "MaskToImage": "mask",
    "BatchMasksNode": "mask", "ImageToMask": "image", "RepeatImageBatch": "image",
    "ImageBatch": "image", "BatchImagesNode": "image",
}


class Mask(enum.IntEnum):
    """What the noise mask on a sampler's latent makes ComfyUI hold, the dearer the higher."""

    NONE = 0
    EVEN = 1            # one value in every frame: rows a token, made and cut to one a frame
    UNEVEN = 2          # a timestep row for every video token


def _inputs(node: object) -> Mapping[str, Any]:
    inputs = node.get("inputs") if isinstance(node, Mapping) else None
    return inputs if isinstance(inputs, Mapping) else {}


def _kind(node: object) -> str:
    return str(node.get("class_type")) if isinstance(node, Mapping) else ""


def _resolve(prompt: Mapping[str | int, Any], link: object) -> str | int | None:
    """The key in ``prompt`` that a link in API format, ``[id, slot]``, points at."""
    if not isinstance(link, (list, tuple)) or not link:
        return None
    target = link[0]
    if isinstance(target, bool) or not isinstance(target, (str, int)):
        return None
    # A graph may key nodes by strings or numbers. Return the actual key so the
    # caller can associate a guide with its canvas. Decimal strings get the
    # opposite spelling too, but ``"030"`` stays distinct from node ``30``.
    keys: tuple[str | int, ...] = (
        (target, str(target)) if isinstance(target, int) else (target,)
    )
    if (isinstance(target, str) and target.isascii() and target.isdecimal()
            and str(int(target)) == target):
        keys += (int(target),)
    for key in keys:
        if key in prompt:
            return key
    return None


def link_target(
    prompt: Mapping[str | int, Any], node: object, name: str,
) -> str | int | None:
    """The node id the input link ``name`` of ``node`` points at."""
    return _resolve(prompt, _inputs(node).get(name))


def _upstream(
    prompt: Mapping[str | int, Any], node: object, name: str,
) -> Iterator[tuple[str | int, object]]:
    """Each node the latent at input ``name`` came through, last its canvas."""
    seen: set[str | int] = set()
    while (key := link_target(prompt, node, name)) is not None and key not in seen:
        seen.add(key)
        node = prompt[key]
        yield key, node
        name = "samples" if _kind(node) == _CLEAR_VRAM else LTX_LATENT_INPUTS.get(_kind(node), _SAMPLER_LATENT)
        choice = _inputs(node).get("switch")
        if _kind(node) in _SWITCHES and isinstance(choice, bool):
            name = "on_true" if choice else "on_false"


def masked_canvases(
    prompt: Mapping[str | int, Any], grids: Mapping[str | int, int], *,
    video_only: bool = False,
) -> tuple[dict[str | int, Mask], int]:
    """The canvases some sampler renders under a noise mask, each with the dearest one, and
    how many such latents reach no canvas of ``grids``, which holds each canvas's rows a frame.

    A canvas is charged at its own size though the walk may pass an upsampler: the later
    stage holds more rows, so the charge stays below what it needs."""
    masked: dict[str | int, Mask] = {}
    unplaced: set[str | int] = set()
    for node in prompt.values():
        path = list(_upstream(prompt, node, _SAMPLER_LATENT))
        if not path:
            continue
        end = path[-1][0]
        mask = mask_on(prompt, path, grids, video_only=video_only)
        if mask and end in grids:
            masked[end] = max(mask, masked.get(end, Mask.NONE))
        elif mask:
            unplaced.add(end)
    return masked, len(unplaced)


def mask_on(prompt: Mapping[str | int, Any], path: list[tuple[str | int, object]],
            grids: Mapping[str | int, int], *, video_only: bool) -> Mask:
    """The noise mask on the latent that came down ``path``, nearest node first."""
    even = Mask.UNEVEN if video_only else Mask.EVEN        # LTXV holds a row a token under any mask
    found = Mask.NONE
    for _key, node in path:
        kind = _kind(node)
        if kind == _UPSAMPLER:
            break                                          # it drops the mask
        if kind in _MASK_SETTERS:                          # it replaces the mask
            return even if _is_even(prompt, _inputs(node).get("mask")) else Mask.UNEVEN
        if kind == "LTXVFreezeLatent":
            return even
        if ((kind == "LTXVAddGuide" and guide_reduction(prompt, node) > 1)
                or (kind == "LTXVAddLatentGuide" and _guide_is_smaller(prompt, node, grids, path[-1][0]))):
            return Mask.UNEVEN  # ComfyUI spreads the guide's rows and masks the gaps between them
        if _leaves_a_mask(node) or (kind == _CONCAT and _audio_is_masked(prompt, node)):
            found = even        # one set before it stays under it
    return found


def _leaves_a_mask(node: object) -> bool:
    """Whether the latent this node hands on has a noise mask, whatever came in."""
    kind = _kind(node)
    if kind == "LTXVImgToVideoInplace" and _inputs(node).get("bypass") is True:
        return False
    return kind in _MASKED_STARTS or (kind in LTX_LATENT_INPUTS and kind not in _NO_MASK_OF_ITS_OWN)


def _audio_is_masked(prompt: Mapping[str | int, Any], concat: object) -> bool:
    """Whether the audio latent joined here has a noise mask: ComfyUI then gives a video
    without one a mask of ones.

    Audio split off a joint latent has a mask wherever either part of that one had."""
    waiting = [concat]
    seen: set[str | int] = set()
    while waiting:
        for key, node in _upstream(prompt, waiting.pop(), "audio_latent"):
            if key in seen or _kind(node) == _UPSAMPLER:
                break
            seen.add(key)
            if _leaves_a_mask(node):
                return True
            if _kind(node) == _CONCAT:
                waiting.append(node)
    return False


def _is_even(prompt: Mapping[str | int, Any], mask: object) -> bool:
    """Whether the graph shows that every plane of this mask holds one value.

    ComfyUI resizes the mask to the latent (``comfy.utils.reshape_mask``), and an even
    plane stays even, also where it blends with the next in time. Only a value other than
    0, 0.5 or 1 on a mask smaller than the latent can round unevenly; that is not charged.
    """
    waiting: list[object] = [mask]
    seen: set[str | int | None] = set()
    while waiting:
        key = _resolve(prompt, waiting.pop())
        node = prompt[key] if key is not None else None
        kind = _kind(node)
        if key in seen or kind in LTX_EVEN_MASK_SOURCES:
            continue
        seen.add(key)
        if kind not in LTX_EVEN_MASK_KEEPERS:
            return False
        for name, value in _inputs(node).items():
            if str(name).startswith(LTX_EVEN_MASK_KEEPERS[kind]):
                waiting.extend(value.values() if isinstance(value, Mapping) else (value,))
    return True


def _guide_is_smaller(prompt: Mapping[str | int, Any], node: object,
                      grids: Mapping[str | int, int], canvas: str | int) -> bool:
    """Whether the graph shows a guide latent smaller than the canvas it is pinned to."""
    path = list(_upstream(prompt, node, "guiding_latent"))
    if not path or any(_kind(passed) == "LTXVLatentUpsampler" for _key, passed in path):
        return False
    return 0 < grids.get(path[-1][0], 0) < grids.get(canvas, 0)


@functools.lru_cache(maxsize=16)
def _header_facts(path: str, _mtime_ns: int, _size: int) -> tuple[bool, int, bool]:
    """Whether the file is a video-only LTXV, by ComfyUI's own test (comfy/model_detection.py),
    the guide reduction its metadata asks for, as ``GetICLoRAParameters`` reads it, and
    whether the file is LTX 2.3 or 2.5, by the same test."""
    from .adapters.detect import detect_family_from_keys
    from .ltx25_degree import LTX_FAMILY
    from .safetensors_header import read_safetensors_header

    header = read_safetensors_header(path)
    ltx = detect_family_from_keys(list(header.tensors)) == LTX_FAMILY
    audio = any(name.endswith("audio_adaln_single.linear.weight") for name in header.tensors)
    factor = next((value for key, value in header.metadata.items()
                   if key.endswith("reference_downscale_factor")), "1")
    try:
        return ltx and not audio, max(1, round(float(factor))), ltx and audio
    except (TypeError, ValueError):
        return ltx and not audio, 1, ltx and audio


def _file_facts(folder: str, name: object) -> tuple[bool, int, bool]:
    """``_header_facts`` of a model file by its widget name; a file that cannot be read shows nothing."""
    try:
        import folder_paths

        path = str(folder_paths.get_full_path(folder, name))
        stat = os.stat(path)
        return _header_facts(path, stat.st_mtime_ns, stat.st_size)
    except Exception:
        return False, 1, False


def video_only_checkpoint(prompt: Mapping[str | int, Any]) -> bool:
    """Whether every model the DGX Monarch loaders of this graph name is a video-only LTXV.

    A graph that also loads another model does not say which one a mask meets."""
    names = {_inputs(node)["unet_name"] for node in prompt.values()
             if _kind(node).startswith("DGXMonarch") and isinstance(_inputs(node).get("unet_name"), str)}
    return bool(names) and all(_file_facts("diffusion_models", name)[0] for name in names)


def guide_reduction(prompt: Mapping[str | int, Any], guide: object) -> int:
    """How many times smaller than the canvas, along each side, the IC-LoRA wired to this guide asks for it."""
    parameters = link_target(prompt, guide, "iclora_parameters")
    if parameters is None:
        return 1
    loader = link_target(prompt, prompt[parameters], "iclora_model")
    name = _inputs(prompt[loader]).get("lora_name") if loader is not None else None
    return _file_facts("loras", name)[1] if isinstance(name, str) else 1


def unplaced_mask_clauses(count: int) -> list[str]:
    """Name the noise masks on a latent whose size the graph does not state, if any."""
    if not count:
        return []
    return [f"{count} noise mask(s) sit on a latent whose "
            "size this graph does not state and are not charged"]
