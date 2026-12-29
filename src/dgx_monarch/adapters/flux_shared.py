"""Shard helpers the flux-family forwards share with the adapters that reuse
their control-span remap (hunyuan, lens, mage_flow, qwen_image), and what no
sharded forward of the flux family or of Qwen-Image can apply: an attention
mask, and references that mark a span of tokens. Each has one refusal and a scan
of the whole request, which the driver and every Worker rank make."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, NoReturn

import torch

from ..refusal import RefusalClass, refusal
from ..sampling_contract import custom_schedule_steps
from .base import UnsupportedModelError, _mask_is_noop, padded_row_indices, shard_seq

# The named probe that vouches the flux-family divisibility pad-row exclusion.
# flux, flux2 and longcat share one forward (the same shard, the same two drop
# sets, the same Ulysses full-sequence point), so one matrix with a leg per
# family supplies the evidence for all three. A family whose leg fails
# sets its own `usp_pad_exclusion_probe = None` and refuses an indivisible stream.
PAD_FIDELITY_PROBE = "benchmark/reports/flux_family_pad_fidelity_matrix.toml"


def _control_span_overlap(row0: int, rows: int, span_start: int, span_len: int) -> tuple[int, int, int, int] | None:
    """Map a stock global-span ControlNet add onto one rank's row window.

    Stock Flux adds control tensors over global sequence rows: the double loop
    covers img rows [0, add_len), the single loop covers joint rows [txt_len,
    txt_len + add_len). Under sequence sharding this rank holds only rows
    [row0, row0 + rows) of the divisible global stream, and the add may be
    shorter than the stream it targets (Kontext ref tokens sit past controlnet
    coverage), so re-sharding the add tensor cannot align it; compute the
    overlapping interval instead.

    Returns (local_lo, local_hi, add_lo, add_hi) slice bounds for
    `local[:, local_lo:local_hi] += add[:, add_lo:add_hi]`, or None when this
    rank's window misses the span entirely.
    """
    lo = max(row0, span_start)
    hi = min(row0 + rows, span_start + span_len)
    if lo >= hi:
        return None
    return lo - row0, hi - row0, lo - span_start, hi - span_start


def _family_shard(t: torch.Tensor, family: str, name: str, *,
                  pad_vouched: bool) -> tuple[torch.Tensor, int]:
    """Shard a stream, allowing padding only with family-specific evidence.

    A family with a passed padding probe excludes synthetic rows before every
    kernel. Without that evidence, reject an indivisible stream rather than
    attending added keys (docs/TROUBLESHOOTING.md #77).
    """
    return shard_seq(t, dim=1, allow_padding=pad_vouched, name=f"{family} {name}")


def _exact_shard(t: torch.Tensor, family: str, name: str) -> tuple[torch.Tensor, int]:
    """The strict shard, kept for out-of-tree callers only.

    Every in-tree forward calls `_family_shard`, which reads the calling
    adapter's own probe attribute; a new caller should too.
    """
    return _family_shard(t, family, name, pad_vouched=False)


def _family_drop_rows(pad_vouched: bool, segments: list[tuple[int, int]]) -> list[int] | None:
    """Return gathered pad coordinates for a family with a passed padding probe.

    Return ``None`` without a passed probe; the sharding helper rejects any
    indivisible stream in that case. With a passed probe, a divisible stream
    returns ``[]``, which the attention path treats as unpadded.
    """
    return padded_row_indices(segments) if pad_vouched else None


def _assert_ids_shard_with_tokens(*pairs: tuple[torch.Tensor, torch.Tensor]) -> None:
    """Assert that position IDs and tokens use identical shard lengths.

    Both lengths derive from the same stream, so a mismatch is a caller bug,
    not a workflow refusal.
    """
    for ids, tokens in pairs:
        assert ids.shape[1] == tokens.shape[1], (
            f"position id shard carries {ids.shape[1]} rows against "
            f"{tokens.shape[1]} token rows")


# The families whose forward ComfyUI hands a joint attention mask (comfy/model_base.py
# Flux.extra_conds, which Flux2, LongCatImage, Chroma and ChromaRadiance inherit).
MASKED_FAMILIES = frozenset({"chroma", "flux", "flux2", "longcat"})
# The families whose forward turns references of this method into a span of the whole
# image's tokens with a modulation of its own. Chroma's forward reads no references.
TIMESTEP_ZERO = "index_timestep_zero"
SPAN_REFERENCE_FAMILIES = frozenset({"flux", "flux2", "longcat", "qwen_image"})
# An entry with one of these may never reach the model: a step window, as Conditioning Set
# Timestep Range, a CLIP hook schedule and sampling itself key it, or a default conditioning.
_MAY_NOT_RUN = frozenset({"start_percent", "end_percent", "clip_start_percent", "clip_end_percent",
                          "timestep_start", "timestep_end", "default"})
# ComfyUI's schedulers that never give more steps than the request asks for. ddim_uniform can
# (12 asked give 13), and a node pack's scheduler may.
_NO_EXTRA_STEPS = frozenset({"simple", "sgm_uniform", "karras", "exponential", "beta", "normal",
                             "linear_quadratic", "kl_optimal"})


def published_mask_is_effective(extras: Mapping[str, Any], *, unreadable: bool = True) -> bool:
    """Whether ComfyUI hands the forward this entry's mask, and it is not a no-op.

    ComfyUI passes a mask on only beside ``attention_mask_img_shape``; a text
    encoder's plain keep-mask never reaches the forward. Resizing to the latent's
    tokens keeps an all-visible mask all visible, so the mask as the
    conditioning holds it answers for the resized one. ``unreadable`` is the
    answer for a mask that cannot be read.
    """
    if extras.get("attention_mask") is None or extras.get("attention_mask_img_shape") is None:
        return False
    try:
        return not _mask_is_noop(extras["attention_mask"])
    except Exception:
        return unreadable


def _cfg_is_one(value: Any) -> bool:
    try:
        return math.isclose(float(value), 1.0)
    except (TypeError, ValueError):
        return True  # unread: the negative may not run


def _takes_no_step(request: Mapping[str, Any], *, doubt: bool) -> bool:
    """Whether ComfyUI answers this request without a model call.

    It does for a Sampler Custom schedule of one sigma, for a denoise of 0, and
    for a KSampler Advanced stage that starts at or past its own end or the
    schedule's. ``doubt`` is the answer for a start past the steps asked for on
    a scheduler that may give more of them.
    """
    if request.get("kind") == "custom":
        try:
            return custom_schedule_steps(request.get("sigmas")) == 0
        except ValueError:
            return False  # the sampler refuses that schedule itself
    if float(request.get("denoise", 1.0)) <= 0.0:
        return True
    stage = request.get("advanced") or {}
    start, end = stage.get("start_at_step"), stage.get("end_at_step")
    if start is None:
        return False
    if end is not None and end <= start:
        return True
    return start >= request["steps"] and (doubt or request.get("scheduler") in _NO_EXTRA_STEPS)


def _counted_entries(topology: Any, request: Any) -> tuple[list[Mapping[str, Any]], bool]:
    """The conditioning entries a sharded forward of this render meets, and whether the
    topology splits cfg too.

    None for a topology that shards no sequence, and none for a request that
    takes no step, which calls no model. Under a cfg split each group runs one
    prompt, so what one of them carries would refuse in that group's forward
    alone while the other waited at the cfg gather. There every entry of both
    prompts counts, a doubtful one too. Without a cfg split every rank runs the
    same entries and its own forward refuses alike, so the scan leaves these
    doubts to that guard: the negative at CFG 1.0 or of a two-model guider, an
    entry with a step window, and a start past the steps asked for.

    Reads the request's own pair or the guider's, which the driver and every
    Worker rank hold alike. ``topology`` is a ``Topology`` or a Worker's dict.
    """
    degree = topology.get if isinstance(topology, Mapping) else partial(getattr, topology)
    cfg_split = int(degree("cfg", 1)) > 1
    if (int(degree("ulysses", 1)) * int(degree("ring", 1)) <= 1 or not isinstance(request, Mapping)
            or _takes_no_step(request, doubt=not cfg_split)):
        return [], cfg_split
    guider = request.get("guider")
    source = guider if isinstance(guider, Mapping) else request
    prompts = [source.get("positive")]
    if cfg_split or not (source.get("kind") == "dual_model" or _cfg_is_one(source.get("cfg"))):
        prompts.append(source.get("negative"))
    entries = [entry[1] for prompt in prompts if isinstance(prompt, list | tuple) for entry in prompt
               if isinstance(entry, list | tuple) and len(entry) > 1 and isinstance(entry[1], Mapping)]
    return [extras for extras in entries if cfg_split or not _MAY_NOT_RUN & extras.keys()], cfg_split


def carries_effective_mask(topology: Any, request: Any) -> bool:
    """Whether a sharded forward of this render meets an effective mask.

    Without a cfg split a mask that cannot be read is left to the forward's guard,
    like the other doubts (``_counted_entries``).
    """
    entries, cfg_split = _counted_entries(topology, request)
    return any(published_mask_is_effective(extras, unreadable=cfg_split) for extras in entries)


def carries_any_mask(topology: Any, request: Any) -> bool:
    """Whether a sharded forward of this render meets a mask, a no-op one included.
    ComfyUI hands Qwen-Image's forward every mask its conditioning holds."""
    return any(extras.get("attention_mask") is not None for extras in _counted_entries(topology, request)[0])


def carries_span_references(topology: Any, request: Any,
                            default_method: Callable[[], str | None] = lambda: None) -> bool:
    """Whether a sharded forward of this render meets references of the
    ``index_timestep_zero`` method. ``default_method`` answers for references that name
    none, and is asked only for those: a Qwen-Image-Edit 2511 file sets this method."""
    methods = {extras.get("reference_latents_method")
               for extras in _counted_entries(topology, request)[0]
               if extras.get("reference_latents") is not None and len(extras["reference_latents"])}
    return TIMESTEP_ZERO in methods or (None in methods and default_method() == TIMESTEP_ZERO)


def may_be_unshardable(topology: Any, request: Any) -> bool:
    """Whether the request carries anything ``refuse_unshardable_request`` refuses for some
    family. The driver asks this first and reads a checkpoint's header for no other render."""
    return (carries_any_mask(topology, request)
            or carries_span_references(topology, request, lambda: TIMESTEP_ZERO))


def loaded_reference_method(patcher: Any) -> str | None:
    """The method a loaded model gives references that name none: an attribute of
    Qwen-Image's diffusion model, a field of Flux's ``params``."""
    diffusion_model = getattr(getattr(patcher, "model", None), "diffusion_model", None)
    held = getattr(diffusion_model, "default_ref_method", None)
    return held or getattr(getattr(diffusion_model, "params", None), "default_ref_method", None)


def refuse_effective_mask(family: str) -> NoReturn:
    """Raise the one refusal of a mask the sharded forward cannot apply."""
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{family}: this render carries an effective attention mask, which the sharded USP "
        "attention kernel cannot apply. ComfyUI's Apply Style Model node attaches one when its "
        "strength_type is attn_bias and its strength is not 1.0. Use topology cfg2 on two GPUs "
        "when the render has a negative prompt and CFG above 1.0, or a one-GPU local run "
        "(mode=local, gpus_per_host=1). Both run ComfyUI's own forward, which applies the mask.",
        troubleshooting=77,
    ))


def refuse_qwen_mask() -> NoReturn:
    """Raise the one refusal of any mask on Qwen-Image's sharded forward."""
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        "qwen_image: this render's conditioning carries an attention mask over its text, which "
        "the sharded USP attention kernel has no way to apply. Run it on a cfg2 or single "
        "topology (mode=local with gpus_per_host=1; docs/MODELS.md).",
    ))


def refuse_span_references(family: str) -> NoReturn:
    """Raise the one refusal of references that mark a span of the whole image's tokens."""
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{family}: reference latents use the 'index_timestep_zero' method, which modulates "
        "a span of the whole image's tokens, and no rank of a sharded sequence holds that span. "
        "A Qwen-Image-Edit 2511 file uses this method where none is set. Set 'offset' or "
        "'index' on ComfyUI's Edit Model Reference Method node "
        "(FluxKontextMultiReferenceLatentMethod), or run on a cfg2 or single topology "
        "(mode=local with gpus_per_host=1).",
    ))


def refuse_unshardable_request(family: str | None, topology: Any, request: Any,
                               default_method: Callable[[], str | None] = lambda: None) -> None:
    """Refuse a render whose request carries what the family's sharded forward cannot apply:
    a mask, or references of the ``index_timestep_zero`` method. ``default_method`` is
    ``carries_span_references``'s."""
    refuse_masked_request(family, topology, request)
    if family == "qwen_image" and carries_any_mask(topology, request):
        refuse_qwen_mask()
    if family in SPAN_REFERENCE_FAMILIES and carries_span_references(topology, request, default_method):
        refuse_span_references(str(family))


def refuse_unshardable_render(worker: Any, family: str | None, request: Any, patcher: Any) -> None:
    """``refuse_unshardable_request`` for a Worker rank, after the load (actor/sample_protocol.py).

    It reads the loaded model's family and default method and issues no collective, so
    every rank refuses alike before the sampler's first one.
    """
    refuse_unshardable_request(family, getattr(worker, "topology", {}) or {}, request,
                               lambda: loaded_reference_method(patcher))


def refuse_masked_request(family: str | None, topology: Any, request: Any) -> None:
    """Refuse a flux-family render whose request carries a mask its sharded forward cannot apply.

    ``refuse_unshardable_request`` calls it on the driver before dispatch, with the
    family of the checkpoint header, and ``refuse_unshardable_render`` on every
    Worker rank after the load.
    """
    if family in MASKED_FAMILIES and carries_effective_mask(topology, request):
        refuse_effective_mask(str(family))
