"""Driver preflights for the per-render model patches (Skip Layer Guidance, MiniMax H3
context windows and their sequential steps, the SD3 and MiniMax H3 shifts, LoRA), for a
quantization kind a family has not measured on a sharded layout, for MOSS-Image reference
images and text attention bias, for UltraTex view conditioning, and for a mask or references
the Flux family or Qwen-Image cannot shard.

Each runs from nodes/render_submit.py once the topology is resolved, before the render is
sent. Those that take no topology also run before the first-use check, which can load the
model on every Worker, and the others before a consent card (attention_waiver_preflight.py):
the fleet's size can change until the submit, which asks again. A fixed layout can load the
model in the loader node, before them all.
Each fails open where it cannot read its facts: the Worker belts (actor/guidance_render.py,
actor/context_windows_render.py, actor/model_sampling_render.py) still guard Skip Layer Guidance,
the context windows and the H3 shift, the shift guard refuses only a config that says multiplier
1.0 outright, the model store refuses a LoRA on a refused quantized file on every Worker
(lora_quant_guard.py), the MOSS-Image sharded forward refuses reference images on every rank,
and every Worker rank scans the whole request for the bias, UltraTex views, masks and
references before sampling (actor/sample_protocol.py).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .. import family_select, h3_guidance, h3_sigma_shift, lora_quant_guard
from ..log import get_logger
from ..model_sampling import normalize_model_sampling, sampling_kind
from ..refusal import RefusalClass, refusal
from ..skip_layer_guidance import (
    normalize_skip_layer_guidance,
    skip_layer_guidance_active,
    skip_layer_guidance_refusal_reason,
)

log = get_logger(__name__)


def preflight_model_patches(model: Any, topo: Any, request: Mapping[str, Any], warn: bool = True) -> None:
    """The one driver entry as the render is sent: the checks that take the topology, and those that take none."""
    from . import auto_streams, split_models_preflight

    preflight_skip_layer_guidance(model, topo, request)
    preflight_effective_mask(model, topo, request)
    preflight_without_topology(model, request, warn)
    preflight_sharded_quant(model, topo, request.get("uncond_model"))
    split_models_preflight.preflight_split_models(model, topo, request.get("uncond_model"))
    auto_streams.preflight_explicit_ulysses_dual_heads(model, topo, request)


def preflight_without_topology(model: Any, request: Mapping[str, Any], warn: bool = True) -> None:
    """The checks that take no topology, on every model. They only read and raise; ``warn`` off keeps them silent."""
    from . import cogvideo_sampling

    preflight_context_windows(model, request)
    preflight_shift_node(model)
    uncond = request.get("uncond_model")
    if uncond is not None:
        preflight_shift_node(uncond)
    cogvideo_sampling.preflight_unit_input(model, request.get("sampler_object"), uncond, warn)
    preflight_lora_quant(model, uncond)
    if h3_guidance.missing_text(request.get("guider") or {}, unconditional=True):
        family = (_sniffed_family(model) if uncond is None else
                  _sniffed_family_of_request(uncond, family_select.override_for_model(model)))
        h3_guidance.check_negative_text(request, family)


def honouring_families() -> frozenset[str]:
    """Families whose sharded forward is shown to honor ComfyUI's block replacement."""
    from ..adapters import ADAPTERS

    return frozenset(a.family for a in ADAPTERS if getattr(a, "sp_honours_block_replace", False))


def _sniffed_checkpoint(unet_name: Any, override: str | None) -> tuple[str, str] | None:
    """(family, quant kind) from a checkpoint's header, or None when it cannot be read."""
    try:
        import folder_paths

        from ..adapters.detect import sniff_checkpoint

        path = folder_paths.get_full_path("diffusion_models", unet_name)
        if path is None:
            return None
        family, quant_kind = sniff_checkpoint(path)
        return family_select.effective_family(family, override), quant_kind
    except Exception:
        return None


def _named_layer_kind(unet_name: Any, reader: str) -> str | None:
    """A file's kind by its layer records, through one of adapters/layer_records.py's readers; None when they do not say."""
    try:
        import folder_paths

        from ..adapters import layer_records

        path = folder_paths.get_full_path("diffusion_models", unet_name)
        return None if path is None else getattr(layer_records, reader)(path)
    except Exception:
        return None


def _named_int8_kind(unet_name: Any) -> str | None:
    """What a file with an int8 header is by its layer records: "w4a4", "int8", or None when they do not say."""
    return _named_layer_kind(unet_name, "name_int8_header_kind")


def _sniffed_family(model: Any) -> str | None:
    """The checkpoint family from its header, or None when it cannot be read."""
    try:
        sniffed = _sniffed_checkpoint(model.unet_name, family_select.override_for_model(model))
    except Exception:
        return None
    return None if sniffed is None else sniffed[0]


def preflight_lora_quant(model: Any, uncond: Any = None) -> None:
    """Refuse a LoRA on a quantized file whose LoRA render is wrong or unmeasured (#129).

    Checks the model and the unconditional model of a two-checkpoint guider,
    a ModelSpec or a model request dict alike. A header is read only for a
    model that carries a LoRA, and an unreadable one passes: every Worker's
    model store refuses the same pair before any LoRA build or bake.
    """
    for target in (model, uncond):
        if isinstance(target, Mapping):
            unet_name, loras = target.get("unet_name"), target.get("loras")
        else:
            unet_name, loras = getattr(target, "unet_name", None), getattr(target, "loras", None)
        if not loras or not unet_name:
            continue
        sniffed = _sniffed_checkpoint(unet_name, family_select.override_for_model(model))
        if sniffed is None:
            continue
        family, kind = sniffed
        open_question = False
        if lora_quant_guard.header_kind_is_open(family, kind):
            # A ConvRot W4A4 header reads int8 too. The file's own layer
            # records say which it is; with none readable the refusal
            # describes both kinds instead of calling the file INT8.
            named = _named_int8_kind(unet_name)
            kind, open_question = (named, False) if named is not None else (kind, True)
        lora_quant_guard.assert_lora_quant_supported(
            family, kind, list(loras), int8_or_w4a4=open_question)


# The quantized kinds the driver can name before dispatch: a header reads fp8
# (a block-scaled file's too), int8 or w4a8, an fp8 weight_dtype cast makes fp8
# of a full-precision file, and a file's layer records name w4a4 behind an int8
# header and mxfp8 or nvfp4 behind an fp8 one. Any other reading is left to
# the Worker, which sees the loaded model.
_KINDS_NAMED_BEFORE_DISPATCH = frozenset({"fp8", "mxfp8", "nvfp4", "int8", "w4a8", "w4a4"})
# Read-only after import: a header that covers several kinds, the reader of the records that name one, and the kinds.
_OPEN_HEADERS = {"fp8": ("name_fp8_header_kind", "an FP8, an MXFP8 and an NVFP4 file all do"),
                 "int8": ("name_int8_header_kind", "an INT8 and a ConvRot W4A4 file both do")}


def preflight_sharded_quant(model: Any, topo: Any, uncond: Any = None) -> None:
    """Refuse, before dispatch, a kind its family has not measured on a sharded layout.

    The Worker's own check (adapters/cfg_parallel.py assert_sp_quant_supported,
    called once the file is loaded) stays the authority; this is the same
    check, with the same words, on what the driver can read without loading
    anything, so that the user is not made to wait for every rank to load a
    whole file that cannot run on the chosen layout. It reads the header, and
    for an int8 or fp8 one the file's layer records, which name the kind (a
    ConvRot W4A4 file reads int8). Only a family that lists the kinds it measured has
    a check at all, an unreadable file passes, and so does every kind the
    driver cannot name for certain.
    """
    sp = int(getattr(topo, "ulysses", 1)) * int(getattr(topo, "ring", 1))
    cfg = int(getattr(topo, "cfg", 1))
    if sp <= 1 and cfg <= 1:
        return
    from ..adapters import ADAPTERS, cfg_parallel

    for target in (model, uncond):
        if isinstance(target, Mapping):
            unet_name, options = target.get("unet_name"), target.get("options")
        else:
            unet_name, options = getattr(target, "unet_name", None), getattr(target, "options", None)
        if not unet_name:
            continue
        sniffed = _sniffed_checkpoint(unet_name, family_select.override_for_model(model))
        if sniffed is None:
            continue
        family, kind = sniffed
        adapter = next((a for a in ADAPTERS if getattr(a, "family", None) == family), None)
        if adapter is None or getattr(adapter, "sp_validated_quants", None) is None:
            continue
        read_from, kind_note = "the file's header", ""
        weight_dtype = str((options or {}).get("weight_dtype", "default")) if isinstance(options, Mapping) else ""
        if kind in ("bf16", "fp16", "fp32") and weight_dtype.startswith("fp8"):
            kind, read_from = "fp8", "the file under the loader's fp8 weight_dtype"
        elif kind in _OPEN_HEADERS:
            # Where the records do not say, the refusal names every kind the reading covers.
            reader, covered = _OPEN_HEADERS[kind]
            named = _named_layer_kind(unet_name, reader)
            if named is None:
                kind_note = f", as the header of {covered}"
            else:
                kind, read_from = named, "the file by its layer records"
        if kind not in _KINDS_NAMED_BEFORE_DISPATCH:
            continue
        # The Worker's own clause (actor/worker.py _inject_for_topology): a
        # two-checkpoint guider at cfg2 runs a whole batch on each rank.
        dual_model_cfg = (
            bool(getattr(adapter, "dual_model_cfg_supported", False))
            and cfg == 2 and sp == 1
            and int(getattr(topo, "world", 0) or 0) == 2
            and not bool(getattr(topo, "fsdp", False)))
        cfg_parallel.assert_sp_quant_supported(
            adapter, sp, kind, cfg=cfg, dual_model_cfg=dual_model_cfg, read_from=read_from,
            kind_note=kind_note)


def renders_on_one_gpu(topo: Any) -> bool:
    """Whether the resolved topology is one GPU: world 1 and no degree above one."""
    degrees = [int(getattr(topo, name, 1)) for name in ("world", "ulysses", "ring", "cfg", "dp")]
    return max(degrees) == 1 and not getattr(topo, "fsdp", False)


def preflight_moss_image_reference_images(model: Any, ref_summary: Any, topo: Any) -> None:
    """Refuse MOSS-Image reference images on every topology but one GPU (#130).

    ``ref_summary`` is the sampler's (has references, method) pair, read from
    the raw conditioning before the wire packs it. Stock MOSS-Image uses the
    references whatever the method, so only their presence counts. The header
    is read only for a render that carries references off one GPU, and an
    unreadable one passes: on every topology but one GPU each Worker's cond
    bind (adapters/moss_image.py) refuses alike before stock runs a block over
    the references, and the sharded forward refuses again.
    """
    if not ref_summary or not ref_summary[0] or renders_on_one_gpu(topo):
        return
    if _sniffed_family(model) != "moss_image":
        return
    from ..adapters.base import UnsupportedModelError
    from ..adapters.moss_image_seams import REFERENCE_IMAGES_REFUSAL

    raise UnsupportedModelError(REFERENCE_IMAGES_REFUSAL)


def carries_context_attention_bias(request: Mapping[str, Any], *, cfg_split: bool = False) -> bool:
    """Whether a prompt of the render carries an effective MOSS-Image text attention bias.

    The one scan of both prompts lives beside the predicate in
    adapters/moss_image_seams.py, where every Worker rank reads it too.
    """
    from ..adapters.moss_image_seams import carries_context_attention_bias as scan

    return scan(request, cfg_split=cfg_split)


def preflight_moss_image_attention_bias(model: Any, request: Mapping[str, Any], topo: Any) -> None:
    """Refuse a MOSS-Image text attention bias under sequence parallelism (#135).

    Only the sharded forward drops the bias, so only a Ulysses or ring degree
    above one refuses: single, cfg2 and dp2 run stock's forward with it. Both
    prompts count, so on uly2+cfg2 a bias on one of them refuses the whole
    render here, where the forward would refuse in one cfg group while the
    other waits at the cfg gather. The header is read only for a render that
    carries an effective bias under sequence parallelism, and an unreadable
    one passes except under a cfg split, as on every Worker rank, which reads
    both prompts the same way before sampling and refuses alike
    (actor/sample_protocol.py).
    """
    sp = int(getattr(topo, "ulysses", 1)) * int(getattr(topo, "ring", 1))
    if sp <= 1 or not isinstance(request, Mapping) or not carries_context_attention_bias(
            request, cfg_split=int(getattr(topo, "cfg", 1)) > 1):
        return
    if _sniffed_family(model) != "moss_image":
        return
    from ..adapters.base import UnsupportedModelError
    from ..adapters.moss_image_seams import CONTEXT_ATTENTION_BIAS_REFUSAL

    raise UnsupportedModelError(CONTEXT_ATTENTION_BIAS_REFUSAL)


def preflight_flux_views(model: Any, request: Mapping[str, Any], topo: Any) -> None:
    """Refuse UltraTex view conditioning off a proven topology before dispatch (#148).

    A Flux, Flux 2 or LongCat render whose prompts carry ``view_grid``,
    ``token_masks`` or ``reference_views`` runs on one GPU, uly2 or uly2+fsdp
    (adapters/flux_views.py). The header is read only for a request that
    carries them on another topology, and an unreadable one passes: every
    Worker rank then reads the same request against its loaded model's family
    before sampling and refuses alike (actor/sample_protocol.py).
    """
    from ..adapters import flux_views

    if flux_views.runs_views(topo) or not flux_views.request_carries_views(request):
        return
    flux_views.refuse_unproven_views(
        _sniffed_family(model), topo, request,
        preset=getattr(getattr(model, "mesh", None), "topology_preset", None))


def preflight_effective_mask(model: Any, topo: Any, request: Mapping[str, Any]) -> None:
    """Refuse a mask (#77) or references a Flux-family or Qwen-Image sharded forward cannot apply.

    Both prompts count, so on uly2+cfg2 one of them refuses the whole render
    here, where the forward would refuse in one cfg group while the other
    waits at the cfg gather. The header is read only for a request that carries
    either under sequence parallelism, and an unreadable one passes: every Worker
    rank reads the request against its loaded model too (actor/sample_protocol.py).
    """
    from ..adapters.flux_shared import may_be_unshardable, refuse_unshardable_request
    from .reference_preflight import file_reference_method

    if may_be_unshardable(topo, request):
        refuse_unshardable_request(_sniffed_family(model), topo, request, lambda: file_reference_method(model))


def preflight_skip_layer_guidance(model: Any, topo: Any, request: Mapping[str, Any]) -> None:
    """Refuse an active skip the resolved topology cannot carry (#126).

    The two-checkpoint arm needs no header. The family arm reads it, and the
    cfg arm reads it to name only the topologies that keep the skip on this
    family. An unreadable header disables the family arm alone and leaves the
    cfg text in its broad form: the Worker belt reads the bound adapter instead.
    """
    uncond = request.get("uncond_model")
    uncond_skip = uncond.get("skip_layer_guidance") if isinstance(uncond, Mapping) else None
    if not (skip_layer_guidance_active(getattr(model, "skip_layer_guidance", None))
            or skip_layer_guidance_active(uncond_skip)):
        return
    cfg = int(getattr(topo, "cfg", 1))
    sp = int(getattr(topo, "ulysses", 1)) * int(getattr(topo, "ring", 1))
    dual_model = uncond is not None
    family, honours = "this family", True
    if (sp > 1 or cfg > 1) and not dual_model:
        sniffed = _sniffed_family(model)
        if sniffed is not None:
            family, honours = sniffed, sniffed in honouring_families()
    reason = skip_layer_guidance_refusal_reason(
        cfg=cfg, sp=sp, family=family, family_honours=honours, dual_model=dual_model)
    if reason is None:
        return
    from ..adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{reason} To keep this topology and guider instead, clear both layer lists on "
        "the node; the render then runs without the skip.",
        troubleshooting=126))


def preflight_context_windows(model: Any, request: Mapping[str, Any]) -> None:
    """Refuse MiniMax H3 context windows on another family or a guider's negative (#142).

    The guider arm needs no header. The family arm reads it, and an unreadable
    header passes: every Worker reads the loaded model's family instead.
    """
    from ..h3_context_windows import DUAL_MODEL_REASON, FIELD, family_refusal_reason, normalize_context_windows

    uncond = request.get("uncond_model")
    reason = None
    if isinstance(uncond, Mapping) and uncond.get(FIELD) is not None:
        reason = DUAL_MODEL_REASON
    elif getattr(model, FIELD, None) is not None:
        reason = family_refusal_reason(_sniffed_family(model))
        if reason is None:
            from ..h3_guidance import check_window_guidance

            check_window_guidance(normalize_context_windows(model.context_windows), request)
    if reason is None:
        return
    from ..adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS, f"{reason} Without the node, the graph samples the clip whole instead.",
        troubleshooting=142))


def refuse_shift_after_skip(model: Any, node: str = "Model Sampling SD3 (DGX Monarch)") -> None:
    """Refuse a shift node wired after a skip whose window the shift would move (#126).

    Stock ComfyUI turns the skip's step window into sigmas when its node runs, from
    the sampling the model has at that point. Every Worker applies the shift first
    and the skip second, so a model that reaches the shift node already carrying a
    skip would get its window from another sampling than stock's. A window of 0 to
    1 is safe: ComfyUI's percent_to_sigma returns both ends before it reads the
    sampling.
    """
    spec = getattr(model, "skip_layer_guidance", None)
    if not skip_layer_guidance_active(spec):
        return
    wire = normalize_skip_layer_guidance(spec)
    if wire is None or (wire["start_percent"] <= 0.0 and wire["end_percent"] >= 1.0):
        return
    from ..adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"{node} follows Skip Layer Guidance (DGX Monarch) in this "
        f"graph, and the skip's step window runs from {wire['start_percent']:g} to "
        f"{wire['end_percent']:g}. Stock ComfyUI turns that window into sigmas when the skip "
        "node runs, from the sampling the model has at that point, while every Worker applies "
        "the shift before the skip, so the skip would fall on other steps than stock's. Put "
        "the shift node before the skip node instead; a window of 0 to 1 is not affected.",
        troubleshooting=126))


def _shift_target(model: Any) -> tuple[Any, Any]:
    """(checkpoint name, shift spec) from a ModelSpec or a model request dict."""
    if isinstance(model, Mapping):
        return model.get("unet_name"), model.get("model_sampling")
    return getattr(model, "unet_name", None), getattr(model, "model_sampling", None)


def preflight_shift_node(model: Any) -> None:
    """Refuse the SD3 shift node on a checkpoint whose config samples at multiplier 1.0 (#128).

    Only an explicit 1.0 refuses. A config with no multiplier key, no config, or
    a detection that raises (some fp8 headers do) fails open, so no family that
    renders today changes outcome unless its own config says 1.0.
    """
    unet_name, sampling = _shift_target(model)
    if sampling is None or not unet_name or sampling_kind(sampling) != "sd3":
        return
    try:
        import folder_paths

        from ..render_memory_price import detect_comfy_model_config

        path = folder_paths.get_full_path("diffusion_models", unet_name)
        if path is None:
            return
        config = detect_comfy_model_config(path)
        multiplier = (getattr(config, "sampling_settings", None) or {}).get("multiplier")
        config_name = type(config).__name__
    except Exception:
        return
    if isinstance(multiplier, bool) or not isinstance(multiplier, int | float) or multiplier != 1.0:
        return
    from ..adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        "Model Sampling SD3 (DGX Monarch) applies ComfyUI's ModelSamplingSD3 at "
        f"multiplier 1000, and ComfyUI's {config_name} config for {unet_name} samples at "
        "multiplier 1.0, so this render would be noise (ComfyUI issue 17119 reports it "
        "for MOSS-Image). Remove the node and render with the checkpoint's own sampling "
        "instead; for MOSS-Image that already applies the vendor's shift of 5.",
        troubleshooting=128))


def preflight_h3_sigma_shift(model: Any, request: Mapping[str, Any], latent: Any, warn: bool = True) -> None:
    """Refuse a MiniMax H3 shift the Workers cannot apply as stock does (#144).

    Two arms. ModelSamplingMiniMaxH3 (DGX Monarch) on a checkpoint that reads as
    another family, on the model or a guider's negative; an unreadable header
    or one no signature matches passes. Then a one-frame H3 audio-video latent,
    p-h3-image's image latent, that no H3 shift reaches: the Workers would
    sample it at H3's defaults. That arm reads the family too, so a latent that
    only looks like it on another family passes. Every Worker repeats both
    arms from the loaded model (actor/model_sampling_render.py), so a header
    this side cannot read still refuses there.
    """
    from ..adapters.base import UnsupportedModelError

    uncond = request.get("uncond_model")
    override = family_select.override_for_model(model)
    for target in (model, uncond):
        if target is None:
            continue
        _name, sampling = _shift_target(target)
        if sampling_kind(sampling) != "minimax_h3":
            continue
        family = (_sniffed_family(target) if not isinstance(target, Mapping)
                  else _sniffed_family_of_request(target, override))
        reason = h3_sigma_shift.family_refusal_reason(family)
        if reason is not None:
            raise UnsupportedModelError(refusal(
                RefusalClass.PHYSICS, f"{reason} Remove the node and render with the "
                "checkpoint's own sampling instead, or load a MiniMax H3 or p-h3-image "
                "checkpoint.", troubleshooting=h3_sigma_shift.TROUBLESHOOTING))
    if not h3_sigma_shift.is_image_latent(latent) or _sniffed_family(model) != h3_sigma_shift.FAMILY:
        return
    sampling = _shift_target(model)[1]
    reason = h3_sigma_shift.missing_shift_reason(sampling_kind(sampling))
    if reason is not None:
        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS, f"{reason} Use the shifts the model's own workflow names "
            "(docs/MODELS.md).", troubleshooting=h3_sigma_shift.TROUBLESHOOTING))
    wire: Mapping[str, Any] = normalize_model_sampling(sampling) or {}
    if warn:
        log.info("minimax_h3: one-frame image latent (p-h3-image) at shifts %s and %s",
                 wire.get("shift_video"), wire.get("shift_audio"))


def _sniffed_family_of_request(model: Mapping[str, Any], override: str | None) -> str | None:
    """The family of a model request dict's checkpoint under the primary's override,
    or None when it cannot be read."""
    try:
        sniffed = _sniffed_checkpoint(model.get("unet_name"), override)
    except Exception:
        return None
    return None if sniffed is None else sniffed[0]
