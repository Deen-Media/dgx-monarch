"""MiniMax H3 guidance checks shared by the driver and Worker."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NoReturn

from .custom_guidance import uses_stock_sample
from .h3_context_windows import FIELD, ContextWindowsWire, is_sequential, latent_window_settings
from .refusal import RefusalClass, refusal
from .sampling_contract import custom_schedule_steps, fixed_latent_shape, latent_size_tags


def refuse_whole_clip_negative() -> NoReturn:
    from .adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        "MiniMax H3 sequential windows give the negative model a short window with the "
        "shapes of the whole clip. Set sequential_steps to 0 for joint windows with negative "
        "text. Use ordinary CFG with negative text to keep sequential steps.", troubleshooting=142))


def separate_negative(request: Mapping[str, Any]) -> bool:
    """Stock Guider_DualModel.outer_sample skips loading at CFG 1 even with CFG++."""
    guider = request.get("guider") or {}
    return (guider.get("kind") == "dual_model" and request.get("uncond_model") is not None
            and not math.isclose(float(guider["cfg"]), 1.0))


def fixed_calls(request: Mapping[str, Any]) -> bool:
    """Whether a positive custom schedule implies a model call.

    Leave adaptive solvers, AB3 (which skips equal sigmas), custom wrappers
    and unfamiliar samplers to the Worker's check of the actual call.
    """
    sampler = request.get("sampler_object")
    if sampler is None or not custom_schedule_steps(request["sigmas"]) or not uses_stock_sample(sampler):
        return False
    from comfy.k_diffusion import sampling
    from comfy.samplers import KSAMPLER_NAMES

    function = getattr(sampler, "sampler_function", None)
    return function is not None and any(
        function is getattr(sampling, f"sample_{name}", None)
        for name in KSAMPLER_NAMES if name not in {"dpm_adaptive", "ab3"})


def check_window_guidance(wire: ContextWindowsWire | None, request: Mapping[str, Any]) -> None:
    """Only refuse a guaranteed call. Stock may skip time-limited negatives entirely."""
    if wire is None or not is_sequential(wire) or not separate_negative(request):
        return
    if request["uncond_model"].get(FIELD) is not None or not fixed_calls(request):
        return  # Keep the existing refusal for windows on the negative model.
    negative = request["guider"].get("negative")
    if negative is not None and not any(
        not entry[1].keys() & {"start_percent", "end_percent", "clip_start_percent",
                               "clip_end_percent", "timestep_start", "timestep_end", "default"}
        for entry in negative
    ):
        return
    from comfy.latent_formats import MiniMaxH3AV

    latent = request["latent"]
    shape = fixed_latent_shape(latent["samples"], MiniMaxH3AV, *latent_size_tags(latent))
    if shape[2] > latent_window_settings(wire)[0]:
        refuse_whole_clip_negative()


def refuse_missing_text() -> NoReturn:
    from .adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        "MiniMax H3 and MiniMax-H3-Image require negative text for an active negative pass. "
        "Use the model's text encoder and connect its conditioning to the guider's negative "
        "input, even for an empty prompt."))


def missing_text(spec: Mapping[str, Any], *, unconditional: bool = False) -> bool:
    """An unwired negative becomes one null entry, unlike an empty condition list."""
    if spec.get("kind") not in ("cfg", "dual_model"):
        return False
    entries = spec.get("negative")
    if entries is None:
        return spec["kind"] == "dual_model"
    return any(isinstance(entry, (list, tuple)) and len(entry) == 2 and entry[0] is None
               and (not unconditional or not entry[1]) for entry in entries)


def check_negative_text(request: Mapping[str, Any], family: str | None) -> None:
    """At CFG one an ordinary guider may still call the negative, e.g. Euler CFG++.

    Leave that decision, time-limited conditions and dynamic schedules to
    stock. The Worker checks the actual context before the forward.
    """
    if family not in ("minimax_h3", "minimax_h3_image"):
        return
    spec = request.get("guider") or {}
    if (missing_text(spec, unconditional=True) and not math.isclose(float(spec["cfg"]), 1.)
            and fixed_calls(request)):
        refuse_missing_text()


def _h3_model(model):
    """Use the same exact model classes as the two H3 adapters."""
    name = type(model).__name__
    if name not in ("MiniMaxH3", "MiniMaxH3Image"):
        return False
    from comfy import model_base

    return type(model) is getattr(model_base, name, None)


def _require_context(executor, x, t, c_concat=None, c_crossattn=None, *args, **kwargs):
    if c_crossattn is None and _h3_model(executor.class_obj):
        refuse_missing_text()
    return executor(x, t, c_concat, c_crossattn, *args, **kwargs)


def install_context_check(primary, spec, uncond):
    """Both resident passes use the primary render clone's wrappers.

    A dual-model guider never prepares its negative at CFG one, whereas
    ordinary CFG can be forced to call it by the sampler.
    """
    if not missing_text(spec):
        return
    dual = spec["kind"] == "dual_model"
    if dual and math.isclose(float(spec["cfg"]), 1.):
        return
    target = uncond if dual else primary
    if _h3_model(getattr(target, "model", None)):
        from comfy.patcher_extension import WrappersMP

        primary.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "dgxm_h3_text", _require_context)
