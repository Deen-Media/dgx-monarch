"""The driver's check that CogVideoX samples with the node it needs (docs/TROUBLESHOOTING.md #160).

It runs with the other model patch checks (model_patch_preflight.py), before the
first-use check and again as the render is sent, and at the start of Fleet
KSampler. With layout auto no Worker has loaded the model for this render by
then. With a fixed layout the loader node has, unless it left the load to a
first-use check that is still to come (loader_gate_defer.py). It fails open
where it cannot read the checkpoint's header or ComfyUI's class.
The header read is cached by path (adapters/detect.py).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .. import family_select
from ..log import get_logger
from ..model_sampling import DISCRETE, normalize_model_sampling, sampling_kind
from ..refusal import RefusalClass, refusal
from . import model_patch_preflight

log = get_logger(__name__)


def _comfy_hands_cogvideo_raw_latents() -> bool:
    """Whether ComfyUI's CogVideoX class grows the start noise and hands the model that latent unscaled.

    Read from what the class does and not from ComfyUI's version: once a release
    scales the input, or gives the family another class, the refusal below ends
    by itself.
    """
    import inspect
    from types import SimpleNamespace

    import torch
    from comfy.model_base import CogVideoX, model_sampling

    kind = inspect.signature(CogVideoX.__init__).parameters["model_type"].default
    stock = model_sampling(SimpleNamespace(sampling_settings={}), kind)
    sigma = torch.tensor([10.0])
    start = stock.noise_scaling(sigma, torch.ones(1, 1), torch.zeros(1, 1), True)
    return float(stock.calculate_input(sigma, start)) > 2.0


def _starts_from_scaled_noise(sampler: Any) -> bool:
    """Whether this sampler starts from the model class's own noise scaling.

    A KSampler node sends no object. ComfyUI's KSAMPLER does it in ``sample``;
    another sampler type, or a subclass with its own ``sample``, may bring its
    own start, as VOIDSampler's does.
    """
    if sampler is None:
        return True
    from comfy.samplers import KSAMPLER

    return isinstance(sampler, KSAMPLER) and type(sampler).sample is KSAMPLER.sample


def _reason(wire: Mapping[str, Any] | None) -> str:
    """Why this sampling renders noise, for a model without the node or with another prediction type on it."""
    if wire is None:
        return ("ComfyUI's own sampling for this family hands the model a latent about 4,500 times too large "
                "at the first step under an ordinary sampler, so this render would be noise, on one GPU too.")
    return (f"Model Sampling Discrete (DGX Monarch) is on it with sampling at {wire['sampling']}, but the model "
            "was trained for v_prediction, so this render would be noise, on one GPU too.")


def preflight_unit_input(model: Any, sampler: Any = None, uncond: Any = None, warn: bool = True) -> None:
    """Refuse CogVideoX under an ordinary sampler unless the discrete sampling node gives it v_prediction (#160).

    ComfyUI's class for the family expects a latent of unit size, and an ordinary
    sampler works on one that grows with the noise level, so the render is noise.
    Another prediction type on the node, its default eps included, is noise too.
    With zsnr off the video is only further from the right result, so that logs
    a warning.
    """
    override = family_select.override_for_model(model)
    for target in (model, uncond):
        if target is None:
            continue
        family = (model_patch_preflight._sniffed_family_of_request(target, override) if isinstance(target, Mapping)
                  else model_patch_preflight._sniffed_family(target))
        if family != "cogvideo":
            continue
        unet_name, sampling = model_patch_preflight._shift_target(target)
        wire: Any = normalize_model_sampling(sampling) if sampling_kind(sampling) == DISCRETE else None
        if wire is not None and wire["sampling"] == "v_prediction":
            if warn and not wire["zsnr"]:
                log.warning(
                    "Model Sampling Discrete (DGX Monarch) has zsnr off on %s. CogVideoX was trained with it on; "
                    "with it off the video starts from too little noise and comes out further from the right "
                    "result (docs/TROUBLESHOOTING.md #160).", unet_name)
            continue
        try:
            noise = _starts_from_scaled_noise(sampler) and (
                wire is not None or _comfy_hands_cogvideo_raw_latents())
        except Exception:
            return
        if not noise:
            return
        from ..adapters.base import UnsupportedModelError

        raise UnsupportedModelError(refusal(
            RefusalClass.PHYSICS,
            f"{unet_name} is a CogVideoX checkpoint. {_reason(wire)} Use Model "
            "Sampling Discrete (DGX Monarch) after the model loader, with sampling at "
            "v_prediction and zsnr on, or open the CogVideoX template again.",
            troubleshooting=160))
