"""Sampler Custom's answer to a schedule without one sigma: the latent it was given.

A denoise of 0 and a split past the end make such a schedule, as a two-stage
graph does with one stage turned off. ComfyUI's SamplerCustomAdvanced prepares
the latent, its guider returns it before a model is loaded (comfy/samplers.py
``CFGGuider.sample``), and both outputs hold it. So the driver answers here,
without a load, a gate or a Worker; ``sampling_contract.schedule_is_empty``
says which schedules these are.
"""
from __future__ import annotations

from typing import Any

from .. import latent_scale
from ..sampling_contract import latent_without_size_tags
from . import consent_waiver
from .render_preflight import latent_without_topology_metadata


def empty_schedule_outputs(model: Any, latent: dict) -> tuple[dict, dict]:
    """Both outputs for this latent: ComfyUI's fixed samples, its noise mask, and no size tags.

    ComfyUI hands the latent on whatever it holds, so nothing here judges its values.
    """
    import folder_paths

    path = folder_paths.get_full_path("diffusion_models", model.unet_name)
    out = latent_without_size_tags(latent_without_topology_metadata(latent))
    out["samples"] = latent_scale.latent_as_sampled(path, latent) if path else latent["samples"]
    out = consent_waiver.stamp_result(out, [], latent)
    return out, {**out, "samples": out["samples"].to("cpu", copy=True)}
