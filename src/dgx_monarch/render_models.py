"""The models one render runs, each with its own options and LoRA stack.

An accuracy waiver holds for one checkpoint, its options and its LoRA stack. A
render with two models therefore needs one for each, and a guard has to know
which of the two is running.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# On a loaded diffusion model: which model of the render it is. Every render
# writes it anew for each model it runs, before it samples.
_RUNS_AS = "_dgxm_runs_as"


@dataclass(frozen=True, slots=True)
class RenderModel:
    slot: str
    unet_name: str
    options: Mapping[str, Any]
    loras: tuple[Any, ...]


def second_model_runs(request: Mapping[str, Any] | None) -> bool:
    """Whether the render has an unconditional model and runs it.

    ComfyUI's two-model guider leaves the second model out when its CFG is 1.0.
    """
    second = request.get("uncond_model") if isinstance(request, Mapping) else None
    if not isinstance(request, Mapping) or not isinstance(second, Mapping) or not second.get("unet_name"):
        return False
    guider = request.get("guider")
    cfg = guider.get("cfg") if isinstance(guider, Mapping) else None
    return not (isinstance(cfg, (int, float)) and math.isclose(cfg, 1.0))


def models_that_run(model: Any, request: Mapping[str, Any] | None) -> list[RenderModel]:
    """The conditional model, and the unconditional one where the render runs it."""
    models = [RenderModel("cond", str(getattr(model, "unet_name", "") or ""), getattr(model, "options", None) or {},
                          tuple(getattr(model, "loras", ()) or ()))]
    if isinstance(request, Mapping) and second_model_runs(request):
        second = request["uncond_model"]
        models.append(RenderModel("uncond", str(second["unet_name"]), second.get("options") or {},
                                  tuple(second.get("loras") or ())))
    return models


@dataclass(frozen=True, slots=True)
class RunsAs:
    """``slot`` is None for a render's only model; ``spec`` is there for the unconditional one."""

    slot: str | None
    spec: Mapping[str, Any] | None
    topology: Mapping[str, Any] | None
    world: int


def mark(patcher: Any, runs_as: RunsAs) -> None:
    diffusion_model = getattr(getattr(patcher, "model", None), "diffusion_model", None)
    if diffusion_model is not None:
        setattr(diffusion_model, _RUNS_AS, runs_as)


def runs_as(diffusion_model: Any) -> RunsAs | None:
    return getattr(diffusion_model, _RUNS_AS, None)


def whose(slot: str | None, unet_name: object) -> str:
    """The sentence of a refusal that asks for the second model; the render's own model needs none."""
    return (f" This asks for the unconditional model {unet_name}, which a waiver of the conditional model "
            "does not cover.") if slot == "uncond" else ""
