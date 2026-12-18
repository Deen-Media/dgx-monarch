"""Read guidance from the stock Sampler Custom operation, without running it."""
from __future__ import annotations

import math
from collections.abc import Mapping
from functools import partial
from types import FunctionType
from typing import Any

import torch

from . import _custom_price, h3_rows
from .h3_context_windows import FIELD
from .refusal import RefusalClass, refusal
from .sampling_contract import custom_schedule_steps

# These functions force the negative pass even at CFG one. The history
# sampler cfgpp_ud10_ab reads a post-CFG result but does not force the pass.
FORCE_NEGATIVE = (
    "euler_cfg_pp", "euler_ancestral_cfg_pp", "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_2m_cfg_pp", "res_multistep_cfg_pp", "res_multistep_ancestral_cfg_pp",
    "gradient_estimation_cfg_pp",
)


def uses_stock_sample(sampler: Any) -> bool:
    """Only the stock method guarantees that sampler_function is the operation called."""
    try:
        from comfy.samplers import KSAMPLER
    except ImportError:
        return False
    return type(sampler) is KSAMPLER and "sample" not in vars(sampler)


def _stock_call(sampler: Any, *, pricing: bool = False) -> tuple[Any, FunctionType, dict] | None:
    """Resolve the function and the options that KSAMPLER passes to it."""
    if pricing:
        inputs = _custom_price.stock_inputs(sampler)
        if inputs is None:
            return None
        sampling, function, options = inputs
    else:
        if not uses_stock_sample(sampler):
            return None
        try:
            from comfy.k_diffusion import sampling as stock
        except ImportError:
            return None
        sampling = stock
        function = getattr(sampler, "sampler_function", None)
        options = getattr(sampler, "extra_options", None)
    if function is None or type(options) is not dict:
        return None
    if pricing and any(type(k) is not str for k in options):
        return None
    if type(function) is partial:
        if function.args or (pricing and any(type(k) is not str for k in function.keywords)):
            return None
        options = {**function.keywords, **options}
        function = function.func
    if type(function) is not FunctionType:
        return None
    return sampling, function, options


def _optional_cfg_pp(sampling: Any, function: FunctionType, *, pricing: bool = False) -> str | None:
    def lookup(name: str) -> object:
        return _custom_price.registered(sampling, name) if pricing else getattr(sampling, name, None)

    if function is lookup("sample_gradient_estimation"):
        return "gradient_estimation_cfg_pp"
    if function is lookup("res_multistep"):
        return "res_multistep_cfg_pp"
    return None


def stock_operation(sampler: Any) -> str | None:
    """An exact stock function or its keyword-bound partial on a stock sampler."""
    call = _stock_call(sampler)
    if call is None:
        return None
    sampling, function, options = call
    if function.__module__ == "comfy_extras.nodes_advanced_samplers":
        from comfy_extras import nodes_advanced_samplers as advanced

        if function is getattr(advanced, "sample_euler_pp", None):
            return "alternative_euler"
    for name in (*FORCE_NEGATIVE, "cfgpp_ud10_ab"):
        if function is getattr(sampling, f"sample_{name}", None):
            return name
    # These two stock functions test truth. Avoid running third-party truth
    # methods or synchronizing a tensor while inspecting the request.
    flag = options.get("cfg_pp")
    if (type(flag) is bool or type(flag) is int or type(flag) is float) and flag:
        return _optional_cfg_pp(sampling, function)
    return None


def _custom_inactive(request: Mapping[str, Any]) -> bool:
    """Prove a smaller activation peak separately from whole-step guidance."""
    if type(request) is not dict:
        return False
    guider = request.get("guider")
    if type(guider) is not dict or guider.get("kind") != "cfg" or request.get("uncond_model") is not None:
        return False
    cfg = guider.get("cfg")
    if not (type(cfg) is int or type(cfg) is float) or cfg != 1:
        return False
    call = _stock_call(request.get("sampler_object"), pricing=True)
    if call is None:
        return False
    sampling, function, options = call
    if _optional_cfg_pp(sampling, function, pricing=True) is None:
        return False
    flag = _custom_price.effective_cfg_pp(function, options)
    if not (type(flag) is bool or type(flag) is int or type(flag) is float):
        return False
    if type(flag) is float and not math.isfinite(flag):
        return False
    sigmas = request.get("sigmas")
    if (type(sigmas) is not torch.Tensor or sigmas.device.type != "cpu"
            or sigmas.layout is not torch.strided or sigmas.is_nested):
        return False
    try:
        steps = custom_schedule_steps(sigmas)
    except (ValueError, RuntimeError):
        return False
    return steps == 0 or flag == 0


# Keep the geometry module independent of the sampler runtime. Recheck
# mutable partial keywords and extra options on every price.
h3_rows._custom_inactive = _custom_inactive


def forces_negative(sampler: Any) -> bool:
    return stock_operation(sampler) in (*FORCE_NEGATIVE, "alternative_euler")


def check_dual_schedule(request: dict, cfg_degree: int) -> None:
    """Refuse only stock steps that read an absent post-CFG tensor.

    At base CFG one the stock two-model guider skips preparing the second
    model and returns the positive prediction without calling cfg_function.
    A split guider and windows on the second model have their own refusals.
    """
    if request.get("kind") != "custom" or cfg_degree != 1:
        return
    spec = request.get("guider") or {}
    second = request.get("uncond_model")
    if (spec.get("kind") != "dual_model" or second is None
            or second.get(FIELD) is not None or not math.isclose(float(spec["cfg"]), 1.)):
        return
    name = stock_operation(request.get("sampler_object"))
    euler = name in ("euler_cfg_pp", "euler_ancestral_cfg_pp")
    if not euler and name not in ("cfgpp_ud10_ab", "dpmpp_2m_cfg_pp", "res_multistep_cfg_pp",
                                  "res_multistep_ancestral_cfg_pp", "gradient_estimation_cfg_pp"):
        return  # Alternative Euler and DPM++ 2S also complete without the hook.
    if not custom_schedule_steps(request["sigmas"]):
        return
    # Euler assigns the denoised prediction directly at a zero target.
    if euler and not request["sigmas"][1:].any():
        return
    from .adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"Sampler Custom cannot run {name} on this schedule with two models at CFG one. "
        "The guider skips the negative model and the sampler needs its prediction. "
        "Use plain Euler at CFG one, or use ordinary CFG with negative text."))
