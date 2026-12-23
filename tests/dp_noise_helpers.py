"""Stub comfy modules a data-parallel sampling call draws its noise through."""
from __future__ import annotations

import sys
import types

import torch


def add_noise_modules(monkeypatch, comfy_mod) -> list[types.ModuleType]:
    """Give a stub ``comfy`` package the modules that draw noise while sampling."""
    package = types.ModuleType("comfy.k_diffusion")
    package.__path__ = []
    k_sampling = types.ModuleType("comfy.k_diffusion.sampling")
    k_sampling.BatchedBrownianTree = type("BatchedBrownianTree", (), {})
    model_base = types.ModuleType("comfy.model_base")
    comfy_mod.k_diffusion, package.sampling, comfy_mod.model_base = package, k_sampling, model_base
    # ComfyUI loads its extra nodes under their file path; an import by name makes a second copy.
    advanced = [types.ModuleType(name) for name in (
        "comfy_extras.nodes_advanced_samplers", "/synthetic/comfy_extras/nodes_advanced_samplers")]
    modules = [k_sampling, comfy_mod.samplers, model_base, *advanced]
    for module in modules:
        module.torch = torch
    for module in advanced:
        module.comfy = types.SimpleNamespace(
            utils=types.SimpleNamespace(common_upscale=lambda samples, *_size: samples))
    for module in (package, *modules):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return modules
