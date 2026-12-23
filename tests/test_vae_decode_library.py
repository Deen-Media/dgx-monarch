"""A VAE decode stays on the driver when torch, einops or a tensor no longer runs the library's own code.

The census trusts the installed libraries and records nothing for the code
inside them. So a custom node's function that sits there must end the split
in whatever form it comes, and a stock process must keep it.
"""
from __future__ import annotations

import functools

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from dgx_monarch.vae_decode_attention import check_attention, sites
from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_code import NoCensus
from test_vae_decode_coverage import _generated
from test_vae_decode_outside import FAMILIES, OUTSIDE, _pack
from test_vae_decode_split_comfy import comfy as comfy

SCALED = "def scaled(*args, **kwargs):\n    return stock(*args, **kwargs) * 1.5\n"


class _Object:
    """A callable that is no function, so only its type can tell where it comes from."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


class _Binds:
    """A descriptor that is itself not callable."""

    def __init__(self, fn):
        self.fn = fn

    def __get__(self, obj, cls=None):
        return functools.partial(self.fn, obj)


class _LooksCompiled(_Object):
    """Named like the type of comfy-kitchen's compiled functions, with a call written in Python."""

    __module__ = "torch"


_LooksCompiled.__qualname__ = "nb_func"
vars(type)["__module__"].__set__(_LooksCompiled, "nanobind")

FORMS = {
    "function": lambda fn: fn,
    "behind torch.no_grad": lambda fn: torch.no_grad()(fn),
    "behind torch.inference_mode": lambda fn: torch.inference_mode()(fn),
    "behind a cache": lambda fn: functools.lru_cache(fn),
    "wearing torch's name": lambda fn: functools.wraps(torch.nn.functional.silu)(functools.lru_cache(fn)),
    "partial": functools.partial,
    "partialmethod": functools.partialmethod,
    "descriptor": _Binds,
    "cached property": functools.cached_property,
    "property": property,
    "static method": staticmethod,
    "object": _Object,
    "looks compiled": _LooksCompiled,
}
PLACES = {
    "method of a layer": (torch.nn.SiLU, "forward"),
    "method under a layer's own": (torch.nn.Conv3d, "_conv_forward"),
    "method of every module": (torch.nn.Module, "_call_impl"),
    "function a layer calls": (torch.nn.functional, "conv3d"),
    "function the decoder calls": (torch, "cat"),
    "operator of a tensor": (torch.Tensor, "__add__"),
    "method of a tensor": (torch.Tensor, "reshape"),
}


def _vae(comfy, case: str):
    with torch.inference_mode():
        return _generated(comfy, case)[0]


@pytest.mark.parametrize("place", PLACES)
def test_no_form_of_a_foreign_function_passes_for_the_librarys(comfy, place, monkeypatch):
    vae = _vae(comfy, "wan21")
    stock, (owner, name) = census(vae), PLACES[place]
    passed = []
    for form, wrap in FORMS.items():
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, wrap(_pack(SCALED, stock=getattr(owner, name)).scaled))
            try:
                census(vae)
            except NoCensus:
                continue
            passed.append(form)
    assert not passed
    assert census(vae) == stock


@pytest.mark.parametrize("case", FAMILIES)
def test_every_family_notices_code_below_its_layers(comfy, case, monkeypatch):
    """Each place here is one that the family's own code never names."""
    vae = _vae(comfy, case)
    stock = census(vae)
    for owner, name in ((torch.nn.functional, "silu"), (torch.nn.Module, "_call_impl"), (torch.Tensor, "__add__")):
        for wrap in (FORMS["function"], FORMS["behind torch.no_grad"], _Object):
            with monkeypatch.context() as patch:
                patch.setattr(owner, name, wrap(_pack(SCALED, stock=getattr(owner, name)).scaled))
                with pytest.raises(NoCensus):
                    census(vae)
    assert census(vae) == stock


@pytest.mark.parametrize("name", ["rearrange", "reduce", "_apply_recipe", "_prepare_transformation_recipe"])
def test_code_inside_einops_is_checked_too(comfy, name, monkeypatch):
    import einops.einops

    vae = _vae(comfy, "ltx")
    stock = census(vae)
    with monkeypatch.context() as patch:
        patch.setattr(einops.einops, name, _pack(SCALED, stock=getattr(einops.einops, name)).scaled)
        if name == "rearrange":  # the decoder took this name from the package when it was imported
            patch.setattr("comfy.ldm.lightricks.vae.causal_video_autoencoder.rearrange", einops.einops.rearrange)
        with pytest.raises(NoCensus, match=OUTSIDE):
            census(vae)
    assert census(vae) == stock


class _FunctionMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class _DispatchMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("case", ["wan21", "ltx_na"])
@pytest.mark.parametrize("mode", [_FunctionMode, _DispatchMode, lambda: torch.device("cpu")],
                         ids=["function mode", "dispatch mode", "default device"])
def test_a_mode_that_answers_torchs_calls_ends_the_split(comfy, case, mode):
    vae = _vae(comfy, case)
    stock = census(vae)
    with mode(), pytest.raises(NoCensus, match="mode is active"):
        census(vae)
    assert census(vae) == stock


def test_a_weight_of_a_class_of_its_own_ends_the_split(comfy):
    class Scaled(torch.nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return super().__torch_function__(func, types, args, kwargs)

    vae = _vae(comfy, "wan21")
    layer = next(module for module in vae.first_stage_model.modules() if module._parameters.get("weight") is not None)
    stock, weight = census(vae), layer.weight
    layer._parameters["weight"] = Scaled(weight.detach().clone(), requires_grad=False)
    with pytest.raises(NoCensus, match=r"weight is a .*Scaled, which may change what torch computes"):
        census(vae)
    layer._parameters["weight"] = weight
    assert census(vae) == stock


@pytest.mark.parametrize("form", ["function", "behind torch.no_grad", "object"])
@pytest.mark.parametrize("place", [("torch.nn.functional", "scaled_dot_product_attention"),
                                   ("comfy.ops", "scaled_dot_product_attention"), ("torch.Tensor", "transpose")],
                         ids=lambda place: ".".join(place))
def test_code_below_comfyuis_attention_is_checked_too(comfy, place, form, monkeypatch):
    """ComfyUI's attention stays bound in the decoder, and what it calls is replaced."""
    import comfy.ops
    from comfy.ldm.modules import attention

    vae = _vae(comfy, "minimax_h3")
    for target in sites(vae.first_stage_model)[0].values():
        monkeypatch.setattr(target, "optimized_attention", attention.attention_pytorch)
    check_attention(vae.first_stage_model)
    owner = {"torch.nn.functional": torch.nn.functional, "comfy.ops": comfy.ops, "torch.Tensor": torch.Tensor}[place[0]]
    with monkeypatch.context() as patch:
        patch.setattr(owner, place[1], FORMS[form](_pack(SCALED, stock=getattr(owner, place[1])).scaled))
        with pytest.raises(NoCensus):
            check_attention(vae.first_stage_model)
    check_attention(vae.first_stage_model)


@pytest.mark.parametrize("form", [form for form, wrap in FORMS.items() if callable(wrap(lambda: None))])
def test_no_form_of_a_foreign_attention_passes(comfy, form, monkeypatch):
    vae = _vae(comfy, "minimax_h3")
    check_attention(vae.first_stage_model)
    for target in sites(vae.first_stage_model)[0].values():
        monkeypatch.setattr(target, "optimized_attention", FORMS[form](_pack(SCALED, stock=target.optimized_attention).scaled))
    with pytest.raises(NoCensus):
        check_attention(vae.first_stage_model)
