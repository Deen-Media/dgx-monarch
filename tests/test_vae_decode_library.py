"""A VAE decode stays on the driver when torch, einops or a tensor no longer runs the library's own code.

The census trusts the installed libraries and records nothing for the code
inside them. So a custom node's function that sits there must end the split
in whatever form it comes, and a stock process must keep it.
"""
from __future__ import annotations

import functools
import sys
import types

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from dgx_monarch.vae_decode_attention import check_attention, sites
from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_outside import _only_added, cached, check_library, check_overrides
from test_vae_decode_coverage import _generated
from test_vae_decode_outside import FAMILIES, OUTSIDE, _pack
from test_vae_decode_split_comfy import comfy as comfy
from vae_decode_witness import stand_ins as stand_ins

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
    """Named like the type of comfy-kitchen's compiled functions, with a call written in Python.

    Each object says that it is torch's, as a compiled function of torch would."""

    def __init__(self, fn):
        super().__init__(fn)
        self.__module__ = "torch"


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
    """No family's own code names a module's call or a tensor's operator. Three name silu
    themselves (hunyuan_video, hunyuan_video15, minimax_h3); in the others a layer calls it."""
    vae = _vae(comfy, case)
    stock = census(vae)
    for owner, name in ((torch.nn.functional, "silu"), (torch.nn.Module, "_call_impl"), (torch.Tensor, "__add__")):
        for wrap in (FORMS["function"], FORMS["behind torch.no_grad"], _Object):
            with monkeypatch.context() as patch:
                patch.setattr(owner, name, wrap(_pack(SCALED, stock=getattr(owner, name)).scaled))
                with pytest.raises(NoCensus):
                    census(vae)
    assert census(vae) == stock


@pytest.mark.usefixtures("stand_ins")
def test_a_function_the_decoder_runs_may_not_hold_the_vae(comfy, monkeypatch):
    """ComfyUI's price of a MiniMax H3 decode may, since no layer runs it."""
    from comfy.ldm.wan import vae as wan

    vae, made = _vae(comfy, "wan21"), {}
    source = "def make(held):\n    def forward(self, x):\n        return x if held is None else x\n    return forward\n"
    exec(source, vars(wan), made)  # noqa: S102 - fixed test source
    monkeypatch.setattr(wan.RMS_norm, "forward", made["make"](None))
    assert census(vae)
    monkeypatch.setattr(wan.RMS_norm, "forward", made["make"](vae))
    with pytest.raises(NoCensus, match="captures an input that cannot be compared"):
        census(vae)


def test_a_function_run_in_torchs_own_namespace_does_not_pass_for_torchs(comfy, monkeypatch):
    """Its globals are torch's, so only the code of torch's file tells them apart."""
    vae, space = _vae(comfy, "wan21"), vars(torch.nn.functional)
    stock = census(vae)
    with monkeypatch.context() as patch:
        patch.setitem(space, "silu", space["silu"])  # put back at the end
        exec("def silu(input, inplace=False):\n    return input * 2\n", space)  # noqa: S102 - fixed test source
        with pytest.raises(NoCensus, match="silu is not the library's own function"):
            census(vae)
    assert census(vae) == stock


def test_a_function_that_only_torchs_functions_call_is_checked(monkeypatch):
    """``SiLU.forward`` calls ``silu``, which calls this one. No decoder is involved, since other checks see one."""
    check_library([], [torch.nn.SiLU.forward], [])
    replaced = _pack("def handle_torch_function(*args, **kwargs):\n    return None\n").handle_torch_function
    monkeypatch.setattr(torch.nn.functional, "handle_torch_function", replaced)
    with pytest.raises(NoCensus, match=OUTSIDE):
        check_library([], [torch.nn.SiLU.forward], [])


@pytest.mark.parametrize("name", ["clamp_min", "expand_as", "permute", "type_as"])
@pytest.mark.parametrize("case", FAMILIES)
def test_a_tensor_method_from_the_compiled_base_is_checked_too(comfy, case, name, monkeypatch):
    """torch's own class statement does not name these. Only library functions call them in some decoders."""
    vae = _vae(comfy, case)
    stock = census(vae)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, name, _pack(SCALED, stock=getattr(torch.Tensor, name)).scaled)
        with pytest.raises(NoCensus, match=OUTSIDE):
            census(vae)
    assert census(vae) == stock


def test_no_name_that_torch_gives_a_tensor_passes_for_an_added_helper():
    inherited = [name for name in vars(torch._C.TensorBase) if not name.startswith("__")]
    assert len(inherited) > 600
    assert [name for name in inherited if _only_added(torch.Tensor, name, frozenset())] == []
    assert _only_added(torch.Tensor, "some_pack_helper", frozenset())
    assert not _only_added(torch.Tensor, "some_pack_helper", frozenset({"some_pack_helper"}))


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


@pytest.mark.parametrize("name", ["transpose", "add_axis", "reshape"])
@pytest.mark.parametrize("case", FAMILIES)
def test_the_backend_einops_picks_is_checked_too(comfy, case, name, monkeypatch):
    """einops reaches it through an object, so no name in its code leads there."""
    from einops import _backends

    vae = _vae(comfy, case)
    stock = census(vae)
    owner = next(owner for owner in _backends.TorchBackend.__mro__ if name in vars(owner))
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, _pack(SCALED, stock=getattr(owner, name)).scaled)
        with pytest.raises(NoCensus, match=OUTSIDE):
            census(vae)
    assert census(vae) == stock


@pytest.mark.parametrize("change", ["another object", "another object for a subclass", "a function on the object",
                                    "one that waits for the first call"])
def test_another_backend_for_einops_ends_the_split(comfy, change, monkeypatch):
    from einops import _backends

    vae = _vae(comfy, "ltx")
    backend = _backends.get_backend(torch.zeros(1))
    stock = census(vae)
    with monkeypatch.context() as patch:
        if change == "another object":
            patch.setitem(_backends._type2backend, torch.Tensor, type("Backend", (_backends.TorchBackend,), {})())
        elif change == "another object for a subclass":
            patch.setitem(_backends._type2backend, torch.nn.Parameter,
                          type("Backend", (_backends.TorchBackend,), {})())
        elif change == "one that waits for the first call":
            patch.setattr(_backends, "_type2backend", {})
            patch.setattr(_backends, "_loaded_backends", {"mine": type("Backend", (_backends.TorchBackend,), {})()})
        else:
            patch.setattr(backend, "transpose", _pack(SCALED, stock=backend.transpose).scaled, raising=False)
        with pytest.raises(NoCensus, match="an object that is not its own"):
            census(vae)
    assert census(vae) == stock


def test_the_versions_comfy_kitchen_picks_among_are_checked_too(comfy, monkeypatch):
    """LTX's neighborhood attention reaches them through an operator and a table of backends."""
    vae = _vae(comfy, "ltx_na")
    stock = census(vae)
    registry = sys.modules["comfy_kitchen.registry"].registry
    held = [backend for name, backend in registry._backends.items()
            if registry.is_available(name) and "na3d" in vars(backend)]
    assert held
    # A backend that is switched off answers no call: ComfyUI does that to triton on a machine with a GPU.
    off = types.ModuleType("comfy_kitchen.backends.off")
    off.na3d = _pack(SCALED, stock=held[0].na3d).scaled
    monkeypatch.setitem(registry._backends, "off", off)
    monkeypatch.setattr(registry, "_disabled", registry._disabled | {"off"})
    assert census(vae) == stock
    for backend in held:
        with monkeypatch.context() as patch:
            patch.setattr(backend, "na3d", _pack(SCALED, stock=backend.na3d).scaled)
            with pytest.raises(NoCensus, match=OUTSIDE):
                census(vae)
    with monkeypatch.context() as patch:
        attention = torch.nn.functional.scaled_dot_product_attention
        patch.setattr(torch.nn.functional, "scaled_dot_product_attention", _pack(SCALED, stock=attention).scaled)
        with pytest.raises(NoCensus, match=OUTSIDE):
            census(vae)
    assert census(vae) == stock


def test_a_cache_is_known_by_the_function_it_calls():
    from dgx_monarch.vae_decode_code import _Reader
    from dgx_monarch.vae_decode_graph import _ext_digest
    from dgx_monarch.vae_decode_history import _scan_external_value

    def stock(x):
        return x

    @functools.lru_cache
    def makes(x):
        return lambda: x

    makes(1), makes(2)
    assert cached(makes) is makes.__wrapped__, "a function among the results is not the one it calls"
    labelled = functools.wraps(stock)(functools.lru_cache(lambda x: x * 2))
    bare = functools.lru_cache(lambda x: x * 2)
    del bare.__wrapped__
    for wrapper in (labelled, bare, functools.lru_cache(len)):
        for read in (cached, lambda value: _ext_digest(_Reader(), value, set(), [64], 0),
                     lambda value: _scan_external_value(value, ([], {}, {}, set(), {}), [64])):
            with pytest.raises(NoCensus, match="calls another function than the one it names"):
                read(wrapper)


@pytest.mark.parametrize("case, name", [("hunyuan_video", "nonlinearity"), ("wan21", "torch_cat_if_needed")])
def test_a_cached_function_under_comfyuis_name_ends_the_split(comfy, case, name, monkeypatch):
    from comfy.ldm.modules.diffusionmodules import model
    from comfy.ldm.wan import vae as wan

    vae, owner = _vae(comfy, case), wan if case == "wan21" else model
    stock, plain = census(vae), getattr(owner, name)
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, functools.wraps(plain)(functools.lru_cache(_pack(SCALED, stock=plain).scaled)))
        with pytest.raises(NoCensus, match="calls another function than the one it names"):
            census(vae)
    assert census(vae) == stock


@pytest.mark.parametrize("owner, name, value, said", [
    (torch.backends.cudnn, "benchmark", True, "--fast autotune"),
    (torch._C, "_cuda_tunableop_is_enabled", lambda: True, "torch.cuda.tunable is on"),
])
def test_kernels_chosen_by_timing_end_the_split(comfy, monkeypatch, owner, name, value, said):
    vae = _vae(comfy, "wan21")
    stock = census(vae)
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, value, raising=False)  # a torch without CUDA lacks the second one
        with pytest.raises(NoCensus, match=said):
            census(vae)
    assert census(vae) == stock


def test_torchs_own_switch_for_kernels_chosen_by_timing_is_the_one_read():
    if not torch.backends.cuda.is_built():
        pytest.skip("a torch without CUDA has no such switch")
    torch.cuda.tunable.enable(True)
    try:
        with pytest.raises(NoCensus, match=r"torch\.cuda\.tunable is on"):
            check_overrides([])
    finally:
        torch.cuda.tunable.enable(False)
    check_overrides([])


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


@pytest.mark.parametrize("device, dtype", [("cpu", torch.bfloat16), ("cuda", torch.float16)])
@pytest.mark.parametrize("case", FAMILIES)
def test_autocast_ends_the_split(comfy, case, device, dtype, monkeypatch):
    vae = _vae(comfy, case)
    stock = census(vae)
    was = torch.is_autocast_enabled(device)
    torch.set_autocast_enabled(device, True)  # ``torch.autocast("cuda")`` turns itself off without a GPU
    try:
        with pytest.raises(NoCensus, match="autocast is active"):
            census(vae)
    finally:
        torch.set_autocast_enabled(device, was)
    with torch.autocast(device, dtype=dtype, enabled=False):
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
