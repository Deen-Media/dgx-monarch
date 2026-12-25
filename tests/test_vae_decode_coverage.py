"""Trace the stock CPU unit of every supported video decoder with generated weights."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from types import FunctionType, ModuleType, SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as census
from dgx_monarch import vae_decode_env as env
from dgx_monarch.actor.vae_decode import _run_unit
from dgx_monarch.vae_decode_code import _Reader
from dgx_monarch.vae_decode_families import H3_CHUNK, classify
from test_vae_decode_split_comfy import comfy as comfy


@pytest.mark.parametrize("worker", [False, True])
def test_the_stock_import_identifies_its_checkout(comfy, worker, monkeypatch):
    from dgx_monarch.gate_ledger_io import comfy_commit_at

    root = Path(comfy.sd.__file__).resolve().parents[1]
    expected = comfy_commit_at(str(root))
    assert env.known_revision(expected)
    monkeypatch.setattr(env, "_LOADED_COMFY", [])
    if worker:
        # The Worker captures after model_management, before it needs sd.
        monkeypatch.delitem(sys.modules, "comfy.sd")
        monkeypatch.delattr(sys.modules["comfy"], "sd")
    assert env.loaded_comfy_commit() == expected


@pytest.mark.parametrize("change", ["wrong_role", "alias", "wrapper", "body", "default", "descriptor", "owner"])
def test_wan_unit_declarations_are_verified_again_after_rebinding(comfy, monkeypatch, change):
    """Read class and module definitions only. Do not construct a model or call the operations."""
    import functools

    from comfy.ldm.modules.diffusionmodules import model
    from comfy.ldm.wan import vae

    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_stock import review_wan_declarations

    class Trap:
        def __get__(self, instance, owner):
            pytest.fail("the declaration check invoked a descriptor")

    def substitute(xl, dim):
        pytest.fail("the declaration check ran a helper")

    review_wan_declarations()
    with monkeypatch.context() as patch:
        if change == "wrong_role":
            patch.setattr(vae.Decoder3d, "forward", vae.Resample.forward)
        elif change == "alias":
            patch.setattr(vae, "torch_cat_if_needed", substitute)
        elif change == "wrapper":
            @functools.wraps(vae.WanVAE.decode)
            def wrapped(self, x):
                pytest.fail("the declaration check ran a wrapper")

            patch.setattr(vae.WanVAE, "decode", wrapped)
        elif change == "body":
            assert vae.torch_cat_if_needed is model.torch_cat_if_needed
            old = model.torch_cat_if_needed.__code__
            changed = substitute.__code__.replace(
                co_filename=old.co_filename, co_firstlineno=old.co_firstlineno,
                co_name=old.co_name, co_qualname=old.co_qualname)
            patch.setattr(model.torch_cat_if_needed, "__code__", changed)
        elif change == "default":
            patch.setattr(vae.Decoder3d.forward, "__defaults__", (None, [3]))
        elif change == "descriptor":
            patch.setattr(vae.WanVAE, "decode", Trap())
        else:
            patch.setattr(vae, "CausalConv3d", vae.RMS_norm)
        with pytest.raises(NoCensus):
            review_wan_declarations()
    review_wan_declarations()


@torch.inference_mode()
def test_other_enabled_kernel_backends_are_another_decode_environment(comfy, monkeypatch):
    """comfy-kitchen gives a call to the first enabled backend that takes it, so the release alone is not enough."""
    import comfy_kitchen

    registry = comfy_kitchen.registry
    monkeypatch.setattr(env, "_LOADED_COMFY", ["a" * 12])
    vae = _generated(comfy, "ltx_na")[0]
    here = env.describe(vae)
    assert env.mismatches(here, env.describe(vae)) == []
    with monkeypatch.context() as change:
        change.setattr(registry, "_disabled", set())
        change.setattr(registry, "_backends", {**registry._backends, "triton": object()})
        problem, = env.mismatches(here, env.describe(vae))
        assert problem.startswith("kitchen ") and "triton" in problem
        before = env.describe(vae)
        assert len([*filter(registry.is_available, registry._priority)]) > 1
        change.setattr(registry, "_priority", registry._priority[::-1])  # the same backends, another one asked first
        problem, = env.mismatches(before, env.describe(vae))
        assert problem.startswith("kitchen ")
        change.setattr(registry, "_priority", None)
        with pytest.raises(env.Decline, match="enabled backends cannot be read"):
            env.describe(vae)


def test_the_tiled_caller_and_only_reviewed_primitives_are_recognized(comfy):
    from comfy.ldm.modules.diffusionmodules import model

    from dgx_monarch.vae_decode_reads import reviewed_use

    # Releases differ in padding and cropping around the same tile callback.
    assert reviewed_use(comfy.sd.VAE.decode_tiled, "comfy.sd")
    assert reviewed_use(comfy.sd.VAE.decode_tiled_3d, "comfy.sd")
    assert reviewed_use(model.torch_cat_if_needed, model.__name__)
    assert not reviewed_use(model.get_timestep_embedding, model.__name__)


@pytest.mark.parametrize("change", [
    "conv", "conv_forward", "context", "cast", "defaults", "cleanup", "alias", "output", "lookup",
])
def test_the_wan_cast_chain_is_checked_without_running_it(comfy, monkeypatch, change):
    import comfy.model_management as management
    import comfy.ops as ops

    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_stock import review_cast_declarations

    def substitute(*args, **kwargs):
        pytest.fail("the declaration proof ran a replacement")

    review_cast_declarations()
    with monkeypatch.context() as patch:
        if change == "conv":
            patch.setattr(ops.disable_weight_init.Conv3d, "forward_comfy_cast_weights",
                          ops.disable_weight_init.Conv2d.forward_comfy_cast_weights)
        elif change == "conv_forward":
            code = ops.disable_weight_init.Conv3d._conv_forward.__code__
            patch.setattr(ops.disable_weight_init.Conv3d._conv_forward, "__code__",
                          code.replace(co_names=(*code.co_names, "extra")))
        elif change == "context":
            patch.setattr(ops.CastBiasWeightContext, "__enter__", substitute)
        elif change == "cast":
            patch.setattr(ops, "cast_bias_weight", substitute)
        elif change == "defaults":
            patch.setattr(ops.cast_bias_weight, "__defaults__", (True,))
        elif change == "cleanup":
            patch.setattr(ops, "uncast_bias_weight", substitute)
        elif change == "alias":
            patch.setattr(management, "cast_to", substitute)
        elif change == "output":
            patch.setattr(comfy.sd.VAE, "vae_output_dtype", substitute)
        else:
            patch.setattr(ops, "getattr", substitute, raising=False)
        with pytest.raises(NoCensus):
            review_cast_declarations()
    review_cast_declarations()


@pytest.mark.parametrize("drift", [
    "release_code", "release_globals", "release_default", "delegate", "pending", "aimdo", "unpin",
    "current_stream", "sync_stream", "get_offload_stream", "cast_to", "is_device_cpu", "is_device_cuda",
])
def test_cast_release_bindings_are_checked_without_transfers(comfy, monkeypatch, drift):
    import comfy.model_management as management
    import comfy.ops as ops

    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_stock import review_cast_declarations

    def trap(*args, **kwargs):
        pytest.fail("a transfer or release hook was invoked")

    release = ops.uncast_bias_weight
    delegated = "uncast_weights" in release.__code__.co_names
    review_cast_declarations()
    with monkeypatch.context() as change:
        if drift == "release_code":
            code = release.__code__
            change.setattr(release, "__code__", code.replace(co_names=(*code.co_names, "extra")))
        elif drift == "release_globals":
            change.setattr(ops, "uncast_bias_weight", FunctionType(release.__code__, dict(vars(ops))))
        elif drift == "release_default":
            change.setattr(release, "__defaults__", (None,))
        elif drift == "delegate":
            if delegated:
                change.setattr(management, "uncast_weights", trap)
            else:
                change.setattr(ops, "isinstance", trap, raising=False)
        elif drift == "pending":
            change.setattr(management, "PENDING_VBAR_CASTS", {"outstanding": trap}, raising=False)
        elif drift == "aimdo":
            change.setattr(management if delegated else ops, "comfy_aimdo", SimpleNamespace())
        elif drift == "unpin":
            change.setattr(ops.comfy_aimdo.model_vbar, "vbar_unpin", trap)
        else:
            change.setattr(management, drift, trap)
        with pytest.raises(NoCensus):
            review_cast_declarations()
    review_cast_declarations()


@pytest.mark.parametrize("stack", ["bare", "relief", "route", "both"])
def test_the_public_stock_decode_and_installed_order_are_reviewed(comfy, monkeypatch, stack):
    from dgx_monarch import vae_decode_relief as relief
    from dgx_monarch import vae_decode_route as route
    from dgx_monarch.vae_decode_reads import reviewed_use

    owner = comfy.sd.VAE
    original = owner.decode
    if stack in ("relief", "both"):
        monkeypatch.setattr(owner, "decode", relief.with_relief(owner.decode))
    if stack in ("route", "both"):
        monkeypatch.setattr(owner, "decode", route._entry_wrapper(owner.decode, "decode"))
    assert reviewed_use(original, "comfy.sd")


@pytest.mark.parametrize("drift", [
    "public", "inner_public", "original_cell", "inner_cell", "entry", "signature", "helper", "relief_helper",
    "alias", "order", "extra", "owner", "globals", "code", "defaults", "options", "body", "marker", "descriptor",
])
def test_a_previous_wrapper_proof_never_survives_drift(comfy, monkeypatch, drift):
    import inspect

    from dgx_monarch import vae_decode_relief as relief
    from dgx_monarch import vae_decode_route as route
    from dgx_monarch.vae_decode_reads import reviewed_use

    class Trap:
        def __get__(self, obj, cls):
            pytest.fail("wrapper proof invoked a descriptor")

    def replacement(*args, **kwargs):
        pytest.fail("wrapper proof invoked a replacement")

    owner = comfy.sd.VAE
    original = owner.decode
    inner = relief.with_relief(original)
    monkeypatch.setattr(owner, "decode", inner)
    outer = route._entry_wrapper(inner, "decode")
    monkeypatch.setattr(owner, "decode", outer)
    assert reviewed_use(original, "comfy.sd")
    with monkeypatch.context() as change:
        if drift in ("public", "inner_public"):
            change.setattr(outer if drift == "public" else inner, "__wrapped__", replacement)
        elif drift in ("original_cell", "inner_cell", "entry", "signature"):
            fn = inner if drift == "inner_cell" else outer
            name = drift if drift in ("entry", "signature") else "original"
            value = {"entry": "decode_tiled", "signature": inspect.signature(replacement)}.get(name, replacement)
            change.setattr(fn.__closure__[fn.__code__.co_freevars.index(name)], "cell_contents", value)
        elif drift == "helper":
            change.setattr(route, "_latent", replacement)
        elif drift == "relief_helper":
            change.setattr(relief, "relieve", replacement)
        elif drift == "alias":
            change.setattr(comfy.sd, "model_management", SimpleNamespace())
        elif drift == "order":
            change.setattr(owner, "decode", original)
            change.setattr(owner, "decode", route._entry_wrapper(original, "decode"))
            change.setattr(owner, "decode", relief.with_relief(owner.decode))
        elif drift == "extra":
            change.setattr(owner, "decode", route._entry_wrapper(outer, "decode"))
        elif drift == "owner":
            clone = type("VAE", (), {"__module__": "comfy.sd", "decode": outer})
            change.setattr(comfy.sd, "VAE", clone)
        elif drift == "globals":
            clone = FunctionType(outer.__code__, dict(outer.__globals__), closure=outer.__closure__)
            vars(clone).update(vars(outer))
            change.setattr(owner, "decode", clone)
        elif drift == "code":
            change.setattr(outer, "__code__", outer.__code__.replace())
        elif drift == "defaults":
            change.setattr(outer, "__kwdefaults__", {"extra": True})
        elif drift == "options":
            change.setitem(original.__defaults__[0], "extra", True)
        elif drift == "body":
            old = original.__code__
            change.setattr(original, "__code__", replacement.__code__.replace(
                co_filename=old.co_filename, co_firstlineno=old.co_firstlineno, co_qualname=old.co_qualname))
        elif drift == "marker":
            change.setattr(outer, route._KEY, False)
        else:
            change.setattr(owner, "decode", Trap())
        assert not reviewed_use(original, "comfy.sd")
    assert reviewed_use(original, "comfy.sd")


def _tiled_shell(owner):
    assert type(owner) is type and owner.__bases__ == (object,)
    assert not (vars(owner).keys() & {"__del__", "__new__", "__getattribute__", "__getattr__", "__setattr__"})
    return object.__new__(owner)


def _tiled_callback(method, vae):
    from types import CellType, CodeType

    body, = (code for code in method.__code__.co_consts if type(code) is CodeType)
    assert body.co_qualname == "VAE.decode_tiled_3d.<locals>.<lambda>"
    assert body.co_freevars == ("self",)
    return FunctionType(body, method.__globals__, closure=(CellType(vae),))


def _tiled_cell(function, name):
    return function.__closure__[function.__code__.co_freevars.index(name)]


def _tiled_declarations(comfy, patch):
    """Install only the real Python wrappers. Never run a wrapped function."""
    from dgx_monarch import vae_decode_route as route
    from dgx_monarch.vae_decode_tiled import TiledBinding

    owner = comfy.sd.VAE
    vae = _tiled_shell(owner)
    callback = _tiled_callback(owner.decode_tiled_3d, vae)
    proof = TiledBinding()
    entry = route._entry_wrapper(owner.decode_tiled, "decode_tiled")
    tiled = route._tiled_wrapper(comfy.utils.tiled_scale_multidim)
    patch.setattr(owner, "decode_tiled", entry)
    patch.setattr(comfy.utils, "tiled_scale_multidim", tiled)
    proof.bind(entry, tiled)
    return proof, vae, callback


def test_stock_tiled_chain_uses_the_real_inference_wrapper(comfy, monkeypatch):
    proof, vae, callback = _tiled_declarations(comfy, monkeypatch)
    assert comfy.utils.tiled_scale_multidim.__wrapped__ is comfy.tiled
    assert _tiled_cell(comfy.tiled, "func").cell_contents is comfy.tiled.__wrapped__
    assert type(_tiled_cell(comfy.tiled, "ctx_factory").cell_contents.__self__) is torch.inference_mode
    proof.check(vae, callback)
    proof.check(vae, _tiled_callback(comfy.decode_tiled_3d, vae))


@pytest.mark.parametrize("drift", [
    "wrong_self", "wrong_owner", "empty_cell", "code_copy", "globals", "defaults", "options", "role",
    "shadow", "descriptor", "owner", "method_body", "method_defaults", "rebound_method",
    "entry_body", "entry_defaults", "entry_cell", "entry_public", "entry_role", "signature", "helper",
    "tile_cell", "tile_public", "tile_signature", "tile_alias", "foreign", "double", "double_entry",
    "inference_cell", "inference_public", "factory", "mode", "inference_body", "nested_helper",
    "tile_defaults", "utils", "management", "builtin", "torch", "marker", "stale_callback",
])
def test_tiled_chain_rechecks_each_live_binding(comfy, monkeypatch, drift):
    import functools

    from dgx_monarch import vae_decode_route as route
    from dgx_monarch.vae_decode_code import NoCensus

    def trap(*args, **kwargs):
        pytest.fail("a lexical check invoked a callback")

    class Descriptor:
        __get__ = trap

    proof, vae, callback = _tiled_declarations(comfy, monkeypatch)
    proof.check(vae, callback)
    owner = comfy.sd.VAE
    method = owner.decode_tiled_3d
    entry = owner.decode_tiled
    tiled = comfy.utils.tiled_scale_multidim
    inference = comfy.tiled
    body = inference.__wrapped__
    receiver, candidate = vae, callback
    with monkeypatch.context() as patch:
        if drift == "wrong_self":
            receiver = _tiled_shell(owner)
        elif drift == "wrong_owner":
            receiver = SimpleNamespace()
            candidate = _tiled_callback(method, receiver)
        elif drift == "empty_cell":
            from types import CellType
            candidate = FunctionType(callback.__code__, vars(comfy.sd), closure=(CellType(),))
        elif drift == "code_copy":
            patch.setattr(callback, "__code__", callback.__code__.replace())
        elif drift == "globals":
            candidate = FunctionType(callback.__code__, dict(vars(comfy.sd)), closure=callback.__closure__)
        elif drift == "defaults":
            patch.setattr(callback, "__defaults__", (None,))
        elif drift == "options":
            patch.setattr(callback, "__kwdefaults__", {"unexpected": True})
        elif drift == "role":
            patch.setattr(callback, "__qualname__", "VAE.decode_tiled_.<locals>.<lambda>")
        elif drift == "shadow":
            patch.setitem(vars(vae), "decode_tiled_3d", trap)
        elif drift == "descriptor":
            patch.setattr(owner, "decode_tiled_3d", Descriptor())
        elif drift == "owner":
            patch.setattr(comfy.sd, "VAE", type("VAE", (), {}))
        elif drift == "rebound_method":
            patch.setattr(owner, "decode_tiled_3d", FunctionType(method.__code__, vars(comfy.sd),
                                                               argdefs=method.__defaults__))
        elif drift == "stale_callback":
            candidate = _tiled_callback(method, vae)
            _tiled_cell(candidate, "self").cell_contents = _tiled_shell(owner)
        elif drift in ("method_body", "entry_body", "inference_body"):
            target = {"method_body": method, "entry_body": entry.__wrapped__, "inference_body": inference}[drift]
            patch.setattr(target, "__code__", target.__code__.replace(co_names=(*target.__code__.co_names, "extra")))
        elif drift in ("entry_defaults", "method_defaults", "tile_defaults"):
            target = {"entry_defaults": entry.__wrapped__, "method_defaults": method, "tile_defaults": body}[drift]
            patch.setattr(target, "__defaults__", (None,))
        elif drift in ("entry_cell", "tile_cell", "inference_cell", "signature", "tile_signature", "factory", "entry_role"):
            target, name = {
                "entry_cell": (entry, "original"), "tile_cell": (tiled, "original"),
                "inference_cell": (inference, "func"), "signature": (entry, "signature"),
                "tile_signature": (tiled, "signature"), "factory": (inference, "ctx_factory"),
                "entry_role": (entry, "entry"),
            }[drift]
            patch.setattr(_tiled_cell(target, name), "cell_contents", "decode" if drift == "entry_role" else trap)
        elif drift in ("entry_public", "tile_public", "inference_public"):
            target = {"entry_public": entry, "tile_public": tiled, "inference_public": inference}[drift]
            patch.setattr(target, "__wrapped__", trap)
        elif drift == "marker":
            patch.setattr(tiled, route._KEY, False)
        elif drift == "helper":
            patch.setattr(route, "_latent", trap)
        elif drift == "tile_alias":
            patch.setattr(comfy.utils, "tiled_scale_multidim", route._tiled_wrapper(inference))
        elif drift == "foreign":
            patch.setattr(owner, "decode_tiled", functools.wraps(entry)(trap))
        elif drift == "double":
            patch.setattr(comfy.utils, "tiled_scale_multidim", route._tiled_wrapper(tiled))
        elif drift == "double_entry":
            patch.setattr(owner, "decode_tiled", route._entry_wrapper(entry, "decode_tiled"))
        elif drift == "mode":
            patch.setattr(_tiled_cell(inference, "ctx_factory").cell_contents.__self__, "mode", False)
        elif drift == "nested_helper":
            from types import CodeType
            code = body.__code__
            changed = tuple(x.replace(co_names=(*x.co_names, "unused")) if type(x) is CodeType and x.co_name == "get_upscale"
                            else x for x in code.co_consts)
            assert any(x is not y for x, y in zip(changed, code.co_consts, strict=True))
            patch.setattr(body, "__code__", code.replace(co_consts=changed))
        elif drift == "utils":
            patch.setattr(sys.modules["comfy"], "utils", SimpleNamespace())
        elif drift == "management":
            patch.setattr(comfy.sd, "model_management", SimpleNamespace())
        elif drift == "builtin":
            patch.setattr(comfy.utils, "round", trap, raising=False)
        else:
            assert drift == "torch"
            patch.setattr(comfy.utils, "torch", SimpleNamespace())
        with pytest.raises(NoCensus):
            proof.check(receiver, candidate)
    proof.check(vae, callback)


@pytest.mark.parametrize("drift", ["body", "inference", "mode", "defaults", "helper", "double", "foreign"])
def test_preexisting_tiled_drift_cannot_be_recorded_as_stock(comfy, monkeypatch, drift):
    import functools

    from dgx_monarch import vae_decode_route as route
    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_tiled import TiledBinding

    def trap(*args, **kwargs):
        pytest.fail("a declaration was executed")

    owner = comfy.sd.VAE
    inference = comfy.tiled
    if drift == "body":
        code = owner.decode_tiled_3d.__code__
        monkeypatch.setattr(owner.decode_tiled_3d, "__code__", code.replace(co_names=(*code.co_names, "extra")))
    elif drift == "inference":
        monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", inference.__wrapped__)
    elif drift == "mode":
        monkeypatch.setattr(_tiled_cell(inference, "ctx_factory").cell_contents.__self__, "mode", False)
    elif drift == "defaults":
        monkeypatch.setattr(inference.__wrapped__, "__defaults__", (1,))
    elif drift == "helper":
        monkeypatch.setattr(route, "_open", trap)
    else:
        proof = TiledBinding()
        entry = route._entry_wrapper(owner.decode_tiled, "decode_tiled")
        tiled = route._tiled_wrapper(inference)
        tiled = route._tiled_wrapper(tiled) if drift == "double" else functools.wraps(tiled)(trap)
        monkeypatch.setattr(owner, "decode_tiled", entry)
        monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", tiled)
        with pytest.raises(NoCensus):
            proof.bind(entry, tiled)
        return
    with pytest.raises(NoCensus):
        TiledBinding()


@pytest.mark.parametrize("role", ["decode_tiled_3d", "tiled_scale_multidim"])
def test_tiled_binding_rejects_preexisting_exchanged_defaults(comfy, monkeypatch, role):
    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_tiled import TiledBinding

    fn = comfy.decode_tiled_3d if role == "decode_tiled_3d" else comfy.tiled.__wrapped__
    values = list(fn.__defaults__)
    first = 0 if role == "decode_tiled_3d" else 1
    assert values[first] != values[first + 1]
    values[first], values[first + 1] = values[first + 1], values[first]
    with monkeypatch.context() as change:
        change.setattr(fn, "__defaults__", tuple(values))
        with pytest.raises(NoCensus):
            TiledBinding()
    TiledBinding()


@pytest.mark.parametrize("side", ["entry", "tile"])
@pytest.mark.parametrize("drift", ["order", "default", "parameter_type", "during_creation"])
def test_tiled_binding_rejects_wrong_real_signature_before_bind(comfy, monkeypatch, side, drift):
    """A matching Signature type and intact public defaults can hide a wrong binding."""
    import inspect

    from dgx_monarch import vae_decode_route as route
    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_tiled import TiledBinding

    owner = comfy.sd.VAE
    proof = TiledBinding()
    target = owner.decode_tiled if side == "entry" else comfy.tiled.__wrapped__
    defaults = target.__defaults__
    with monkeypatch.context() as creation:
        if drift == "during_creation":
            # All five entry defaults are None. The tile loop has distinct
            # overlap and scale defaults, which can be silently exchanged.
            changed = (1, *defaults[1:]) if side == "entry" else (defaults[0], defaults[2], defaults[1], *defaults[3:])
            creation.setattr(target, "__defaults__", changed)
        entry = route._entry_wrapper(owner.decode_tiled, "decode_tiled")
        tile = route._tiled_wrapper(comfy.tiled)
    assert target.__defaults__ is defaults
    cell = _tiled_cell(entry if side == "entry" else tile, "signature")
    assert type(cell.cell_contents) is inspect.Signature
    if drift != "during_creation":
        signature = cell.cell_contents
        parameters = list(signature.parameters.values())
        if drift == "order":
            parameters[2], parameters[3] = parameters[3], parameters[2]
        elif drift == "parameter_type":
            class OtherParameter(inspect.Parameter):
                pass

            last = parameters[-1]
            parameters[-1] = OtherParameter(last.name, last.kind, default=last.default)
        else:
            parameters[-1] = parameters[-1].replace(default=1)
        cell.cell_contents = signature.replace(parameters=parameters)
    assert type(cell.cell_contents) is inspect.Signature
    monkeypatch.setattr(owner, "decode_tiled", entry)
    monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", tile)
    with pytest.raises(NoCensus):
        proof.bind(entry, tile)


@pytest.mark.parametrize("side", ["entry", "tile"])
@pytest.mark.parametrize("drift", ["identity", "order", "default", "kind", "kind_number", "name", "annotation"])
def test_tiled_binding_checks_each_parameter_at_handoff(comfy, monkeypatch, side, drift):
    import inspect

    from dgx_monarch.vae_decode_code import NoCensus

    proof, vae, callback = _tiled_declarations(comfy, monkeypatch)
    proof.check(vae, callback)
    wrapper = comfy.sd.VAE.decode_tiled if side == "entry" else comfy.utils.tiled_scale_multidim
    cell = _tiled_cell(wrapper, "signature")
    signature = cell.cell_contents
    assert type(signature) is inspect.Signature
    parameters = list(signature.parameters.values())
    parameter = parameters[-1]
    assert type(parameter) is inspect.Parameter and parameter.default is None
    with monkeypatch.context() as change:
        if drift == "identity":
            change.setattr(cell, "cell_contents", signature.replace())
        elif drift == "order":
            parameters[2], parameters[3] = parameters[3], parameters[2]
            changed = signature.replace(parameters=parameters)
            change.setattr(signature, "_parameters", changed.parameters)
        else:
            # Same Signature and Parameter instances. Do not bind or compare
            # the changed objects through public protocols.
            attribute, value = {
                "default": ("_default", 1),
                "kind": ("_kind", inspect.Parameter.KEYWORD_ONLY),
                "kind_number": ("_kind", int(parameter.kind)),
                "name": ("_name", "changed"),
                "annotation": ("_annotation", object()),
            }[drift]
            change.setattr(parameter, attribute, value)
        with pytest.raises(NoCensus):
            proof.check(vae, callback)
    proof.check(vae, callback)


@pytest.mark.parametrize("name", [
    "load_models_gpu", "cuda_device_context", "vae_output_dtype", "seamless_pad", "seamless_crop",
])
def test_tiled_binding_rechecks_the_active_stock_helpers(comfy, monkeypatch, name):
    from dgx_monarch.vae_decode_code import NoCensus

    proof, vae, callback = _tiled_declarations(comfy, monkeypatch)
    proof.check(vae, callback)
    owner = comfy.sd.VAE
    if name in ("seamless_pad", "seamless_crop"):
        names = ("seamless_pad", "seamless_crop")
        body = owner.decode_tiled.__wrapped__.__code__
        if "seamless_pad" not in body.co_names:
            assert "seamless_crop" not in body.co_names
            assert not vars(owner).keys() & set(names)
            return
        assert "seamless_crop" in body.co_names
    namespace = comfy.sd.model_management if name in ("load_models_gpu", "cuda_device_context") else owner
    assert type(vars(namespace)[name]) is FunctionType
    with monkeypatch.context() as change:
        change.setattr(namespace, name, object())
        with pytest.raises(NoCensus):
            proof.check(vae, callback)
    proof.check(vae, callback)


# New comparison API. Keep imports local so the preceding tests can also
# be collected independently on the production predecessor.
def test_tiled_dependency_snapshot_uses_the_loaded_bindings(comfy):
    import itertools

    from dgx_monarch.vae_decode_tiled import _dependency_bindings

    observed = _dependency_bindings()
    assert observed["itertools.product"] is vars(itertools)["product"]
    for name in ("empty", "zeros", "ones"):
        assert observed["torch." + name] is vars(torch)[name]
    factory = _tiled_cell(comfy.tiled, "ctx_factory").cell_contents
    assert observed["ctx_factory"] is factory
    assert observed["torch.inference_mode"] is type(factory.__self__)
    assert observed["inference_mode.clone"] is factory.__func__
    for name in ("clone", "__new__", "__init__", "__enter__", "__exit__"):
        method = vars(torch.inference_mode)[name]
        if name == "__new__":
            assert type(method) is staticmethod
            method = method.__func__
        key = "inference_mode." + name
        assert observed[key] is method
        assert observed[key + ".code"] is method.__code__
        assert observed[key + ".globals"] is method.__globals__
        assert observed[key + ".defaults"] is method.__defaults__


@pytest.mark.parametrize("slot", [
    "itertools.product", "torch.empty", "torch.zeros", "torch.ones", "torch.inference_mode", "ctx_factory",
    "inference_mode.clone", "inference_mode.__new__", "inference_mode.__init__",
    "inference_mode.__enter__", "inference_mode.__exit__", "inference_mode.clone.code",
    "inference_mode.__init__.defaults", "inference_mode.__enter__.globals", "missing", "extra",
])
def test_tiled_dependency_drift_in_detached_snapshots(comfy, slot):
    """Change only a disposable dictionary. No writes to Torch or the standard library."""
    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_tiled import _check_dependencies, _dependency_bindings

    before = _dependency_bindings()
    current = _dependency_bindings()
    assert type(before) is type(current) is dict and before is not current
    _check_dependencies(before, current)
    changed = current.copy()
    if slot == "missing":
        del changed["ctx_factory"]
    elif slot == "extra":
        changed["extra"] = object()
    else:
        assert slot in changed
        changed[slot] = object()
    with pytest.raises(NoCensus):
        _check_dependencies(before, changed)
    _check_dependencies(before, current)


@pytest.mark.parametrize("side", ["entry", "tile"])
@pytest.mark.parametrize("part", ["signature", "parameter", "wrapper_code", "original_code"])
def test_tiled_binding_needs_the_exact_creation_references(comfy, monkeypatch, side, part):
    """An equal copy made after creation has no authority to bind."""
    from dgx_monarch import vae_decode_route as route
    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_tiled import TiledBinding

    owner = comfy.sd.VAE
    proof = TiledBinding()
    entry = route._entry_wrapper(owner.decode_tiled, "decode_tiled")
    tile = route._tiled_wrapper(comfy.tiled)
    wrapper = entry if side == "entry" else tile
    cell = _tiled_cell(wrapper, "signature")
    signature = cell.cell_contents
    monkeypatch.setattr(owner, "decode_tiled", entry)
    monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", tile)
    if part == "signature":
        replacement = signature.replace()
        assert replacement is not signature
        cell.cell_contents = replacement
    elif part == "parameter":
        items = list(signature.parameters.values())
        last = items[-1]
        items[-1] = last.replace()
        assert items[-1] is not last
        monkeypatch.setattr(signature, "_parameters", signature.replace(parameters=items).parameters)
    else:
        target = wrapper if part == "wrapper_code" else wrapper.__wrapped__
        code = target.__code__
        replacement = code.replace()
        assert replacement is not code
        monkeypatch.setattr(target, "__code__", replacement)
    with pytest.raises(NoCensus):
        proof.bind(entry, tile)


@pytest.mark.parametrize("side", ["before", "current", "both"])
@pytest.mark.parametrize("fault", ["extra", "missing", "renamed", "non_string"])
def test_tiled_binding_requires_the_full_dependency_key_set(comfy, side, fault):
    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_tiled import _check_dependencies, _dependency_bindings

    valid = _dependency_bindings()
    changed = valid.copy()
    if fault == "extra":
        changed["extra"] = None
    elif fault == "missing":
        del changed["ctx_factory"]
    else:
        changed["other" if fault == "renamed" else 1] = changed.pop("ctx_factory")
    before = valid if side == "current" else changed
    current = valid if side == "before" else changed.copy()
    with pytest.raises(NoCensus):
        _check_dependencies(before, current)
    _check_dependencies(valid, _dependency_bindings())


@pytest.mark.parametrize("key", [
    "ctx_factory", "torch.empty", "itertools.product", "inference_mode.__enter__.code",
    "management.cuda_device_context", "management.cuda_device_context.inner",
    "management.cuda_device_context.inner.code", "management.intermediate_dtype",
    "management.intermediate_dtype.code", "args.fp16_intermediates",
])
def test_tiled_handoff_refuses_an_obsolete_capture(comfy, monkeypatch, key):
    """A stale capture must reach the real checker. Keep all dependency objects untouched."""
    from copy import copy

    from dgx_monarch.vae_decode_code import NoCensus

    proof, vae, callback = _tiled_declarations(comfy, monkeypatch)
    proof.check(vae, callback)
    management = comfy.sd.model_management
    context = management.cuda_device_context
    inner = context.__wrapped__
    assert _tiled_cell(context, "func").cell_contents is inner
    assert proof.dependencies["management.cuda_device_context.inner"] is inner
    assert proof.dependencies["management.intermediate_dtype"] is management.intermediate_dtype
    stale = copy(proof)
    stale.dependencies = proof.dependencies.copy()
    original = stale.dependencies[key]
    stale.dependencies[key] = original.replace() if key.endswith(".code") else object()
    assert stale.dependencies[key] is not original
    with pytest.raises(NoCensus):
        stale.check(vae, callback)
    proof.check(vae, callback)


@pytest.mark.parametrize("side", ["entry", "tile"])
@pytest.mark.parametrize("state", ["intact", "lost_attribute", "lost_record"])
def test_tiled_creation_cannot_be_registered_twice(comfy, monkeypatch, side, state):
    from weakref import ref

    from dgx_monarch import vae_decode_route as route
    from dgx_monarch import vae_decode_wrappers as wrappers
    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_tiled import TiledBinding

    owner = comfy.sd.VAE
    proof = TiledBinding()
    entry = route._entry_wrapper(owner.decode_tiled, "decode_tiled")
    tile = route._tiled_wrapper(comfy.tiled)
    wrapper = entry if side == "entry" else tile
    fields = vars(wrapper)
    record = fields[wrappers._RECORD]
    reference = ref(record)
    if state != "intact":
        del fields[wrappers._RECORD]
    if state == "lost_record":
        record = None
        assert reference() is None
    cell = _tiled_cell(wrapper, "signature")
    cell.cell_contents = cell.cell_contents.replace()
    wrappers.remember_tiled(wrapper, wrapper.__wrapped__, cell.cell_contents, entry=side == "entry")
    if state != "lost_record":
        assert reference() is record
    assert fields.get(wrappers._RECORD) is (reference() if state == "intact" else None)
    monkeypatch.setattr(owner, "decode_tiled", entry)
    monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", tile)
    with pytest.raises(NoCensus):
        proof.bind(entry, tile)


def test_tiled_signature_source_cannot_be_temporarily_substituted(comfy, monkeypatch):
    from dgx_monarch import vae_decode_route as route
    from dgx_monarch.vae_decode_code import NoCensus
    from dgx_monarch.vae_decode_tiled import TiledBinding

    owner = comfy.sd.VAE
    proof = TiledBinding()
    entry = route._entry_wrapper(owner.decode_tiled, "decode_tiled")
    body = comfy.tiled.__wrapped__
    substitute = FunctionType(body.__code__, body.__globals__, argdefs=body.__defaults__)
    assert substitute is not body and substitute.__code__ is body.__code__
    with monkeypatch.context() as change:
        change.setattr(comfy.tiled, "__wrapped__", substitute)
        tile = route._tiled_wrapper(comfy.tiled)
    assert comfy.tiled.__wrapped__ is body
    monkeypatch.setattr(owner, "decode_tiled", entry)
    monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", tile)
    with pytest.raises(NoCensus):
        proof.bind(entry, tile)


@pytest.mark.parametrize("side", ["entry", "tile"])
def test_tiled_parameter_identity_matters_with_the_same_mapping(comfy, monkeypatch, side):
    from dataclasses import replace

    from dgx_monarch import vae_decode_wrappers as wrappers

    proof, vae, callback = _tiled_declarations(comfy, monkeypatch)
    wrapper = comfy.sd.VAE.decode_tiled if side == "entry" else comfy.utils.tiled_scale_multidim
    saved = vars(wrapper)[wrappers._RECORD]
    parameters = saved.parameters
    changed = replace(saved, parameters=(*parameters[:-1], parameters[-1].replace()))
    assert changed.signature is saved.signature and changed.mapping is saved.mapping
    assert changed.parameters[-1] is not parameters[-1]
    assert wrappers._same_parameters(saved)
    assert not wrappers._same_parameters(changed)
    proof.check(vae, callback)


@pytest.mark.parametrize("role", ["torch.cuda.current_device", "torch.cuda.set_device", "torch._jit_internal.is_scripting"])
@pytest.mark.parametrize("field", ["code", "defaults"])
def test_tiled_handoff_checks_python_dependency_bodies(comfy, monkeypatch, role, field):
    """Inspect already loaded functions only. Replace a value in a detached record."""
    from copy import copy

    from dgx_monarch.vae_decode_code import NoCensus

    proof, vae, callback = _tiled_declarations(comfy, monkeypatch)
    proof.check(vae, callback)
    module, _, name = role.rpartition(".")
    fn = vars(sys.modules[module])[name]
    assert type(fn) is FunctionType and proof.dependencies[role] is fn
    assert proof.dependencies[role + ".code"] is fn.__code__
    assert proof.dependencies[role + ".defaults"] is fn.__defaults__
    stale = copy(proof)
    stale.dependencies = proof.dependencies.copy()
    stale.dependencies[role + "." + field] = fn.__code__.replace() if field == "code" else (object(),)
    with pytest.raises(NoCensus):
        stale.check(vae, callback)
    proof.check(vae, callback)


def _model(case):
    """Use stock classes at reduced widths and depths, including one attention block."""
    if case == "minimax_h3":
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

        return MiniMaxH3VideoVAE(encoder=False, num_layers=1), 24
    if case == "wan21":
        from comfy.ldm.wan.vae import WanVAE

        return WanVAE(dim=16, z_dim=16, num_res_blocks=1, temperal_downsample=[False, True, True]), 16
    if case == "wan22":
        from comfy.ldm.wan.vae2_2 import WanVAE

        return WanVAE(dim=16, dec_dim=16, z_dim=48, num_res_blocks=1, temperal_downsample=[False, True, True]), 48
    if case == "hunyuan_video":
        from comfy.ldm.models.autoencoder import AutoencoderKL

        config = {"double_z": True, "z_channels": 16, "resolution": 64, "in_channels": 3, "out_ch": 3,
                  "ch": 32, "ch_mult": [1] * 4, "num_res_blocks": 1, "attn_resolutions": [], "dropout": 0.0,
                  "conv3d": True, "time_compress": 4}
        return AutoencoderKL(ddconfig=config, embed_dim=16), 16
    if case == "hunyuan_video15":
        from comfy.ldm.models.autoencoder import AutoencodingEngine

        params = {"block_out_channels": [32] * 5, "in_channels": 3, "out_channels": 3, "num_res_blocks": 1,
                  "ffactor_spatial": 16, "ffactor_temporal": 4, "z_channels": 32}
        path = "comfy.ldm.hunyuan_video.vae_refiner."
        return AutoencodingEngine(
            encoder_config={"target": path + "Encoder", "params": params},
            decoder_config={"target": path + "Decoder", "params": params},
            regularizer_config={"target": "comfy.ldm.models.autoencoder.EmptyRegularizer"},
        ), 32
    if case == "ltx":
        from comfy.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE

        config = {"dims": 3, "latent_channels": 128,
                  "encoder_blocks": [["res_x", 1], ["compress_all_res", {"multiplier": 1}], ["res_x", 1]],
                  "decoder_blocks": [["res_x", 1], ["compress_all", 1], ["res_x", 1]],
                  "norm_layer": "pixel_norm", "patch_size": 4, "encoder_base_channels": 32, "decoder_base_channels": 32}
        return VideoVAE(config=config), 128
    assert case == "ltx_na"
    from comfy.ldm.lightricks.vae.na_diffusion_decoder import CausalDiffusionVAE

    decoder = {"stage_channels": [64] * 5, "stage_depths": [1] * 5, "stage_kernels": [(3, 3, 3)] * 5,
               "upsamples": [((1, 2, 2), 1), ((2, 1, 1), 1), ((2, 2, 2), 1), ((2, 2, 2), 1)],
               "stage5_kernel": (3, 3, 3), "head_dim": 64, "t_emb_dim": 64}
    encoder = {"base_channels": 32, "blocks": [["res_x", 1]]}
    return CausalDiffusionVAE(config={"encoder": encoder, "decoder": decoder}), 128


def _generated(comfy, case):
    model, channels = _model(case)
    model.eval()
    for weight in model.parameters():
        weight.fill_(0.001)
    for name, buf in model.named_buffers():
        if "per_channel_statistics" in name or "mask_token" in name:
            buf.fill_(1)
    vae = object.__new__(comfy.sd.VAE)
    vae.first_stage_model = model
    vae.latent_channels, vae.latent_dim = channels, 3
    vae.upscale_index_formula = (4, 16, 16) if case == "wan22" else (4, 8, 8)
    vae.handles_tiling = case == "minimax_h3"
    family, reason = classify(vae)
    assert family and family.name == ("ltx" if case == "ltx_na" else case), reason
    frames = model.tokens_chunk_size if family.kind == H3_CHUNK else 2
    return vae, SimpleNamespace(kind=family.kind, output_dtype=None), torch.ones(1, channels, frames, 4, 4)


# These memory readings decide how much work fits, without transforming a tensor.
_MEMORY = {
    "psutil._common.get_procfs_path", "psutil._common.open_binary", "psutil._common.usage_percent",
    "psutil._pslinux.virtual_memory", "psutil.virtual_memory", "namedtuple_svmem.<lambda>",
}
# The environment compares the installed einops release for the reshape recipes.
_RESHAPE = {
    "einops._backends.AbstractBackend.reshape", "einops._backends.AbstractBackend.shape",
    "einops._backends.TorchBackend.__init__", "einops._backends.TorchBackend.is_appropriate_type",
    "einops._backends.TorchBackend.transpose", "einops._backends.get_backend",
    "einops.einops.TransformRecipe.__init__", "einops.einops._apply_recipe",
    "einops.einops._prepare_transformation_recipe", "einops.einops._product",
    "einops.einops._reconstruct_from_shape_uncached", "einops.einops.reduce",
    "einops.parsing.ParsedExpression.__init__", "einops.parsing.ParsedExpression.__init__.<locals>.add_axis_name",
    "einops.parsing.ParsedExpression.check_axis_name", "einops.parsing.ParsedExpression.check_axis_name_return_reason",
}
# The environment compares the comfy-kitchen release for rotary embedding and neighborhood attention dispatch.
_KERNELS = {
    "comfy_kitchen._rope_utils._interleaved_disjoint.<locals>.<genexpr>",
    "comfy_kitchen._rope_utils.check_rope_inplace.<locals>.<genexpr>", "comfy_kitchen._rope_utils.trim_rope_freqs",
    "comfy_kitchen.constraints.na3d_common_call_rule", "comfy_kitchen.constraints.na3d_common_call_rule.<locals>.<genexpr>",
    "comfy_kitchen.backends.eager.na.na3d", "comfy_kitchen.backends.eager.na.na3d.<locals>.<genexpr>",
    "comfy_kitchen.backends.eager.na._op_na3d", "comfy_kitchen.backends.eager.na._window_bounds",
    "comfy_kitchen.backends.eager.na._pick_tiles", "comfy_kitchen.backends.eager.na._pick_tiles.<locals>.<lambda>",
    "comfy_kitchen.backends.eager.na._pick_tiles.<locals>.cost", "comfy_kitchen.backends.eager.na._group_mask",
    "comfy_kitchen.backends.eager.na._pick_tiles.<locals>.cost.<locals>.<genexpr>",
    "comfy_kitchen.backends.eager.rope.rms_rope_", "comfy_kitchen.backends.eager.rope.apply_rope1",
    "comfy_kitchen.backends.eager.rope.rms_rope", "comfy_kitchen.backends.eager.rope._op_rms_rope_",
    "comfy_kitchen._rope_utils._interleaved_disjoint", "comfy_kitchen._rope_utils._storage_bounds",
    "comfy_kitchen._rope_utils._tensors_overlap", "comfy_kitchen._rope_utils.check_rope_inplace",
    "comfy_kitchen.backends.eager.rope._op_rms_rope_split_half_", "comfy_kitchen.backends.eager.rope._rms_rope1",
    "comfy_kitchen.backends.eager.rope.apply_rope_split_half1", "comfy_kitchen.backends.eager.rope.rms_rope_split_half",
    "comfy_kitchen.backends.eager.rope.rms_rope_split_half_", "comfy_kitchen.constraints.ExactDims.check",
    "comfy_kitchen.constraints.ParamConstraint.check_device", "comfy_kitchen.constraints.ParamConstraint.check_dtype",
    "comfy_kitchen.constraints.ValidationResult.__init__", "comfy_kitchen.constraints.ValidationResult.ok",
    "comfy_kitchen.constraints.validate_function_call", "comfy_kitchen.constraints.validate_param",
    "comfy_kitchen.registry.BackendRegistry._compute_capability", "comfy_kitchen.registry.BackendRegistry.get_capable_backend",
    "comfy_kitchen.registry.BackendRegistry.get_implementation", "comfy_kitchen.registry.BackendRegistry.is_available",
    "comfy_kitchen.registry.BackendRegistry.validate_backend_for_call", "comfy_kitchen.rms_rope_split_half_",
}


def _trace(model, spec, latent):
    called = {}

    def record(frame, event, arg):
        if event == "call" and frame.f_code is not _run_unit.__code__:
            module = frame.f_globals.get("__name__", "")
            package = module.partition(".")[0]
            if package != "torch" and package not in sys.stdlib_module_names:
                name = frame.f_code.co_qualname
                if module == "comfy_kitchen.constraints" and name == "__create_fn__.<locals>.__init__":
                    name = type(frame.f_locals.get("self")).__qualname__ + ".__init__"
                called[id(frame.f_code)] = (frame.f_code, f"{module}.{name}")

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        output = _run_unit(model, spec, latent)
    finally:
        sys.setprofile(previous)
    assert output.numel() and torch.isfinite(output).all()
    return called


def _missing(called, covered):
    # Some releases extract dtype, device and shape validation from validate_param.
    # Only the installed helper shares the environment's kitchen release check.
    target = "comfy_kitchen.constraints"
    module = sys.modules.get(target)
    check = vars(module).get("_validate_param_error") if type(module) is ModuleType else None
    installed = None
    if (type(check) is FunctionType and check.__module__ == target and check.__globals__ is vars(module)
            and check.__qualname__ == "_validate_param_error"):
        installed = check.__code__
    # On Python 3.11 a comprehension is a function of its own, so it is named by the function that it stands in.
    unseen = {re.sub(r"(\.<locals>|\.<(list|set|dict)comp>)+$", "", name) for identity, (body, name) in called.items()
              if identity not in covered and not (body is installed and name == target + "._validate_param_error")}
    return unseen - _MEMORY - _RESHAPE - _KERNELS


def test_only_the_installed_parameter_checker_has_release_evidence(comfy):
    import comfy_kitchen.constraints as constraints

    name = "comfy_kitchen.constraints._validate_param_error"
    checker = vars(constraints).get("_validate_param_error")
    if checker is not None:
        actual = checker.__code__
        assert not _missing({id(actual): (actual, name)}, {})
        assert _missing({id(actual): (actual, "other._validate_param_error")}, {})
        other = actual.replace()
        assert other is not actual
    else:
        other = _missing.__code__.replace(co_qualname="_validate_param_error")
    assert _missing({id(other): (other, name)}, {}) == {name}


@pytest.mark.parametrize("case", ["wan21", "wan22", "hunyuan_video", "hunyuan_video15", "ltx", "ltx_na", "minimax_h3"])
@torch.inference_mode()
def test_every_python_call_in_one_unit_has_evidence(comfy, case, monkeypatch):
    driver, _, _ = _generated(comfy, case)
    expected = census.census(driver)
    bindings = env.attention_bindings(driver.first_stage_model)
    assert all(item["code"] for item in bindings.values())
    if case == "minimax_h3":
        assert "global:comfy.ldm.minimax.vae" in bindings
    if case == "wan21":
        assert any(key.startswith("attr:optimized_attention:") for key in bindings)
    del driver
    worker, spec, latent = _generated(comfy, case)
    model = worker.first_stage_model
    covered = {}
    original = _Reader.code

    def remember(self, code, depth=0):
        result = original(self, code, depth)
        covered[id(code)] = code
        return result

    with monkeypatch.context() as patch:
        patch.setattr(_Reader, "code", remember)
        assert census.census(worker) == expected
        with env.adopted(model, {"attention": bindings, "flags": env.backend_flags()}):
            called = _trace(model, spec, latent)
    entry = model._adaptive_decode if spec.kind == H3_CHUNK else model.decode
    identity = id(entry.__func__.__code__)
    assert identity in called and identity in covered
    missing = _missing(called, covered)
    assert not missing
    # A missing decoder must turn the same trace red even when its qualified name stays the same.
    del covered[identity]
    assert _missing(called, covered) == {called[identity][1]}


@torch.inference_mode()
def test_conv3d_causal_conv2d_fast_path_is_tracked_in_wan_census(comfy, monkeypatch):
    import comfy.ops as ops
    import torch.nn.functional as F

    from dgx_monarch.vae_decode_stock import review_cast_declarations

    review_cast_declarations()
    vae, _, _ = _generated(comfy, "wan21")
    base = census.census(vae)
    if "conv2d" not in ops.disable_weight_init.Conv3d._conv_forward.__code__.co_names:
        return
    assert "global torch.nn.functional.conv2d" in base
    orig = F.conv2d
    monkeypatch.setattr(F, "conv2d", lambda *args, **kwargs: orig(*args, **kwargs))
    with pytest.raises(census.NoCensus, match="a function from outside ComfyUI and torch"):
        census.census(vae)
