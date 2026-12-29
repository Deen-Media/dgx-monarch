"""A function from outside ComfyUI and torch keeps a VAE decode on the driver.

Two hosts can hold the same custom node and still decode differently: its
function can read a setting of its own module, the environment or a file.
These tests stand in for the two hosts in one process. Most give each host its
own copy of the custom node's module with a setting of its own. The one that
runs the whole route uses a function whose answer depends on its thread, since
the simulated Worker decodes in a thread of its own.
"""
from __future__ import annotations

import ast
import functools
import inspect
import logging
import os
import sys
import textwrap
import types
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_remote, vae_decode_route
from dgx_monarch.actor.vae_decode import _run_unit
from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_protocol import with_input
from test_vae_decode_coverage import _generated
from test_vae_decode_driver_side import TILED, load_vae
from test_vae_decode_driver_side import vae_file as vae_file
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_split_comfy import _handle, _Ranks, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from vae_decode_witness import comfys_own

OUTSIDE = "a function from outside ComfyUI and torch"
FAMILIES = ["wan21", "wan22", "hunyuan_video", "hunyuan_video15", "ltx", "ltx_na", "minimax_h3"]
SCALED = "def forward(self, *args, **kwargs):\n    return stock(self, *args, **kwargs) * SCALE\n"


def _pack(source: str, **bindings) -> types.ModuleType:
    """One host's copy of a custom node's module."""
    module = types.ModuleType("some_pack.nodes")
    vars(module).update(bindings, torch=torch, os=os)
    exec(source, vars(module))  # noqa: S102 - fixed test sources
    return module


def _layer(case: str) -> type:
    """A layer class of ComfyUI's own that this family's decoder runs."""
    if case in ("wan21", "wan22"):
        from comfy.ldm.wan.vae import RMS_norm as layer
    elif case == "hunyuan_video":
        from comfy.ldm.modules.diffusionmodules.model import CarriedConv3d as layer
    elif case == "hunyuan_video15":
        from comfy.ldm.hunyuan_video.vae_refiner import RMS_norm as layer
    elif case == "minimax_h3":
        from comfy.ldm.minimax.vae import ViT3DDecoder as layer
    elif case == "ltx_na":
        from comfy.ldm.lightricks.vae.na_diffusion_decoder import RMSNorm as layer
    else:
        from comfy.ldm.lightricks.vae.pixel_norm import PixelNorm as layer
    return layer


@pytest.mark.parametrize("case", FAMILIES)
@torch.inference_mode()
def test_one_custom_node_with_a_setting_per_host_ends_the_split(comfy, case, monkeypatch):
    """The two hosts' pixels differ, so no census may let one take the other's units."""
    vae, spec, latent = _generated(comfy, case)
    model = vae.first_stage_model
    for index, weight in enumerate(model.parameters()):
        weight.copy_(torch.randn(weight.shape, generator=torch.Generator().manual_seed(index)) * 0.05)
    layer = _layer(case)
    assert any(type(module) is layer for module in model.modules())
    stock = census(vae)
    pixels = []
    for scale in (1.0, 1.5):
        with monkeypatch.context() as patch:
            patch.setattr(layer, "forward", _pack(SCALED, stock=layer.forward, SCALE=scale).forward)
            pixels.append(_run_unit(model, spec, latent))
            with pytest.raises(NoCensus, match=f"some_pack.nodes.forward, {OUTSIDE}"):
                census(vae)
    assert float((pixels[0] - pixels[1]).abs().max()) > 1e-3
    assert census(vae) == stock


@pytest.mark.parametrize("place", ["the decoder's own forward", "cast_bias_weight", "get_free_memory"])
@pytest.mark.parametrize("case", FAMILIES)
def test_the_reason_names_the_nodes_function_and_not_the_one_it_calls(comfy, case, place, monkeypatch):
    """The node's function runs the stock one, which is then reached from outside ComfyUI as well."""
    import comfy.model_management
    import comfy.ops

    with torch.inference_mode():
        vae, _, _ = _generated(comfy, case)
    stock_entries = census(vae)
    owner, name = {"cast_bias_weight": (comfy.ops, "cast_bias_weight"),
                   "get_free_memory": (comfy.model_management, "get_free_memory")}.get(
        place, (type(vae.first_stage_model.decoder), "forward"))
    pack = _pack("def forward(*args, **kwargs):\n    return stock(*args, **kwargs)\n", stock=getattr(owner, name))
    monkeypatch.setattr(owner, name, pack.forward)
    if place == "get_free_memory" and case in ("ltx", "ltx_na"):  # no code of these decoders asks for it
        assert census(vae) == stock_entries
        return
    with pytest.raises(NoCensus, match=f"some_pack.nodes.forward, {OUTSIDE}"):
        census(vae)


def test_the_reason_calls_nothing_missing_that_this_comfyui_has(comfy, monkeypatch):
    """The node reaches torch through ComfyUI's memory module, which the check does not follow."""
    import comfy.model_management
    from comfy.ldm.wan import vae as wan

    with torch.inference_mode():
        vae, _, _ = _generated(comfy, "wan21")
    pack = _pack("def forward(self, x):\n    library = management.torch\n    return stock(self, x) + library.zeros(1)\n",
                 stock=wan.RMS_norm.forward, management=comfy.model_management)
    monkeypatch.setattr(wan.RMS_norm, "forward", pack.forward)
    with pytest.raises(NoCensus, match=f"an indirect memory helper reference, in some_pack.nodes.forward, {OUTSIDE}"):
        census(vae)


def _scaled_source(stock) -> str:
    """The function's own source, with its answer multiplied by a value from the environment."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(stock)))

    class Scaled(ast.NodeTransformer):
        def visit_Return(self, node):
            scale = ast.parse("float(os.environ.get('SOME_PACK_SCALE', '1'))", mode="eval").body
            node.value = ast.BinOp(node.value, ast.Mult(), scale)
            return node

    body = Scaled().visit(tree).body[0]
    body.decorator_list = []
    body.body.insert(0, ast.parse("import os").body[0])
    return ast.unparse(ast.fix_missing_locations(tree))


@pytest.mark.parametrize("form", ["a module named comfy.some_pack", "the namespace of ComfyUI's module"])
@pytest.mark.parametrize("case", FAMILIES)
def test_code_that_only_calls_itself_comfyuis_ends_the_split(comfy, case, form, monkeypatch):
    with torch.inference_mode():
        vae, _, _ = _generated(comfy, case)
    layer = _layer(case)
    before, stock, made = census(vae), vars(layer)["forward"], {}
    if form == "a module named comfy.some_pack":
        pack = types.ModuleType("comfy.some_pack")
        vars(pack).update(torch=torch, os=os, stock=stock)
        monkeypatch.setitem(sys.modules, "comfy.some_pack", pack)
        exec("def forward(self, *args, **kwargs):\n"  # noqa: S102 - fixed test sources
             "    return stock(self, *args, **kwargs) * float(os.environ.get('SOME_PACK_SCALE', '1'))\n", vars(pack), made)
    else:
        exec(_scaled_source(stock), stock.__globals__, made)  # noqa: S102 - ComfyUI's own source with one change
    with monkeypatch.context() as patch:
        patch.setattr(layer, "forward", made["forward"])
        with pytest.raises(NoCensus, match="forward, which is not in ComfyUI's own file of that module"):
            census(vae)
    assert census(vae) == before


@pytest.mark.parametrize("case", FAMILIES)
def test_a_custom_node_that_leaves_the_decoder_alone_changes_nothing(comfy, case, monkeypatch):
    import comfy.samplers

    with torch.inference_mode():
        vae, _, _ = _generated(comfy, case)
    stock = census(vae)
    pack = _pack("class Node:\n    def run(self, x):\n        return x * SCALE\n" + SCALED,
                 SCALE=2.0, stock=comfy.samplers.KSampler.sample)
    monkeypatch.setitem(sys.modules, "some_pack.nodes", pack)
    monkeypatch.setitem(__import__("nodes").NODE_CLASS_MAPPINGS, "SomePackNode", pack.Node)
    monkeypatch.setattr(comfy.samplers.KSampler, "sample", pack.forward)
    monkeypatch.setattr(comfy.sd, "load_checkpoint_guess_config", pack.forward)
    # The transformers library hangs a helper on torch's Module like this once it has built a model.
    monkeypatch.setattr(torch.nn.Module, "smart_apply", pack.forward, raising=False)
    # LLaVA's disable_torch_init() replaces these two for the life of the process.
    monkeypatch.setattr(torch.nn.Linear, "reset_parameters", pack.forward)
    monkeypatch.setattr(torch.nn.LayerNorm, "reset_parameters", pack.forward)
    # Others skip the random weights of a model they are about to fill.
    for name in ("kaiming_uniform_", "uniform_", "ones_", "zeros_"):
        monkeypatch.setattr(torch.nn.init, name, pack.forward)
    assert census(vae) == stock


def test_a_custom_nodes_wrapper_on_the_vae_object_does_not_end_the_split(comfy, vae_file, vae_folder, monkeypatch):
    """A unit runs none of the VAE object's own methods, so one there is compared and not refused."""
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    monkeypatch.setattr(comfy.sd.VAE, "encode", _pack(SCALED, SCALE=1.0, stock=comfy.sd.VAE.encode).forward)
    assert census(vae)


def _replace(path: str, monkeypatch, model) -> None:
    import comfy.ldm.wan.vae as wan
    import comfy.ops as ops

    pack = _pack("SCALE = 2.0\n"
                 "def forward(self, x):\n    return x * SCALE\n"
                 "def reads_environment(self, x):\n    return x * float(os.environ.get('SOME_PACK_SCALE', '1'))\n"
                 "def join(xl, dim):\n    return torch.cat(xl, dim) * SCALE\n"
                 "class Block(torch.nn.Module):\n    def forward(self, x, *args):\n        return x * SCALE\n")
    if path == "method":
        monkeypatch.setattr(wan.RMS_norm, "forward", pack.forward)
    elif path == "environment":
        monkeypatch.setattr(wan.RMS_norm, "forward", pack.reads_environment)
    elif path == "helper":
        monkeypatch.setattr(wan, "torch_cat_if_needed", pack.join)
    elif path == "partial helper":
        monkeypatch.setattr(wan, "torch_cat_if_needed", functools.partial(pack.join))
    elif path == "read from its module":
        monkeypatch.setattr(ops, "some_pack", pack, raising=False)
        made = comfys_own(monkeypatch, ops, "def extra(self, x):\n    return some_pack.forward(self, x)\n")
        monkeypatch.setattr(ops.disable_weight_init.Conv3d, "extra", made["extra"], raising=False)
    elif path == "layer class":
        made = type("AddedNorm", (torch.nn.RMSNorm, ops.CastWeightBiasOp), {"forward": pack.forward})
        made.__module__, made.__qualname__ = "comfy.ops", "disable_weight_init.AddedNorm"
        monkeypatch.setattr(ops.disable_weight_init, "AddedNorm", made, raising=False)
    elif path == "child module":
        monkeypatch.setitem(model.decoder.middle._modules, "0", pack.Block())
    elif path == "torch layer":
        monkeypatch.setattr(torch.nn.SiLU, "forward", pack.forward)
    elif path == "torch base":
        monkeypatch.setattr(torch.nn.RMSNorm, "forward", pack.forward)
    elif path == "torch base method":
        monkeypatch.setattr(torch.nn.modules.conv._ConvNd, "extra_repr", pack.forward)
    elif path == "torch base property":
        monkeypatch.setattr(torch.nn.RMSNorm, "extra_repr", property(pack.forward))
    elif path == "torch base object":
        monkeypatch.setattr(torch.nn.modules.conv._ConvNd, "extra_repr", pack.Block())
    elif path == "added to torch and used":
        monkeypatch.setattr(torch.nn.Module, "some_pack_scale", pack.forward, raising=False)
        made = comfys_own(monkeypatch, wan, "def forward(self, x):\n    return self.some_pack_scale(x)\n")
        monkeypatch.setattr(wan.RMS_norm, "forward", made["forward"])
    elif path == "added to torch and read as text":
        monkeypatch.setattr(torch.nn.Module, "some_pack_scale", pack.forward, raising=False)
        made = comfys_own(monkeypatch, wan, "def forward(self, x):\n    return getattr(self, 'some_pack_scale')(x)\n")
        monkeypatch.setattr(wan.RMS_norm, "forward", made["forward"])
    elif path == "torch base static method":
        monkeypatch.setattr(torch.nn.RMSNorm, "extra_repr", staticmethod(pack.forward))
    elif path == "torch base class method":
        monkeypatch.setattr(torch.nn.RMSNorm, "extra_repr", classmethod(pack.forward))
    elif path == "looks like a named tuple":
        pack._tuple_new = tuple.__new__
        monkeypatch.setattr(torch.nn.SiLU, "forward", pack.forward)
    elif path == "torch layer partialmethod":
        monkeypatch.setattr(torch.nn.SiLU, "forward", functools.partialmethod(pack.forward))
    elif path == "torch layer descriptor":
        binds = type("Binds", (), {"__get__": lambda self, obj, cls=None: functools.partial(pack.forward, obj)})
        monkeypatch.setattr(torch.nn.SiLU, "forward", binds())
    elif path == "added to torch for Python":
        monkeypatch.setattr(torch.nn.RMSNorm, "__getattribute__", pack.forward, raising=False)
    else:
        assert path == "torch base partial"
        monkeypatch.setattr(torch.nn.RMSNorm, "forward", functools.partial(torch.nn.functional.relu, inplace=False))


@pytest.mark.parametrize("path", [
    "method", "environment", "helper", "partial helper", "read from its module", "layer class", "child module",
    "torch layer", "torch base", "torch base method", "torch base property", "torch base partial",
    "torch base object", "added to torch and used", "added to torch for Python", "added to torch and read as text",
    "torch base static method", "torch base class method", "looks like a named tuple", "torch layer partialmethod",
    "torch layer descriptor"])
def test_every_way_in_for_an_outside_function_ends_the_split(comfy, path, monkeypatch):
    with torch.inference_mode():
        vae, _, _ = _generated(comfy, "wan21")
    stock = census(vae)
    with monkeypatch.context() as patch:
        _replace(path, patch, vae.first_stage_model)
        own = path in ("torch base partial", "torch base object", "torch layer partialmethod", "torch layer descriptor")
        with pytest.raises(NoCensus, match="is not torch's own method" if own else OUTSIDE):
            census(vae)
    assert census(vae) == stock


@pytest.mark.parametrize("read", ["self.{}", "getattr(self, '{}')"], ids=["attribute", "getattr"])
@pytest.mark.parametrize("name", ["__slots__", "__firstlineno__", "__static_attributes__"])
def test_a_layer_that_reads_a_class_fact_the_census_leaves_out_ends_the_split(comfy, name, read, monkeypatch):
    """These three follow the source file's layout, so they are not compared and no decoder may use one."""
    import comfy.ops as ops

    with torch.inference_mode():
        vae, _, _ = _generated(comfy, "wan21")
    made = comfys_own(monkeypatch, ops, (
        "class disable_weight_init:\n"
        "    class AddedNorm(torch.nn.RMSNorm, CastWeightBiasOp):\n"
        f"        def forward(self, input):\n            return input * {read.format(name)}\n"))
    layer = made["disable_weight_init"].AddedNorm
    setattr(layer, name, 2)
    monkeypatch.setattr(ops.disable_weight_init, "AddedNorm", layer, raising=False)
    with pytest.raises(NoCensus, match="dynamically"):
        census(vae)


def test_an_outside_function_that_answers_per_host_leaves_the_image_the_drivers(
        comfy, vae_file, vae_folder, wrappers, monkeypatch, caplog):
    """The whole route with Load VAE's object and the Worker's real endpoint. Both hosts hold one custom
    node over ``torch.nn.SiLU.forward``, which the Wan decoder runs, and it answers differently on the
    Worker. The image must be the driver's own, byte for byte, with one line saying why."""
    import threading

    from dgx_monarch import vae_decode_telemetry
    from dgx_monarch.actor import vae_decode

    pack = _pack("def forward(self, x):\n"
                 "    on_worker = threading.current_thread().name.startswith('ThreadPoolExecutor')\n"
                 "    return torch.nn.functional.silu(x) * (1.5 if on_worker else 1.0)\n", threading=threading)
    monkeypatch.setattr(torch.nn.SiLU, "forward", pack.forward)
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    latent = torch.randn(1, 16, 3, 12, 12, generator=torch.Generator().manual_seed(11))
    with torch.inference_mode():
        driver_only = vae.decode_tiled(latent, **TILED)  # nothing armed yet: the driver's own decode

    worker = SimpleNamespace(rank=1, world=2, _setup_key=("topology",), _active_worker_args={}, uma_reserve_gb=0.0)
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 64 << 30)  # no host reading in a test
    replies = []

    class _WorkerRanks(_Ranks):
        def sender(self, handle, token, base, inputs):
            def send(rank, index):
                request = with_input({**base, **vae_decode_remote.address(handle, rank, base["context"]),
                                      "unit": index}, inputs[index])

                def run():
                    replies.append(vae_decode.run(worker, request))
                    return replies[-1]
                return self.pool.submit(run)
            return send

    simulated = _WorkerRanks(compute=None)
    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    try:
        with torch.inference_mode():
            image = vae.decode_tiled(latent, **TILED)
    finally:
        simulated.pool.shutdown(wait=True)
        vae_decode.drop_resident(worker)
    assert same_bytes(image, driver_only)
    record = vae_decode_telemetry.last()
    assert not record["split"] and not replies
    assert f"some_pack.nodes.forward, {OUTSIDE}" in record["reason"]
    assert sum("Worker-assisted VAE decode is off for this VAE" in line.getMessage() for line in caplog.records) == 1


@pytest.mark.parametrize("source, reason", [
    ("calls = 0\ndef after(*args):\n    global calls\n    calls += 1\n    return stock(*args)\n", "may rebind a global"),
    ("log = logging.getLogger('some_pack')\ndef after(*args):\n    log.debug('called')\n    return stock(*args)\n",
     "cannot be verified")], ids=["counter", "logger"])
def test_a_reason_that_comes_first_still_names_the_outside_function(comfy, source, reason, monkeypatch):
    import comfy.model_management as mm

    with torch.inference_mode():
        vae, _, _ = _generated(comfy, "wan21")
    pack = _pack(source, logging=logging, stock=mm.soft_empty_cache)
    monkeypatch.setattr(mm, "soft_empty_cache", pack.after)
    with pytest.raises(NoCensus, match=f"{reason}, in some_pack.nodes.after, {OUTSIDE}"):
        census(vae)
