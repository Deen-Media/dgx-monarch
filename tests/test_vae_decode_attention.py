"""Which attention functions a VAE decode may share with the Workers.

ComfyUI's own and this package's are compared between the hosts. A custom
node's is not: it can read a setting of its own, the environment or a file, so
equal code does not mean an equal answer, and the whole decode stays on the
driver. The simulated Worker decodes in a thread of its own.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import types
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_env, vae_decode_remote, vae_decode_route, vae_decode_telemetry
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_attention import check_attention, sites
from dgx_monarch.vae_decode_census import attention_digest, for_driver
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_protocol import with_input
from test_vae_decode_coverage import _generated
from test_vae_decode_driver_side import TILED, load_vae
from test_vae_decode_driver_side import vae_file as vae_file
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_split_comfy import _handle, _Ranks, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from vae_decode_witness import stand_ins as stand_ins

FAMILIES = ["wan21", "wan22", "hunyuan_video", "hunyuan_video15", "ltx", "ltx_na", "minimax_h3"]
OUTSIDE = "a function from outside ComfyUI and torch"
READS = {
    "nothing": "1.0",
    "its module": "SCALE",
    "environ": "float(os.environ.get('SOME_PACK_SCALE', '1'))",
    "getenv": "float(os.getenv('SOME_PACK_SCALE', '1'))",
    "a file": "float(open('/proc/uptime').read().split()[0])",
    "a clock": "time.time()",
}


def _node(read: str, **bindings) -> types.ModuleType:
    """A custom node that wraps the attention ComfyUI had bound."""
    import time

    module = types.ModuleType("some_pack.nodes")
    vars(module).update({"os": os, "time": time, "SCALE": 2.0, **bindings})
    exec("def attention(q, k, v):\n"  # noqa: S102 - fixed test sources
         f"    return stock(q, k, v) * {read}\n", vars(module))
    return module


def _bind(monkeypatch, model, make) -> None:
    """Put ``make(stock)`` at every place this decoder reads its attention from."""
    found, _ = sites(model)
    assert found
    for target in found.values():
        monkeypatch.setattr(target, "optimized_attention", make(target.optimized_attention))


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("case", ["wan21", "minimax_h3"])
def test_a_custom_nodes_attention_keeps_the_decode_on_the_driver(comfy, monkeypatch, case, read):
    with torch.inference_mode():
        vae, _, _ = _generated(comfy, case)
    node = _node(READS[read])

    def make(stock):
        node.stock = stock
        return node.attention

    said: list[str] = []
    assert for_driver(vae, said.append)[0] is not None and not said
    with monkeypatch.context() as patch:
        _bind(patch, vae.first_stage_model, make)
        entries, reason = for_driver(vae, said.append)
        assert entries is None and f"some_pack.nodes.attention, {OUTSIDE}" in reason
        # A driver of an older build could still send a digest for it: the Worker refuses that too.
        sent = {site: {"name": "some_pack.nodes.attention", "registry": None, "code": "a" * 32}
                for site in sites(vae.first_stage_model)[0]}
        patch.setitem(sys.modules, "some_pack.nodes", node)
        with pytest.raises(vae_decode_env.Decline, match="attention code differs"):
            with vae_decode_env.adopted(vae.first_stage_model, {"attention": sent}):
                pass
    assert said == [reason]
    assert for_driver(vae, said.append)[0] is not None and said == [reason]


@pytest.mark.parametrize("case", FAMILIES)
def test_comfyuis_and_this_packages_attention_can_be_shared(comfy, monkeypatch, case):
    """Their code can. Two options under which ComfyUI on a GPU takes three of them end the split before this check
    (below). ComfyUI on a CPU, as here, takes two of the three without an option."""
    from comfy.ldm.modules import attention
    from comfy.ldm.modules.diffusionmodules import model as vae_attention

    import dgx_monarch.adapters.stock_attention as pack

    with torch.inference_mode():
        vae, _, _ = _generated(comfy, case)
    check_attention(vae.first_stage_model)
    if not sites(vae.first_stage_model)[0]:
        return
    own = types.FunctionType((lambda q, k, v, heads, **kwargs: q).__code__, vars(pack))
    for choice in (attention.attention_basic, attention.attention_sub_quad, attention.attention_split,
                   attention.attention_pytorch, attention.attention_comfy_kitchen_int8,
                   vae_attention.normal_attention, vae_attention.pytorch_attention, own):
        with monkeypatch.context() as patch:
            _bind(patch, vae.first_stage_model, lambda _stock, choice=choice: choice)
            entries, reason = for_driver(vae, pytest.fail)
            assert entries is not None, reason


def test_an_installed_attention_library_behind_comfyuis_function_is_refused(comfy, monkeypatch):
    """ComfyUI's SageAttention path calls the installed package, whose code no list of settings covers."""
    from comfy.ldm.modules import attention

    library = types.ModuleType("sageattention.core")
    exec("def sageattn(q, k, v, **kwargs):\n    return q\n", vars(library))  # noqa: S102
    monkeypatch.setattr(attention, "sageattn", library.sageattn, raising=False)
    with torch.inference_mode():
        vae, _, _ = _generated(comfy, "minimax_h3")
    with monkeypatch.context() as patch:
        _bind(patch, vae.first_stage_model, lambda _stock: attention.attention_sage)
        entries, reason = for_driver(vae, lambda _why: None)
    assert entries is None and "sageattention.core.sageattn" in reason


@pytest.mark.parametrize("read", ["other.SCALE", "other.TABLE['a']", "other.scale()", "SCALE"])
@pytest.mark.usefixtures("stand_ins")
def test_a_setting_of_another_package_never_goes_unnoticed(monkeypatch, read):
    """ComfyUI's own attention reads the value here. Two hosts must differ, or the function is refused."""
    def proof(value):
        other = types.ModuleType("some_pack.settings")
        exec("def scale(): return SCALE", vars(other))  # noqa: S102
        other.SCALE, other.TABLE = value, {"a": value}
        monkeypatch.setitem(sys.modules, "some_pack.settings", other)
        module = types.ModuleType("comfy.ldm.modules.scaled")
        vars(module).update(other=other, SCALE=value)
        exec(f"def attention(q, k, v, heads): return q * {read}", vars(module))  # noqa: S102
        return attention_digest(module.attention)

    first, second = proof(2.0), proof(3.0)
    assert first is None or first != second


def test_attention_that_cannot_be_read_gives_a_reason_and_no_error(comfy, monkeypatch):
    from dgx_monarch import vae_decode_census

    with torch.inference_mode():
        vae, _, _ = _generated(comfy, "wan21")
    monkeypatch.setattr(vae.first_stage_model.decoder.middle[1], "optimized_attention",
                        SimpleNamespace(__call__=None))
    with pytest.raises(NoCensus, match="whose code cannot be read"):
        check_attention(vae.first_stage_model)
    monkeypatch.undo()

    def broken(*_args, **_kwargs):
        raise ZeroDivisionError("a fault in the reader")

    monkeypatch.setattr(vae_decode_census, "check_declarations", broken)
    entries, reason = for_driver(vae, lambda _why: None)
    assert entries is None and "ZeroDivisionError" in reason


def test_attention_that_answers_per_host_leaves_the_image_the_drivers(
        comfy, vae_file, vae_folder, wrappers, monkeypatch, caplog):
    """The whole route, with Load VAE's object and the Worker's real endpoint."""
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    node = _node("(1.5 if threading.current_thread().name.startswith('ThreadPoolExecutor') else 1.0)",
                 threading=threading)
    monkeypatch.setitem(sys.modules, "some_pack.nodes", node)

    def make(stock):
        node.stock = stock
        return node.attention

    _bind(monkeypatch, vae.first_stage_model, make)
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
    assert f"some_pack.nodes.attention, {OUTSIDE}" in record["reason"]
    assert sum("Worker-assisted VAE decode is off for this VAE" in line.getMessage() for line in caplog.records) == 1


@pytest.mark.parametrize("option", ["--use-split-cross-attention", "--use-quad-cross-attention"])
def test_under_an_option_that_goes_by_free_memory_the_driver_decodes_alone(
        comfy, vae_file, vae_folder, wrappers, monkeypatch, caplog, option):
    """ComfyUI's own parser and Load VAE's object. The mesh and the VAE's file are not even looked at."""
    from comfy.cli_args import args, parser

    name = option[2:].replace("-", "_")
    assert getattr(parser.parse_args([option]), name) is True and getattr(args, name) is False
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    latent = torch.randn(1, 16, 3, 12, 12, generator=torch.Generator().manual_seed(11))
    with torch.inference_mode():
        driver_only = vae.decode_tiled(latent, **TILED)  # nothing armed yet: the driver's own decode

    reached: list[str] = []
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    monkeypatch.setattr(vae_decode_route, "armed_handle", lambda: reached.append("the mesh"))
    monkeypatch.setattr(vae_decode_remote, "vae_source", lambda *_args, **_kwargs: reached.append("the VAE's file"))
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *_args: reached.append("a request"))
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    with torch.inference_mode():
        vae.decode_tiled(latent, **TILED)
        assert reached == ["the mesh"]  # without the option the route goes on to it
        reached.clear()
        caplog.clear()
        monkeypatch.setattr(args, name, True)
        image = vae.decode_tiled(latent, **TILED)
    assert same_bytes(image, driver_only) and not reached
    said = [line.getMessage() for line in caplog.records if "VAE decode not split" in line.getMessage()]
    assert said == [f"VAE decode not split (wan21, VAE Decode (Tiled)): this driver's ComfyUI runs with {option}. "
                    "ComfyUI's attention then sizes its steps by free memory, and DGX Monarch splits no decode"]
