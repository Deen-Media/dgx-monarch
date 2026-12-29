"""Real ComfyUI: what the driver decides before a Worker-assisted VAE decode splits.

A small real Wan 2.1 VAE file, loaded by ComfyUI's own Load VAE from a vae
folder, goes through the installed decode wrappers on the CPU path:

* the file a Worker loads is named as Load VAE lists it, through a symlinked
  file or folder and for a name that starts with two dots;
* a decode called with ``samples_in`` by keyword reaches ComfyUI's decode
  through the decode relief and the split's wrapper alike;
* a driver whose VAE decodes on the CPU (``--cpu-vae`` or ``--cpu``) keeps
  the whole decode, since a Worker decodes on its GPU;
* a decode environment the driver cannot read ends the split, never the
  stock decode;
* a VAE with quantized layers stays on the driver, since Load VAE builds them
  in a compute dtype of its own and a Worker builds them in the VAE dtype;
* a decode splits from its decoder's least size on, with the sizes a user has.

Skipped where ComfyUI is not importable, as in the ordinary CI job.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import types
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from comfy_version_helpers import H3_ADDITIONS_RELEASE, skip_or_fail
from dgx_monarch import vae_decode_env, vae_decode_families, vae_decode_relief, vae_decode_remote, vae_decode_route
from dgx_monarch.gate_artifacts import artifact_signature
from dgx_monarch.vae_decode_families import DECODE, DECODE_TILED, classify
from dgx_monarch.vae_decode_protocol import with_input
from test_vae_decode_split_comfy import _handle, _Ranks, same_bytes
from test_vae_decode_split_comfy import comfy as comfy  # the fixture tests ask for by name
from vae_decode_witness import comfys_own, tiles_counted
from vae_decode_witness import stand_ins as stand_ins

TILED = {"tile_x": 8, "tile_y": 8, "overlap": 2, "tile_t": 2, "overlap_t": 1}
A_USERS_SIZES = vae_decode_families.LEAST_MEGAPIXELS  # conftest.py sets them to 0 for each test of this file


@pytest.fixture
def vae_file(comfy, tmp_path):
    """A small real Wan 2.1 VAE (ComfyUI reads its width from the file) in a store outside the vae folder."""
    from comfy.ldm.wan.vae import WanVAE
    from safetensors.torch import save_file

    model = WanVAE(dim=8, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                   temperal_downsample=[False, True, True])
    generator = torch.Generator().manual_seed(5)
    state = {key: torch.randn(value.shape, generator=generator) * 0.05 for key, value in model.state_dict().items()}
    store = tmp_path / "store"
    store.mkdir()
    path = store / "wan_small.safetensors"
    save_file(state, str(path))
    return path


@pytest.fixture
def vae_folder(comfy, tmp_path, monkeypatch):
    """Point ComfyUI's vae folder at an empty folder of this test."""
    import folder_paths

    root = tmp_path / "models" / "vae"
    root.mkdir(parents=True)
    _paths, extensions = folder_paths.folder_names_and_paths["vae"]
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "vae", ([str(root)], extensions))
    return root


def load_vae(name):
    """ComfyUI's Load VAE node, as a graph runs it."""
    return __import__("nodes").VAELoader().load_vae(name)[0]


@pytest.fixture
def wrappers(comfy, monkeypatch):
    """Install the decode relief and the split's wrappers as a driver does; put ComfyUI's back after."""
    import comfy.samplers

    monkeypatch.setattr(comfy.sd.VAE, "decode", comfy.sd.VAE.decode)
    monkeypatch.setattr(comfy.sd.VAE, "decode_tiled", comfy.sd.VAE.decode_tiled)
    monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", comfy.utils.tiled_scale_multidim)
    monkeypatch.setattr(comfy.samplers.CFGGuider, "sample", comfy.samplers.CFGGuider.sample)
    vae_decode_relief.install()
    vae_decode_route.install()


@pytest.fixture
def armed(monkeypatch, ranks_seen):
    """An armed, set-up mesh with one Worker rank on another GPU, its units recorded."""
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    return ranks_seen


@pytest.fixture
def ranks_seen(monkeypatch):
    simulated = _Ranks(lambda latent: latent)
    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)
    yield simulated
    simulated.pool.shutdown(wait=True)


def not_split_lines(caplog):
    return [record.getMessage() for record in caplog.records if "not split" in record.getMessage()]


def test_load_vae_names_each_file_as_it_lists_it_through_symlinks_and_dotted_names(comfy, vae_file, vae_folder):
    """The Worker resolves the name it is sent in its own vae folder; the name is the one Load VAE lists."""
    import folder_paths

    from dgx_monarch.actor.comfy_bridge import resolve_model_path

    store = vae_file.parent
    (store / "blobs").mkdir()
    (store / "blobs" / "0a1b2c").write_bytes(vae_file.read_bytes())
    (store / "videos").mkdir()
    (store / "videos" / "clip.safetensors").write_bytes(vae_file.read_bytes())
    (vae_folder / "plain.safetensors").write_bytes(vae_file.read_bytes())
    # A file and a folder kept on other storage, and a relative link into a download cache.
    (vae_folder / "linked.safetensors").symlink_to(vae_file)
    (vae_folder / "video").symlink_to(store / "videos", target_is_directory=True)
    (vae_folder / "cached.safetensors").symlink_to(os.path.relpath(store / "blobs" / "0a1b2c", vae_folder))
    # A second name for a file in the same folder, and names that start with two dots.
    (vae_folder / "sub").mkdir()
    (vae_folder / "sub" / "real_blob.safetensors").write_bytes(vae_file.read_bytes())
    (vae_folder / "alias.safetensors").symlink_to("sub/real_blob.safetensors")
    (vae_folder / "..dots.safetensors").write_bytes(vae_file.read_bytes())
    (vae_folder / "..archive").mkdir()
    (vae_folder / "..archive" / "old.safetensors").write_bytes(vae_file.read_bytes())

    listed = set(folder_paths.get_filename_list("vae"))
    names = ["plain.safetensors", "linked.safetensors", "video/clip.safetensors", "cached.safetensors",
             "alias.safetensors", "..dots.safetensors", "..archive/old.safetensors"]
    assert set(names) <= listed, listed
    signature = artifact_signature(str(vae_file))
    for name in names:
        source = vae_decode_remote.vae_source(load_vae(name))
        assert isinstance(source, dict), (name, source)
        assert (source["folder"], source["name"], source["signature"]) == ("vae", name, signature), source
        # A Worker with the same layout finds the same bytes under that name.
        assert artifact_signature(resolve_model_path("vae", source["name"])) == signature


def test_the_signature_is_of_the_file_load_vae_opened_through_a_root_with_dotdot_after_a_symlink(
        comfy, vae_file, tmp_path, monkeypatch):
    """A vae folder registered as ``<symlink>/../vae``, as a custom node can register one from a
    symlinked pack folder: the OS resolves the link before the "..", so Load VAE opens one file,
    while the same path read as text names another. The signature the Workers check is the one
    of the file Load VAE opened."""
    import folder_paths

    (tmp_path / "pack" / "nodes").mkdir(parents=True)
    (tmp_path / "pack" / "vae").mkdir()
    (tmp_path / "vae").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "pack" / "nodes", target_is_directory=True)
    opened = tmp_path / "pack" / "vae" / "wan_small.safetensors"
    opened.write_bytes(vae_file.read_bytes())
    # The path read as text, with the ".." taken off before the link: another file.
    (tmp_path / "vae" / "wan_small.safetensors").write_bytes(b"\0" * 4096)
    _paths, extensions = folder_paths.folder_names_and_paths["vae"]
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "vae",
                        ([os.path.join(str(tmp_path / "link"), os.pardir, "vae")], extensions))
    source = vae_decode_remote.vae_source(load_vae("wan_small.safetensors"))
    assert isinstance(source, dict), source
    assert source["name"] == "wan_small.safetensors"
    assert source["signature"] == artifact_signature(str(opened))


def test_a_keyword_samples_in_reaches_comfyuis_decode_through_both_wrappers(comfy, vae_file, vae_folder,
                                                                             wrappers, armed, caplog):
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    latent = torch.randn(1, 16, 3, 12, 12, generator=torch.Generator().manual_seed(6))
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    with torch.inference_mode():
        positional = vae.decode(latent)
        caplog.clear()
        assert same_bytes(vae.decode(samples_in=latent), positional)
        assert same_bytes(vae.decode(samples_in=latent, vae_options={}), positional)
        assert same_bytes(vae.decode_tiled(samples=latent, **TILED), vae.decode_tiled(latent, **TILED))
    # Each keyword call was read as a decode like any other: Wan splits only through VAE Decode (Tiled).
    assert sum("use VAE Decode (Tiled) to split it" in line for line in not_split_lines(caplog)) == 2
    # Off, the wrappers pass the call through as it came.
    vae_decode_route._ARMED = None
    with torch.inference_mode():
        assert same_bytes(vae.decode(samples_in=latent), positional)


def _plain(stock):
    def wrapper(self, *args, **kwargs):
        return stock(self, *args, **kwargs)
    return wrapper


def _named_default(stock):
    def wrapper(self, x=None, *args, **kwargs):
        return stock(self, *((x,) if x is not None else ()), *args, **kwargs)
    return wrapper


@pytest.mark.parametrize("shape", [_plain, _named_default], ids=["(self, *a, **k)", "(self, x=None, *a, **k)"])
def test_the_latent_is_read_under_another_custom_nodes_plain_wrapper(comfy, vae_file, vae_folder, armed,
                                                                      monkeypatch, caplog, shape):
    """Another custom node wrapped VAE.decode and VAE.decode_tiled before the split installed, with
    wrappers that set no __wrapped__, so the signature the split reads is theirs: (self, *args,
    **kwargs), or one that names the latent with a default and so leaves it unbound when the
    caller passes samples_in or samples by name. The latent is still the one the caller passed,
    by position or by name."""
    import comfy.utils

    for entry in ("decode", "decode_tiled"):
        monkeypatch.setattr(comfy.sd.VAE, entry, shape(getattr(comfy.sd.VAE, entry)))
    monkeypatch.setattr(comfy.utils, "tiled_scale_multidim", comfy.utils.tiled_scale_multidim)
    vae_decode_route.install()
    seen = []
    real_open = vae_decode_route._open

    def recorded(vae, samples, entry):
        seen.append(samples)
        return real_open(vae, samples, entry)

    monkeypatch.setattr(vae_decode_route, "_open", recorded)
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    # A still of 96x96 pixels, kept on the driver as a small decode: conftest.py sets the least sizes to 0.
    monkeypatch.setitem(vae_decode_families.LEAST_MEGAPIXELS, "wan21", 1.0)
    still = torch.randn(1, 16, 1, 12, 12, generator=torch.Generator().manual_seed(9))
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    with torch.inference_mode():
        vae.decode(still)
        vae.decode(samples_in=still)
        vae.decode_tiled(still, **TILED)
        vae.decode_tiled(samples=still, **TILED)
    assert len(seen) == 4 and all(samples is still for samples in seen), [type(item) for item in seen]
    tiled = [line for line in not_split_lines(caplog) if "(wan21, VAE Decode (Tiled))" in line]
    assert len(tiled) == 2 and all("this decode is small and one Spark is as fast" in line for line in tiled), tiled


def test_a_real_vae_splits_from_its_least_size_on(comfy, vae_file, vae_folder, wrappers, armed, monkeypatch, caplog):
    """Wan 2.1 at 832x480: 57 frames are 22.7 MP and stay with ComfyUI's decode, 61 are 24.3 MP and split.

    The latents go through the installed ``VAE.decode_tiled``. No tile is decoded, since a real one of this size takes
    long on a CPU.
    """
    monkeypatch.setattr(vae_decode_families, "LEAST_MEGAPIXELS", A_USERS_SIZES)
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    below, enough = (torch.zeros(1, 16, frames, 60, 104) for frames in (15, 16))
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    with torch.inference_mode(), monkeypatch.context() as patch:
        patch.setattr(comfy.sd.VAE, "decode_tiled_3d", lambda _self, samples, **_k: samples[:, :3])
        assert vae.decode_tiled(below, **TILED).shape == (1, 15, 60, 104, 3)
    (line,) = not_split_lines(caplog)
    assert ("(wan21, VAE Decode (Tiled))" in line and "this decode is small and one Spark is as fast: it is 22.7 MP" in line
            and "splits from 24 MP on" in line), line
    # A driver with a GPU, and a route that says what it would split.
    vae.device = torch.device("cuda", 0)
    monkeypatch.setattr(vae_decode_env, "machine", lambda _device: {"gpu": "a GPU"})
    monkeypatch.setattr(vae_decode_route._Route, "run", lambda route, _stock: (route.family.name, route.ranks))
    with torch.inference_mode():
        assert vae.decode_tiled(enough, **TILED) == ("wan21", [1])
    assert len(not_split_lines(caplog)) == 1


def test_a_driver_vae_on_the_cpu_keeps_the_whole_decode(comfy, vae_file, vae_folder, wrappers, armed, monkeypatch, caplog):
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    # ComfyUI's own placement under --cpu here; --cpu-vae gives the same on a GPU driver.
    assert vae.device == comfy.sd.model_management.vae_device() == torch.device("cpu")
    family, _why = classify(vae)
    assert family is not None and family.name == "wan21"
    latent = torch.randn(1, 16, 3, 12, 12, generator=torch.Generator().manual_seed(7))
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    with torch.inference_mode():
        split = vae.decode_tiled(latent, **TILED)
        stock = comfy.sd.VAE.decode_tiled.__wrapped__(vae, latent, **TILED)
    assert same_bytes(split, stock)
    assert armed.seen == [], "no unit went to a Worker"
    lines = not_split_lines(caplog)
    assert len(lines) == 1 and "decodes this VAE on the CPU" in lines[0], lines
    # The same VAE on a GPU driver opens a route.
    vae.device = torch.device("cuda", 0)
    monkeypatch.setattr(vae_decode_env, "machine", lambda _device: {"gpu": "a GPU"})
    assert vae_decode_route._open(vae, latent, DECODE_TILED) is not None


def test_a_decode_environment_the_driver_cannot_read_ends_the_split_not_the_decode(comfy, vae_file, vae_folder,
                                                                                    armed, monkeypatch, caplog):
    """Torch's precision getter raises once code mixed its legacy and new TF32 settings. The record says why."""
    from dgx_monarch import vae_decode_telemetry

    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    vae.device = torch.device("cuda", 0)

    def mixed():
        raise RuntimeError("PyTorch is checking the matmul precision without a specific backend name, Current "
                           "status indicate that you have used mix of the legacy and new APIs to set the matmul "
                           "precision.")

    monkeypatch.setattr(torch, "get_float32_matmul_precision", mixed)
    stock = []
    wrapped = vae_decode_route._entry_wrapper(lambda self, samples, **kwargs: stock.append(samples) or "stock",
                                              DECODE_TILED)
    latent = torch.zeros(1, 16, 3, 12, 12)
    assert wrapped(vae, latent, **TILED) == "stock"
    assert len(stock) == 1 and stock[0] is latent
    assert armed.seen == []
    record = vae_decode_telemetry.last()
    assert record["reason"].startswith("torch cannot report one float32 precision")
    assert record["family"] == "wan21" and not record["split"]
    assert not [line for line in caplog.records if line.levelno >= logging.WARNING], caplog.text
    # A fault that nobody foresaw ends the split too, with a warning.
    monkeypatch.setattr(vae_decode_env, "describe", lambda *_args: {}["unforeseen"])
    assert wrapped(vae, latent, **TILED) == "stock"
    assert len(stock) == 2 and armed.seen == []
    assert vae_decode_telemetry.last()["reason"] == "planning the split failed (KeyError: 'unforeseen')"
    assert any("runs here" in line.getMessage() and line.levelno == logging.WARNING for line in caplog.records), caplog.text


def test_a_vae_with_quantized_layers_stays_on_the_driver(comfy, vae_file):
    """A layer ComfyUI's mixed-precision ops load from a comfy_quant entry marks the VAE."""
    import comfy.ops
    from comfy.ldm.wan.vae import WanVAE

    ops = comfy.ops.mixed_precision_ops(comfy.utils.detect_layer_quantization({"x.comfy_quant": 0}, ""),
                                        torch.float16)
    layer = ops.Linear(16, 8, bias=False)
    layer.load_state_dict({
        "weight": torch.randn(8, 16).to(torch.float8_e4m3fn), "weight_scale": torch.tensor(0.5),
        "comfy_quant": torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8),
    }, strict=False)
    plain = ops.Linear(16, 8, bias=False)
    plain.load_state_dict({"weight": torch.randn(8, 16)}, strict=False)

    def wan(extra):
        fsm = WanVAE(dim=8, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                     temperal_downsample=[False, True, True])
        fsm.extra = extra
        return SimpleNamespace(first_stage_model=fsm, latent_dim=3, handles_tiling=False,
                               upscale_index_formula=(4, 8, 8), not_video=False)

    assert classify(wan(plain))[0] is not None
    family, why = classify(wan(layer))
    assert family is None and "quantized layers" in why, why
    # A VAE that stays on the driver for a reason of its own keeps that reason: the quantized
    # Sol-H3-VAE decoder still names its whole-clip decode.
    import inspect

    if "noncausal_decoder" not in inspect.signature(comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.__init__).parameters:
        skip_or_fail(comfy.options, "MiniMaxH3VideoVAE(noncausal_decoder=...) (Sol-H3-VAE)",
                     since=H3_ADDITIONS_RELEASE)
    sol = comfy.ldm.minimax.vae.MiniMaxH3VideoVAE(encoder=False, decoder=False, noncausal_decoder=True)
    sol.extra = layer
    family, why = classify(SimpleNamespace(first_stage_model=sol, handles_tiling=True, latent_dim=3,
                                           not_video=False))
    assert family is None and "Sol-H3-VAE" in why, why


def test_a_quantized_stock_minimax_h3_decoder_stays_on_the_driver(comfy):
    """ComfyUI builds an int8 or fp8 MiniMax H3 video VAE's decoder with mixed-precision ops
    (comfy/sd.py) and loads each block linear the file marks with a comfy_quant entry as a
    quantized weight. A one-block stock decoder built that way, one block linear loaded from
    such an entry, declines on the H3 branch; the same decoder unquantized splits."""
    import comfy.ops
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    ops = comfy.ops.mixed_precision_ops(comfy.utils.detect_layer_quantization({"x.comfy_quant": 0}, ""),
                                        torch.float16)
    h3 = MiniMaxH3VideoVAE(operations=ops, num_layers=1, encoder=False, decoder=True)
    vae = SimpleNamespace(first_stage_model=h3, handles_tiling=True, latent_dim=3, not_video=False)
    family, why = classify(vae)
    assert family is not None and family.name == "minimax_h3", why
    linear = h3.decoder.transformer_blocks[0].attn.to_out
    shape = (linear.out_features, linear.in_features)
    missing, _unexpected = h3.load_state_dict({
        "decoder.transformer_blocks.0.attn.to_out.weight": torch.randn(shape).to(torch.float8_e4m3fn),
        "decoder.transformer_blocks.0.attn.to_out.weight_scale": torch.tensor(0.5),
        "decoder.transformer_blocks.0.attn.to_out.comfy_quant":
            torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8),
    }, strict=False)
    assert linear.quant_format == "float8_e4m3fn"
    assert "decoder.transformer_blocks.0.attn.to_out.weight" not in missing
    family, why = classify(vae)
    assert family is None and "quantized layers" in why, why


def test_the_decode_entries_take_the_latent_by_its_stock_name(comfy):
    """The split's entry wrapper reads the latent under ComfyUI's own parameter names."""
    import inspect

    assert list(inspect.signature(comfy.sd.VAE.decode).parameters)[:2] == ["self", "samples_in"]
    assert list(inspect.signature(comfy.sd.VAE.decode_tiled).parameters)[:2] == ["self", "samples"]
    assert DECODE == "decode" and DECODE_TILED == "decode_tiled"


@pytest.mark.parametrize("parameter", ["weight", "bias"])
@pytest.mark.parametrize("when", ["pending", "installed", "direct"])
def test_a_weight_transform_changes_a_real_decode_without_changing_the_weights(
        comfy, vae_file, vae_folder, parameter, when):
    from dgx_monarch.vae_decode_census import NoCensus, census
    from dgx_monarch.vae_decode_env import weight_fingerprint

    path = vae_folder / "video.safetensors"
    path.write_bytes(vae_file.read_bytes())
    vae = load_vae(path.name)
    model = vae.first_stage_model
    latent = torch.ones(1, 16, 1, 4, 4, dtype=vae.vae_dtype)
    source = vae_decode_remote.vae_source(vae)
    assert isinstance(source, dict)
    assert census(vae)

    calls = []

    def transform(value):
        calls.append(tuple(value.shape))
        return value + 1

    with torch.inference_mode():
        expected = model.decode(latent)
        if when == "direct":
            setattr(model.conv2, parameter + "_function", [transform])
        else:
            vae.patcher.add_weight_wrapper("conv2." + parameter, transform)
        if when != "pending":
            if when == "installed":
                vae.patcher.patch_model(device_to=torch.device("cpu"), lowvram_model_memory=0, load_weights=True)
            actual = model.decode(latent)
            assert calls and not same_bytes(expected, actual)
            assert weight_fingerprint(vae, str(path)).digest == source["weight_fingerprint"]
        else:
            assert not calls and not vae.patcher.patches
    with pytest.raises(NoCensus, match="transform"):
        census(vae)
    if when != "direct":
        reason = vae_decode_remote.vae_source(vae, digest=False)
        assert isinstance(reason, str) and "transform" in reason


def test_the_stock_tiled_loop_keeps_a_cast_wrapper_on_the_driver(
        comfy, vae_file, vae_folder, wrappers, monkeypatch):
    from dgx_monarch import vae_decode_telemetry

    (vae_folder / "video.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("video.safetensors")
    calls = []

    def offset(value):
        calls.append(1)
        return value + 0.25

    vae.patcher.add_weight_wrapper("decoder.head.2.bias", offset)
    latent = torch.ones(1, 16, 3, 12, 12)
    with torch.inference_mode():
        expected = vae.decode_tiled(latent, **TILED)
        assert calls
        calls.clear()
        monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
        monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
        monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _: [1])
        monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _: "cuda")
        monkeypatch.setattr(vae_decode_remote, "sender", lambda *_: pytest.fail("a patched VAE tried to split"))
        result = vae.decode_tiled(latent, **TILED)
    assert calls and same_bytes(result, expected)
    record = vae_decode_telemetry.last()
    assert not record["split"] and "transform" in record["reason"]


def test_the_code_census_is_the_same_however_comfy_built_and_loaded_the_vae(comfy, vae_file, vae_folder, wrappers):
    """A Worker builds its VAE with ``comfy.sd.VAE`` and places it with one ``patch_model`` call. A
    driver builds it through Load VAE, under DynamicVRAM with a patcher that answers ``is_dynamic()``
    True, and ComfyUI's loaders then set state on its modules: cast flags, lists of weight functions,
    a patcher and a patch id on the model. None of that is the VAE's code. Were the census to read
    any of it as a change, every split on a real driver would be declined, so each state here must
    give the census a bare build gives. A method replaced on a module still ends it."""
    import comfy.model_management as mm
    import comfy.model_patcher as model_patcher

    from dgx_monarch.vae_decode_census import NoCensus, census

    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())

    class Dynamic(model_patcher.ModelPatcher):
        """The real dynamic patcher reroutes to the stock one on CPU; this drives the same constructor path."""

        def is_dynamic(self):
            return True

    def worker_build(patcher_class=None):
        state = comfy.utils.load_torch_file(str(vae_file))
        stock = model_patcher.CoreModelPatcher
        if patcher_class is not None:
            model_patcher.CoreModelPatcher = patcher_class
        try:
            return comfy.sd.VAE(sd=state, dtype=torch.bfloat16)
        finally:
            model_patcher.CoreModelPatcher = stock

    bare = census(worker_build())
    cpu = torch.device("cpu")
    seen: set[str] = set()
    for build in (worker_build, lambda: worker_build(Dynamic), lambda: load_vae("wan_small.safetensors")):
        vae = build()
        patcher = vae.patcher
        assert census(vae) == bare
        for call in (
            lambda: patcher.patch_model(device_to=cpu, lowvram_model_memory=0, load_weights=True),  # noqa: B023
            lambda: patcher.unpatch_model(device_to=cpu),  # noqa: B023
            lambda: patcher.patch_model(device_to=cpu, lowvram_model_memory=1 << 20, load_weights=True),  # noqa: B023
            lambda: patcher.partially_unload(cpu, memory_to_free=1 << 30),  # noqa: B023
            lambda: patcher.partially_load(cpu, extra_memory=1 << 30),  # noqa: B023
            lambda: mm.load_models_gpu([patcher]),  # noqa: B023
        ):
            call()
            assert census(vae) == bare
            for module in vae.first_stage_model.modules():
                seen.update(vars(module))
    # The loaders did leave their state on the modules: the census held through it, not around it.
    assert {"comfy_cast_weights", "weight_function", "bias_function", "comfy_patched_weights"} <= seen

    vae = load_vae("wan_small.safetensors")
    vae.first_stage_model.decoder.forward = lambda *args, **kwargs: None
    with pytest.raises(NoCensus, match=r"first_stage_model\.decoder holds a forward of its own in front of"):
        census(vae)


def test_this_packages_shims_on_either_side_leave_the_census_of_a_real_vae_as_it_was(
        comfy, vae_file, vae_folder, wrappers, monkeypatch):
    """A Worker's process puts its own functions over ComfyUI's where the VAE's code reaches them (the
    unified-memory free-memory reading, the load timer, the local shard size, the cast-time patch, the
    fp8 operations log), and a driver's process puts its corrected free-memory reading there. Each
    keeps the function it stands in for, so the census reads ComfyUI's own on both sides: a Worker
    with them agrees with a driver without them, and the other way round."""
    import comfy.model_management as mm
    import comfy.model_patcher as model_patcher
    import comfy.ops as comfy_ops

    from dgx_monarch import driver_uma_memory, fp8_compute
    from dgx_monarch.actor import comfy_bridge, comfy_shard_size, lora_cast_time
    from dgx_monarch.vae_decode_census import NoCensus, census, differences, unwrapped

    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    bare = census(vae)
    stock = {name: getattr(mm, name) for name in ("get_free_memory", "load_models_gpu")}
    assert "global comfy.model_management.get_free_memory" in bare  # the VAE's code reaches the reading
    for owner, name in ((mm, "get_free_memory"), (mm, "load_models_gpu"), (mm, "module_size"),
                        (comfy_ops, "pick_operations"), (model_patcher.ModelPatcher, "patch_weight_to_device"),
                        (model_patcher.ModelPatcher, "load"), (model_patcher.ModelPatcher, "partially_unload")):
        monkeypatch.setattr(owner, name, getattr(owner, name))  # each put back after the test
    # A GB10's GPU is an integrated device; on this CPU path the reading would not install itself.
    with monkeypatch.context() as install:
        install.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(is_integrated=1))
        comfy_bridge._patch_uma_free_memory(2)
        with pytest.raises(NoCensus, match="a function from outside ComfyUI and torch"):
            census(vae)  # this test's own reading of the device
    comfy_bridge._instrument_gpu_load()
    assert comfy_shard_size.install() and lora_cast_time.install() and fp8_compute.install("this actor")
    assert getattr(mm.get_free_memory, "_dgxm_uma", False) and getattr(mm.load_models_gpu, "_dgxm_timed", False)
    # Both Worker shims read as ComfyUI's own function, wherever a VAE's code reaches them.
    assert all(unwrapped(getattr(mm, name)) is function for name, function in stock.items())
    assert differences(bare, census(vae)) == []
    stock_reading = mm.get_free_memory.__wrapped__
    mm.get_free_memory = driver_uma_memory.corrected_reading(stock_reading, lambda _device: 1 << 36, mm.get_torch_device)
    assert differences(bare, census(vae)) == []
    # The same mark on a function that is not this package's makes it no shim: it is a function from outside.
    stray = lambda dev=None, torch_free_too=False: 0  # noqa: E731
    stray._dgxm_uma = True
    mm.get_free_memory = stray
    with pytest.raises(NoCensus, match="a function from outside ComfyUI and torch"):
        census(vae)


def _new_layer(monkeypatch, comfy_ops, scale: float) -> type:
    """A layer class as ComfyUI would define it inside ``comfy.ops.disable_weight_init``."""
    return comfys_own(monkeypatch, comfy_ops, (
        "class disable_weight_init:\n"
        "    class AddedNorm(torch.nn.RMSNorm, CastWeightBiasOp):\n"
        "        def forward(self, input):\n"
        f"            return super().forward(input) * {scale}\n"))["disable_weight_init"].AddedNorm


def test_a_layer_class_comfyui_adds_is_compared_and_does_not_end_the_split(
        comfy, vae_file, vae_folder, monkeypatch):
    """ComfyUI adds layer classes to its operations between releases. No decoder has to use one for the
    census to meet it, so a new class must not end the split. Its code still counts: two machines whose
    copies of it differ do not agree. A class with a torch base the census does not know is refused as before."""
    import comfy.ops as comfy_ops

    from dgx_monarch.vae_decode_census import census, differences

    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    label = "class comfy.ops.disable_weight_init.AddedNorm"
    assert label not in census(vae)
    readings = []
    for scale in (1.0, 1.0, 2.0):  # one ComfyUI on two machines, then a changed one
        monkeypatch.setattr(comfy_ops.disable_weight_init, "AddedNorm", _new_layer(monkeypatch, comfy_ops, scale), raising=False)
        readings.append(census(vae))
    assert label in readings[0]
    assert differences(readings[0], readings[1]) == []
    assert label in differences(readings[0], readings[2])


def _census_spy(monkeypatch):
    """Count the driver's census takes; the census itself stays the real one."""
    from dgx_monarch import vae_decode_census

    real, taken = vae_decode_census.for_driver, []

    def for_driver(vae, say):
        answer = real(vae, say)
        taken.append(answer)
        return answer

    monkeypatch.setattr(vae_decode_census, "for_driver", for_driver)
    return taken


def test_a_real_vae_file_splits_through_the_installed_wrapper_with_the_census_on_both_sides(
        comfy, vae_file, vae_folder, wrappers, monkeypatch, caplog):
    """The whole driver path, not a route built by hand: Load VAE's object goes through the installed
    ``VAE.decode_tiled`` wrapper, ``_open`` classifies it and takes the census, every unit carries it,
    and the rank runs the actor's real ``run()``, which builds its own VAE from the file, takes its
    own census and echoes it. A census that declined a stock VAE would show here as no split."""
    from dgx_monarch import vae_decode_telemetry
    from dgx_monarch.actor import vae_decode
    from dgx_monarch.vae_decode_census import census, digest

    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    latent = torch.randn(1, 16, 3, 12, 12, generator=torch.Generator().manual_seed(11))
    with torch.inference_mode():
        stock = vae.decode_tiled(latent, **TILED)  # nothing armed yet: ComfyUI's own decode

    worker = SimpleNamespace(rank=1, world=2, _setup_key=("topology",), _active_worker_args={}, uma_reserve_gb=0.0)
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 64 << 30)  # no host reading in a test
    # A Worker changes a function of its ComfyUI while it decodes, in a process of its own. Here the driver would see it.
    monkeypatch.setattr(vae_decode, "_one_formula", lambda _mm: nullcontext())
    sent, replies = [], []

    class _WorkerRanks(_Ranks):
        def sender(self, handle, token, base, inputs):
            def send(rank, index):
                request = with_input({**base, **vae_decode_remote.address(handle, rank, base["context"]),
                                      "unit": index}, inputs[index])
                sent.append(request.get("census"))

                def run():
                    reply = vae_decode.run(worker, request)
                    replies.append(reply)
                    return reply
                return self.pool.submit(run)
            return send

    simulated = _WorkerRanks(compute=None)
    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    # This process decodes on the CPU, which alone keeps a decode here; stand in for a GPU driver.
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    taken = _census_spy(monkeypatch)
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    try:
        with torch.inference_mode():
            split = vae.decode_tiled(latent, **TILED)
    finally:
        simulated.pool.shutdown(wait=True)
        vae_decode.drop_resident(worker)
    assert same_bytes(split, stock)
    record = vae_decode_telemetry.last()
    assert record["split"] is True and sum(record["remote"].values()) >= 1 and not record["failures"], record
    assert not_split_lines(caplog) == []
    code = census(vae)
    assert len(taken) == 1 and taken[0] == (code, "")
    assert sent and all(entry == code for entry in sent)
    assert all(reply["ok"] and reply["census"] == digest(code) for reply in replies), replies


def _own(module, fn):
    """``fn`` as ``module`` would define it: a function from outside ComfyUI and torch ends the split."""
    return types.FunctionType(fn.__code__, vars(module), fn.__name__, fn.__defaults__, fn.__closure__)


def _own_copy(module):
    """``module`` run again from its file into a module object of its own, as another process holds it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(module.__name__, module.__file__)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return copy


@pytest.mark.usefixtures("stand_ins")
def test_a_helper_of_the_vaes_module_rebound_on_the_driver_alone_keeps_every_unit_on_the_driver(
        comfy, vae_file, vae_folder, wrappers, monkeypatch, caplog):
    """The driver alone holds a changed ``comfy.ldm.wan.vae.torch_cat_if_needed``, a helper the Wan
    VAE's code calls by name; no class changes. The rank builds its VAE from its own copy of that
    module, as a Worker process with the stock file holds it, and runs the actor's real ``run()``. It declines and names the helper, so every unit is the driver's, with the change in
    it, byte for byte; the driver says why once and asks no rank again for that VAE."""
    import comfy.ldm.wan.vae as wan_vae

    from dgx_monarch import vae_decode_telemetry
    from dgx_monarch.actor import vae_decode
    from vae_decode_witness import driver_example

    stock = wan_vae.torch_cat_if_needed

    def torch_cat_if_needed(xl, dim):
        out = stock(xl, dim)
        return None if out is None else out * (1.0 + 2.0 ** -8)

    torch_cat_if_needed = _own(wan_vae, torch_cat_if_needed)
    worker_module = _own_copy(wan_vae)
    assert worker_module.torch_cat_if_needed is stock and worker_module.WanVAE is not wan_vae.WanVAE
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    latent = torch.randn(1, 16, 3, 12, 12, generator=torch.Generator().manual_seed(11))
    with torch.inference_mode():
        unchanged = vae.decode_tiled(latent, **TILED)
        monkeypatch.setattr(wan_vae, "torch_cat_if_needed", torch_cat_if_needed)
        driver_only = vae.decode_tiled(latent, **TILED)  # nothing armed yet: the driver's own decode
    assert not same_bytes(driver_only, unchanged)  # the helper is on the path a unit runs

    worker = SimpleNamespace(rank=1, world=2, _setup_key=("topology",), _active_worker_args={}, uma_reserve_gb=0.0)
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 64 << 30)  # no host reading in a test
    # A Worker changes a function of its ComfyUI while it decodes, in a process of its own. Here the driver would see it.
    monkeypatch.setattr(vae_decode, "_one_formula", lambda _mm: nullcontext())
    replies = []
    package = sys.modules["comfy.ldm.wan"]
    swap_lock = threading.Lock()

    class _OtherProcess(_Ranks):
        def sender(self, handle, token, base, inputs):
            def send(rank, index):
                request = with_input({**base, **vae_decode_remote.address(handle, rank, base["context"]),
                                      "unit": index}, inputs[index])

                def run():
                    # The driver's own units run code whose names were bound when it built its VAE;
                    # only a build reads the module through the package, as the rank's load does.
                    with swap_lock:
                        held = package.vae
                        held_mod = sys.modules.get("comfy.ldm.wan.vae")
                        package.vae = worker_module
                        sys.modules["comfy.ldm.wan.vae"] = worker_module
                        try:
                            reply = vae_decode.run(worker, request)
                        finally:
                            package.vae = held
                            if held_mod is not None:
                                sys.modules["comfy.ldm.wan.vae"] = held_mod
                            else:
                                sys.modules.pop("comfy.ldm.wan.vae", None)
                    replies.append(reply)
                    return reply
                return self.pool.submit(run)
            return send

    simulated = _OtherProcess(compute=None)
    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    try:
        # First prove the real gate preserves the changed bytes without contacting a peer.
        with monkeypatch.context() as check, torch.inference_mode():
            check.setattr(vae_decode_remote, "sender", lambda *_: pytest.fail("altered Wan helper dispatched"))
            assert same_bytes(vae.decode_tiled(latent, **TILED), driver_only)
            record = vae_decode_telemetry.last()
            assert not record["split"] and not replies and "unreviewed" in record["reason"]

        # Then isolate the legacy peer mismatch and its memo under the same changed helper.
        witness = driver_example(monkeypatch, vae, simulated, comfy.tiled, wan_vae.WanVAE.decode,
                                 caller=comfy.decode_tiled_3d)

        def review(driver, kind, loop, operation, *, route=None):
            assert wan_vae.torch_cat_if_needed is torch_cat_if_needed and worker_module.torch_cat_if_needed is stock
            assert worker.rank == 1 and worker.world == 2
            witness(driver, kind, loop, operation, route=route)

        monkeypatch.setattr(vae_decode_route, "review_driver", review)
        with torch.inference_mode():
            first = vae.decode_tiled(latent, **TILED)
            asked = len(replies)
            again = [vae.decode_tiled(latent, **TILED) for _decode in range(2)]
    finally:
        simulated.pool.shutdown(wait=True)
        vae_decode.drop_resident(worker)
    assert same_bytes(first, driver_only) and all(same_bytes(out, driver_only) for out in again)
    assert replies and all(not reply["ok"] for reply in replies), replies
    assert all("global comfy.ldm.wan.vae.torch_cat_if_needed" in reply["reason"] for reply in replies), replies
    assert len(replies) == asked  # after the decline, no unit left the driver
    assert vae_decode_telemetry.last()["split"] is False
    off = [record.getMessage() for record in caplog.records
           if record.levelno == logging.WARNING and "is off for this VAE" in record.getMessage()]
    assert len(off) == 1 and "global comfy.ldm.wan.vae.torch_cat_if_needed" in off[0], off


def _h3_pixels(self, z):
    """Stands in for the ViT decoder on the class, as both hosts would hold it: an instance's own
    ``_decode_pixels`` is a patch to the census, and it keeps such a decode on the driver."""
    mixed = torch.stack([z[:, c] * 0.75 + z[:, c + 3] * 0.25 for c in range(3)], dim=1)
    return mixed.repeat_interleave(4, dim=2).repeat_interleave(16, dim=3).repeat_interleave(16, dim=4)


def _real_h3(comfy):
    fsm = comfy.minimax.MiniMaxH3VideoVAE(encoder=False, decoder=False, tile_size=64, tile_overlap_min=16)
    fsm.decoder = torch.nn.Module()
    fsm.decoder.out_channels = 3  # what decode_output_shape reads off the real ViT decoder
    return fsm


def _h3_entry(self, samples_in):
    return self.first_stage_model.decode(samples_in)


@pytest.fixture
def h3_mesh(comfy, monkeypatch):
    """An armed mesh with one remote rank for a MiniMax H3 VAE object held outside ``comfy.sd.VAE``."""
    monkeypatch.setattr(comfy.minimax.MiniMaxH3VideoVAE, "_decode_pixels", _own(comfy.minimax, _h3_pixels))
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    source = {"folder": "vae", "name": "h3.safetensors", "signature": "s", "metadata": None, "dtype": "torch.float32"}
    monkeypatch.setattr(vae_decode_remote, "vae_source", lambda _vae, **_kwargs: dict(source))
    # The VAE object has no file here: tests/test_vae_weight_fingerprint.py holds the digest.
    monkeypatch.setattr(vae_decode_remote, "weighed_source", lambda _vae: {**source, "weight_fingerprint": "w"})


@pytest.fixture
def reviewed_h3_chunk(monkeypatch):
    """Supply the one fake decoder used in the chunk replay protocol test."""
    from dgx_monarch.vae_decode_families import H3_CHUNK

    def install(driver, worker, pixels):
        model = driver.first_stage_model
        owner = type(model)

        def review(vae, kind, loop, function, *, route=None):
            assert vae is driver and kind == H3_CHUNK
            assert type(worker.first_stage_model) is owner and owner._decode_pixels is pixels
            assert loop is owner.decode_temporal and function is owner._adaptive_decode

        monkeypatch.setattr(vae_decode_route, "review_driver", review)
    return install


@pytest.mark.usefixtures("stand_ins")
def test_matching_unreviewed_h3_pixels_stay_local(comfy, h3_mesh, monkeypatch):
    from dgx_monarch import vae_decode_telemetry
    from dgx_monarch.vae_decode_census import census

    # The spatial loop sizes a group from the memory available to it.
    management = comfy.minimax.comfy.model_management
    monkeypatch.setattr(management, "get_free_memory", _own(management, lambda device: 256 << 20))
    fsm, rank_fsm = _real_h3(comfy), _real_h3(comfy)
    vae = SimpleNamespace(first_stage_model=fsm, handles_tiling=True, latent_dim=3, not_video=False)
    peer = SimpleNamespace(first_stage_model=rank_fsm, handles_tiling=True, latent_dim=3, not_video=False)
    assert type(fsm)._decode_pixels.__code__ is type(rank_fsm)._decode_pixels.__code__ is _h3_pixels.__code__
    assert census(vae) == census(peer)
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *_: pytest.fail("unreviewed H3 decoder dispatched"))
    z = torch.randn(1, 24, 12, 6, 7, generator=torch.Generator().manual_seed(12))
    routed = vae_decode_route._entry_wrapper(_h3_entry, DECODE)
    with torch.inference_mode():
        expected = fsm.decode(z)
        result = routed(vae, z)
    assert same_bytes(result, expected)
    record = vae_decode_telemetry.last()
    assert not record["split"] and not record["remote"] and not record["failures"]
    assert "unreviewed" in record["reason"] and "driver" in record["reason"]
    assert not {"decode_temporal", "_adaptive_decode"} & set(vars(fsm))


@pytest.mark.usefixtures("stand_ins")
def test_the_real_h3_class_splits_through_the_entry_wrapper_with_the_census_on_both_sides(
        comfy, h3_mesh, monkeypatch, caplog, reviewed_h3_chunk):
    """The real ``MiniMaxH3VideoVAE`` class through ``_open``: ``classify`` admits it, the census is taken
    on the driver's object and on the rank's own, and the chunks split. Only the ViT decoder is a
    stand-in, set on the class."""
    from dgx_monarch import vae_decode_telemetry
    from dgx_monarch.actor import vae_decode
    from dgx_monarch.vae_decode_census import census, digest
    from dgx_monarch.vae_decode_env import Decline

    fsm, rank_fsm = _real_h3(comfy), _real_h3(comfy)
    vae, rank_vae = (SimpleNamespace(first_stage_model=model, handles_tiling=True, latent_dim=3, not_video=False,
                                     device=None) for model in (fsm, rank_fsm))
    z = torch.randn(1, 24, 12, 6, 7, generator=torch.Generator().manual_seed(12))
    with torch.inference_mode():
        stock = fsm.decode(z)
    sent, replies = [], []

    def sender(handle, token, base, inputs):
        def send(rank, unit):
            request = with_input({**base, "unit": unit}, inputs[unit])
            sent.append(request.get("census"))
            reply = {"schema": 4, "unit": unit, "host": "sibling",
                     **vae_decode_remote.address(handle, rank, base["context"])}
            try:
                vae_decode._same_code(request, rank_vae, reply)
                reply.update(ok=True, output=rank_fsm._adaptive_decode(request["input"]))
            except Decline as decline:
                reply.update(ok=False, reason=str(decline))
            replies.append(reply)
            return reply
        return send

    monkeypatch.setattr(vae_decode_remote, "sender", sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", lambda handle: lambda reply, _timeout_s: reply)
    # Give the rank time to claim its chunk without changing a closure
    # between the driver's census and the one the rank takes.
    pixels = type(fsm)._decode_pixels

    def held(self, z):
        import time

        time.sleep(0.4)
        return pixels(self, z)

    held = _own(comfy.minimax, held)
    taken = _census_spy(monkeypatch)
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    assert census(vae) == census(rank_vae)
    routed = vae_decode_route._entry_wrapper(_h3_entry, DECODE)
    tiles_counted(monkeypatch)  # tests/test_vae_decode_h3_tiles.py holds the count
    # The hold goes on the class too, so both sides hold it and the census agrees.
    monkeypatch.setattr(comfy.minimax.MiniMaxH3VideoVAE, "_decode_pixels", held)
    reviewed_h3_chunk(vae, rank_vae, held)
    with torch.inference_mode():
        split = routed(vae, z)
    assert same_bytes(split, stock)
    record = vae_decode_telemetry.last()
    assert record["split"] is True and sum(record["remote"].values()) >= 1 and not record["failures"], record
    assert not_split_lines(caplog) == []
    assert len(taken) == 1 and taken[0][1] == "" and sent and all(entry == taken[0][0] for entry in sent)
    assert all(reply["ok"] and reply["census"] == digest(taken[0][0]) for reply in replies), replies
    assert not {"decode_temporal", "_adaptive_decode", "_finalize_pixels"} & set(vars(fsm))  # the split took its stand-ins off


class _Plus(torch.nn.Module):
    """A module another extension might hold under a method's name: the stock method, plus 0.25."""

    def __init__(self, fsm, name):
        super().__init__()
        self._stock = getattr(type(fsm), name).__get__(fsm)

    def forward(self, *args, **kwargs):
        return self._stock(*args, **kwargs) + 0.25


def _as_function(fsm, name):
    stock = getattr(type(fsm), name)
    return lambda *args, **kwargs: stock(fsm, *args, **kwargs) + 0.25


def _as_bound_method(fsm, name):
    import types

    stock = getattr(type(fsm), name)
    return types.MethodType(lambda self, *args, **kwargs: stock(self, *args, **kwargs) + 0.25, fsm)


@pytest.mark.parametrize("name", ["decode_temporal", "_adaptive_decode", "_finalize_pixels"])
@pytest.mark.parametrize("form,store", [(_as_function, "__dict__"), (_as_bound_method, "__dict__"),
                                        (_Plus, "_modules")],
                         ids=["a plain function", "a bound method", "a callable module"])
def test_an_h3_override_in_any_form_decodes_here_raises_nothing_and_stays(comfy, h3_mesh, monkeypatch, caplog,
                                                                         name, form, store):
    """Another extension's own method on the real H3 object, one that the split stands in for, held
    each way torch allows. A function or a bound method lands in the instance ``__dict__``. A module
    lands in the module's child store, which ``__dict__`` does not show: Python then still calls the
    class's method, so it changes nothing, but the split could no longer set its own stand-in under
    that name, and torch raised. Each form keeps the decode here, byte for byte the object's own."""
    fsm = _real_h3(comfy)
    patch = form(fsm, name)
    setattr(fsm, name, patch)
    assert name in getattr(fsm, store) and (store == "__dict__") == (name in vars(fsm))
    vae = SimpleNamespace(first_stage_model=fsm, handles_tiling=True, latent_dim=3, not_video=False)
    z = torch.randn(1, 24, 12, 6, 7, generator=torch.Generator().manual_seed(13))
    with torch.inference_mode():
        expected = fsm.decode(z)
        if store == "__dict__":  # the override shows in the picture; a child module of that name does not
            assert not same_bytes(expected, _real_h3(comfy).decode(z))
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *_args: pytest.fail("a unit left this driver"))
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    with torch.inference_mode():
        routed = vae_decode_route._entry_wrapper(_h3_entry, DECODE)(vae, z)
    assert same_bytes(routed, expected)
    assert getattr(fsm, store)[name] is patch
    lines = not_split_lines(caplog)
    assert len(lines) == 1 and f"another extension replaced {name}" in lines[0], lines
    assert classify(vae)[0] is None
