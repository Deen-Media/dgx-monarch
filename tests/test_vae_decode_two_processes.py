"""Real ComfyUI: a decode inside a running prompt splits with a Worker in another process.

The driver's side runs as a node of ComfyUI's own executor, with DynamicVRAM
on and in the default cache mode. The Worker is a second process that the
pack's own start sets up. Both hold settings that the other one lacks, and
none of them changes a pixel (``vae_decode_process.py``).

Real are ComfyUI's Load VAE node, its executor and its loaders, the split
with its checks, and the Worker's whole endpoint. These are stand-ins: both
sides compute on the CPU, comfy_aimdo's native library and its file mapping
are small Python classes, a pipe takes the place of Monarch and its mesh, and
the Worker's memory reading always finds room. The models are small ones with
random weights. Their files have the dtypes of the published files and lack
what those lack (``vae_published_files.json``). So these tests say nothing
about a GPU's kernels, a real address range or a real size. Skipped where
ComfyUI is not importable.
"""
from __future__ import annotations

import inspect
import logging
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import CellType, FunctionType

import pytest
import torch

from comfy_version_helpers import PENDING_CASTS_RELEASE, skip_or_fail
from dgx_monarch import vae_decode_remote, vae_decode_route, vae_decode_telemetry
from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_compare import differences
from dgx_monarch.vae_decode_env import mismatches
from dgx_monarch.vae_decode_families import megapixels
from dgx_monarch.vae_decode_process import _as_in_file, _own_release, process_state
from dgx_monarch.vae_decode_protocol import with_input
from dgx_monarch.vae_decode_reads import loaded_root
from dgx_monarch.vae_decode_schedule import UnitBoard
from test_vae_decode_coverage import _model
from test_vae_decode_driver_side import TILED, load_vae
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_dynamic_loader import FAMILIES
from test_vae_decode_split_comfy import _handle, _Ranks, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from vae_decode_witness import comfys_file_holds, comfys_own
from vae_two_process_helpers import (
    VAE_FLAGS,
    WorkerProcess,
    as_served,
    family_vae,
    gpu_defaults,
    in_prompt,
    look,
    missing,
    model_for_load_vae,
    save_family,
    save_for_load_vae,
    small_sizes,
)


@pytest.fixture(scope="module")
def worker(comfy):
    process = WorkerProcess(comfy.comfy_dir)
    yield process
    process.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_a_driver_inside_a_prompt_has_the_workers_census(comfy, worker, monkeypatch, tmp_path, family):
    path = tmp_path / "small.safetensors"
    save_family(family, path)
    theirs, their_environment = worker.ask("look", family, str(path))
    as_served(monkeypatch)
    mine, my_environment = in_prompt(lambda: look(family, path))
    assert differences(mine, theirs) == []
    assert mismatches(my_environment, their_environment) == []


@pytest.fixture
def ranks(worker, vae_folder, monkeypatch):
    """The split's transport, with every unit of rank 1 decoded in the Worker's process."""

    class Remote(_Ranks):
        def sender(self, handle, token, base, inputs):
            def send(rank, index):
                request = with_input({**base, **vae_decode_remote.address(handle, rank, base["context"]),
                                      "unit": index}, inputs[index])
                return self.pool.submit(worker.ask, "decode", request)
            return send

    remote = Remote(compute=None)
    worker.ask("folder", str(vae_folder))
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    monkeypatch.setattr(vae_decode_remote, "sender", remote.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", remote.waiter)
    yield remote
    remote.pool.shutdown(wait=True)


def _decode_of(vae, family, channels):
    """The entry, a latent and the options of a small decode that splits."""
    generator = torch.Generator().manual_seed(3)
    if family == "minimax_h3":
        frames = 3 * vae.first_stage_model.tokens_chunk_size + 2
        return "decode", torch.randn(1, channels, frames, 4, 4, generator=generator), {}
    # Four very small tiles: a CPU takes long for a convolution in half precision.
    return "decode_tiled", torch.randn(1, channels, 3, 2, 3, generator=generator), {**TILED, "tile_x": 2, "tile_y": 2, "overlap": 1}


def _splits(comfy, vae, entry, latent, options, decodes=2):
    """Decode on one host, then split; the second time finds what the first one left behind."""
    expected = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
    assert expected.isfinite().all() and expected.std() > 0
    # The size that decides whether a decode splits is the size of the picture that ComfyUI returns.
    assert megapixels(vae, latent) == expected.shape[:-1].numel() / 1e6
    for _decode in range(decodes):
        image = getattr(vae, entry)(latent, **options)
        record = vae_decode_telemetry.last()
        assert record["split"] and record["remote"] and not record["failures"], record
        assert same_bytes(image, expected)


def _late_layers(vae):
    """The layers that ComfyUI built without weights, by name. They keep the file's weights and record no dtype."""
    return {name: layer for name, layer in vae.first_stage_model.named_modules()
            if vars(layer).get("weight_comfy_model_dtype", "unset") is None}


@contextmanager
def _casts(layers):
    """Note the dtypes ComfyUI casts each of these layers to while the block runs."""
    import comfy.ops

    stock, names, seen = comfy.ops.cast_bias_weight, {id(layer): name for name, layer in layers.items()}, {}

    def cast(layer, *args, **kwargs):
        out = stock(layer, *args, **kwargs)
        if id(layer) in names:
            seen.setdefault(names[id(layer)], set()).update(part.dtype for part in out[:2] if part is not None)
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(comfy.ops, "cast_bias_weight", cast)
        yield seen


def _matrix():
    """Every family at every VAE dtype under both loaders. The CI job with a ComfyUI takes the cases without the mark."""
    for family in FAMILIES:
        for dynamic in (True, False):
            for flag in VAE_FLAGS:
                in_ci = dynamic and (flag in ("default", "--bf16-vae") or (
                    flag == "--fp32-vae" and family in ("hunyuan_video15", "minimax_h3")))
                yield pytest.param(family, dynamic, flag, marks=() if in_ci else pytest.mark.beyond_ci,
                                   id=f"{family}, {'dynamic' if dynamic else 'classic'} loader, {flag}")


@pytest.mark.parametrize("family, dynamic, flag", _matrix())
def test_a_decode_inside_a_prompt_splits_with_the_drivers_bytes(
        comfy, vae_folder, wrappers, ranks, monkeypatch, family, dynamic, flag):
    """Every family at every VAE dtype, from ComfyUI's Load VAE node and a file like the published one."""
    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch, dynamic, flag)

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        # LTX's decoder with neighborhood attention turns the dynamic loader off by itself.
        assert vae.patcher.is_dynamic() is (dynamic and family != "ltx_na")
        entry, latent, options = _decode_of(vae, family, channels)
        late = _late_layers(vae) if vae.patcher.is_dynamic() else {}
        if late:
            # The digest takes these weights in the VAE's dtype, which is right only while ComfyUI casts all of them to it.
            # One small tile is enough to reach every layer.
            tile = latent if entry == "decode" else latent[:, :, :2, :2, :2]
            with _casts(late) as seen, torch.inference_mode():
                comfy.sd.VAE.decode.__wrapped__(vae, tile)
            # HunyuanVideo 1.5's are the layers its file lacks, and no decoder calls them.
            used = set() if family == "hunyuan_video15" else {name for name in late if name.startswith("decoder.")}
            assert seen == {name: {vae.vae_dtype} for name in used}
            assert used or family != "minimax_h3"
        _splits(comfy, vae, entry, latent, options, decodes=2 if flag == "default" else 1)

    in_prompt(node)


@pytest.mark.parametrize("change", ["a hook on a layer", "a variable of NVIDIA's libraries"])
@pytest.mark.parametrize("family", ["wan21", "minimax_h3"])
def test_a_driver_that_changes_while_a_worker_decodes_decodes_every_unit_again(
        comfy, vae_folder, wrappers, ranks, monkeypatch, family, change):
    """The Worker's unit is from before the change, so this driver returns what it alone gives after it."""
    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch)
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    take, changed, held = UnitBoard.take, threading.Event(), {}

    def make_the_change():
        if change == "a hook on a layer":
            model = held["vae"].first_stage_model
            layer = next(part for part in model.decoder.modules() if type(part).__module__.startswith("comfy.ops"))
            monkeypatch.setitem(layer._forward_hooks, 77, lambda _layer, _args, out: out * 1.5)
        else:
            monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")

    def sender(handle, token, base, inputs):
        send = ranks.sender(handle, token, base, inputs)

        def one(rank, unit):
            future = send(rank, unit)
            if not base.get("piece") and not changed.is_set():
                assert future.result()["ok"], future.result()
                make_the_change()
                changed.set()
            return future
        return one

    def after_the_first_answer(board, unit, **options):
        assert changed.wait(timeout=120)
        return take(board, unit, **options)

    monkeypatch.setattr(vae_decode_remote, "sender", sender)
    monkeypatch.setattr(UnitBoard, "take", after_the_first_answer)

    def node():
        with small_sizes(), gpu_defaults():
            held["vae"] = vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, family, channels)
        image, record = getattr(vae, entry)(latent, **options), vae_decode_telemetry.last()
        return image, record, getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)

    image, record, alone = in_prompt(node)
    assert changed.is_set() and same_bytes(image, alone)
    assert not record["split"] and not any(record["remote"].values()) and record["local"] == record["units"], record
    assert "this driver's decoder changed while the decode ran" in record["failures"][0], record


@pytest.mark.parametrize("family", FAMILIES)
def test_the_small_files_lack_what_the_published_files_lack(comfy, family):
    """ComfyUI builds these with any content, and no decoder of the family reads them."""
    absent = missing(family, _model(family)[0]) | missing(family, model_for_load_vae(family)[0])
    assert absent == ({name for name in absent if ".temb_proj." in name} if family == "hunyuan_video15" else set())
    assert bool(absent) is (family == "hunyuan_video15")


@contextmanager
def _tensor_method(name):
    """A node's function over a tensor method that only library functions call here."""
    stock = getattr(torch.Tensor, name)

    def after(*args, **kwargs):
        return torch.mul(stock(*args, **kwargs), 1.01)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, name, after)
        yield


def _autocast():
    return torch.autocast("cpu", dtype=torch.bfloat16)


ON_THE_DRIVER = {"Tensor.clamp_min": ("wan21", lambda: _tensor_method("clamp_min")),
                 "Tensor.permute": ("ltx", lambda: _tensor_method("permute")),
                 **{f"autocast, {family}": (family, _autocast) for family in FAMILIES}}


@pytest.mark.parametrize("change", ON_THE_DRIVER)
def test_a_change_on_the_driver_alone_leaves_the_picture_to_the_driver(
        comfy, vae_folder, wrappers, ranks, monkeypatch, change):
    """Each of these changes the numbers of a decode, so a Worker's units would not fit the driver's."""
    family, put = ON_THE_DRIVER[change]
    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch)

    def node():
        with small_sizes():
            vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, family, channels)
        decode = getattr(comfy.sd.VAE, entry).__wrapped__
        plain = decode(vae, latent, **options)
        with put():
            return plain, decode(vae, latent, **options), getattr(vae, entry)(latent, **options)

    plain, stock, image = in_prompt(node)
    record = vae_decode_telemetry.last()
    assert not same_bytes(plain, stock), "the change does nothing here, so this case shows nothing"
    assert not record["split"] and same_bytes(image, stock), record


def _torchs_attention(vae):
    """Give the decoder ComfyUI's functions around torch's attention, which it picks by itself only on a GPU."""
    from comfy.ldm.modules import attention
    from comfy.ldm.modules.diffusionmodules.model import pytorch_attention

    home = sys.modules[type(vae.first_stage_model).__module__]
    if hasattr(home, "optimized_attention"):
        return [(home, attention.attention_pytorch)]
    return [(layer, pytorch_attention) for layer in vae.first_stage_model.decoder.modules()
            if hasattr(layer, "optimized_attention")]


@pytest.mark.parametrize("family", ["wan21", "minimax_h3"])
def test_a_worker_decodes_with_the_attention_kernels_that_the_driver_lets_torch_use(
        comfy, vae_folder, wrappers, ranks, monkeypatch, family):
    """A custom node can turn one of them off for its process, and the next one rounds differently."""
    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch)

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        for owner, function in _torchs_attention(vae):
            monkeypatch.setattr(owner, "optimized_attention", function)
        entry, latent, options = _decode_of(vae, family, channels)
        decode = getattr(comfy.sd.VAE, entry).__wrapped__
        plain = decode(vae, latent, **options)
        torch.backends.cuda.enable_flash_sdp(False)
        try:
            assert not same_bytes(plain, decode(vae, latent, **options)), "this case shows nothing"
            _splits(comfy, vae, entry, latent, options, decodes=1)
        finally:
            torch.backends.cuda.enable_flash_sdp(True)

    in_prompt(node)


@pytest.mark.parametrize("option", ["high_ram", "force_non_blocking"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_start_option_that_only_moves_memory_leaves_the_split_alone(
        comfy, vae_folder, wrappers, ranks, monkeypatch, family, option):
    import comfy.cli_args

    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch)
    monkeypatch.setattr(comfy.cli_args.args, option, True)

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        _splits(comfy, vae, *_decode_of(vae, family, channels), decodes=1)

    in_prompt(node)


@pytest.mark.parametrize("family, option", [("wan21", "deterministic"), ("minimax_h3", "gpu_only"), ("ltx", "gpu_only")])
def test_a_driver_with_another_start_option_decodes_alone_and_the_line_names_the_option(
        comfy, vae_folder, wrappers, ranks, monkeypatch, family, option):
    import comfy.cli_args

    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch)
    monkeypatch.setattr(comfy.cli_args.args, option, True)

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, family, channels)
        return getattr(vae, entry)(latent, **options), getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)

    image, stock = in_prompt(node)
    record = vae_decode_telemetry.last()
    assert not record["split"] and same_bytes(image, stock)
    named = f"ComfyUI's start option --{option.replace('_', '-')} is not the same on both hosts"
    assert named in record["failures"][0], record
    assert "custom node" not in record["failures"][0]


def test_a_variable_that_nvidias_libraries_read_on_the_driver_alone_keeps_the_decode_here(
        comfy, vae_folder, wrappers, ranks, monkeypatch):
    """By NVIDIA's documentation this one turns TF32 off in its libraries. No Worker is started with it."""
    channels = save_for_load_vae("wan21", vae_folder / "small.safetensors")
    as_served(monkeypatch)
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, "wan21", channels)
        return getattr(vae, entry)(latent, **options), getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)

    image, stock = in_prompt(node)
    record = vae_decode_telemetry.last()
    assert not record["split"] and same_bytes(image, stock)
    assert "variables 'none' differs from the driver's 'NVIDIA_TF32_OVERRIDE=0'" in record["failures"][0], record


def _rearrange(vae, part="decoder"):
    """What a node that sets ``channels_last`` leaves behind, or for ``encoder`` ComfyUI's own encode with MiniMax H3."""
    model = vae.first_stage_model
    for layer in (model.encoder if part == "encoder" else model).modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d)):
            layer.to(memory_format=torch.channels_last if isinstance(layer, torch.nn.Conv2d) else torch.channels_last_3d)


_WORKERS = pytest.MonkeyPatch()  # for changes in the Worker's process, which imports this module to make them


def rearrange_each_load(part):
    """In the Worker's process: every VAE it loads has rearranged weights from now on."""
    from dgx_monarch import vae_decode_env

    digest = vae_decode_env.weight_fingerprint

    def rearranged(vae, *args, **kwargs):
        _rearrange(vae, part)
        return digest(vae, *args, **kwargs)

    _WORKERS.setattr(vae_decode_env, "weight_fingerprint", rearranged)


def undo_changes():
    _WORKERS.undo()


@pytest.mark.parametrize("family, dynamic", [*((family, True) for family in FAMILIES), ("minimax_h3", False)])
def test_weights_in_another_order_of_memory_leave_the_picture_to_the_driver(
        comfy, vae_folder, wrappers, ranks, monkeypatch, family, dynamic):
    """A custom node can leave channels_last weights behind.

    The only convolution that a MiniMax H3 decode runs is 1x1x1. The dynamic
    loader hands its weight over in the file's order again, so that split is
    exact.
    """
    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch, dynamic=dynamic)

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, family, channels)
        getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        _rearrange(vae)
        stock = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        image = getattr(vae, entry)(latent, **options)
        record = vae_decode_telemetry.last()
        assert same_bytes(image, stock), record
        if family == "minimax_h3" and dynamic:
            assert record["split"] and record["remote"], record
            return
        assert not record["split"], record
        assert "lies in memory in another order than the file has it" in record["reason"], record

    in_prompt(node)


@pytest.mark.parametrize("family", ["wan21", "ltx", "minimax_h3"])
def test_a_worker_with_weights_in_another_order_of_memory_declines(
        comfy, vae_folder, wrappers, worker, ranks, monkeypatch, family):
    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch)

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, family, channels)
        stock = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        image = getattr(vae, entry)(latent, **options)
        record = vae_decode_telemetry.last()
        assert not record["split"] and same_bytes(image, stock), record
        assert "lies in memory in another order than the file has it" in record["failures"][0], record

    worker.ask("drop")
    worker.ask("call", rearrange_each_load, "decoder")
    try:
        in_prompt(node)
    finally:
        worker.ask("call", undo_changes)
        worker.ask("drop")


@pytest.mark.parametrize("side", ["driver", "worker"])
def test_an_encode_that_rearranges_minimax_h3s_encoder_does_not_end_the_split(
        comfy, vae_folder, wrappers, worker, ranks, monkeypatch, side):
    """On a GPU ComfyUI leaves the encoder's convolutions in that order after the first encode. No decode runs them."""
    channels = save_for_load_vae("minimax_h3", vae_folder / "small.safetensors")
    as_served(monkeypatch)

    def ran(*_args):
        raise AssertionError("a decode ran the encoder")

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, "minimax_h3", channels)
        hooks = [layer.register_forward_pre_hook(ran) for layer in vae.first_stage_model.encoder.modules()]
        getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        for hook in hooks:
            hook.remove()
        if side == "driver":
            _rearrange(vae, "encoder")
            assert any(not weight.is_contiguous() for weight in vae.first_stage_model.encoder.parameters())
        _splits(comfy, vae, entry, latent, options)

    worker.ask("drop")
    if side == "worker":
        worker.ask("call", rearrange_each_load, "encoder")
    try:
        in_prompt(node)
    finally:
        worker.ask("call", undo_changes)
        worker.ask("drop")


# All functions of the class that get a unit's latent or pixels: the name of it there, and a pattern and its replacement
# after which the function no longer reads a device or the free memory, where other checks would meet it.
H3_FUNCTIONS = {
    "decode_temporal": ("z", "", ""), "_adaptive_decode": ("z", "", ""), "_decode_pixels": ("z", "", ""),
    "tiled_decode": ("z", r"torch\.empty\((.*), dtype=tile\.dtype, device=tile\.device\)", r"tile.new_empty((\1))"),
    "_decode_tile_row": ("z_row", r"comfy\.model_management\.get_free_memory\(z_row\.device\)", "1 << 40"),
    "blend": ("a", r"torch\.arange\(blend_extent, device=b\.device, dtype=b\.dtype\)", "b.new_tensor(range(blend_extent))"),
    "_finalize_pixels": ("part", r"\.to\(device=part\.device, dtype=torch\.float32\)", ".to(part)"),
}


def _another_release(monkeypatch, name, change):
    """Rebuild a function of ComfyUI's MiniMax H3 VAE from its own text, with ``change`` made to the body.

    It gets the line it has in ComfyUI's file, where the review reads what it
    should be. The import comes first there too, because CPython encodes a
    call on an imported module in its own way.
    """
    from comfy.ldm.minimax import vae as minimax

    fn = vars(minimax.MiniMaxH3VideoVAE)[name]
    head, body = inspect.getsource(fn).split("\n", 1)
    above = "import math, torch, comfy\n" + "\n" * (fn.__code__.co_firstlineno - 3)
    made = comfys_own(monkeypatch, minimax, f"{above}class MiniMaxH3VideoVAE:\n{head}\n{change(body)}")
    rebuilt = vars(made["MiniMaxH3VideoVAE"])[name]
    assert rebuilt.__code__.co_firstlineno == fn.__code__.co_firstlineno
    monkeypatch.setattr(minimax.MiniMaxH3VideoVAE, name, rebuilt)


@pytest.mark.parametrize("weights", ["as they were", "changed in between"])
def test_minimax_h3_splits_again_in_tiles_after_the_memory_ran_out(comfy, vae_folder, wrappers, ranks, monkeypatch, weights):
    """The Worker loads the VAE from its file, so it must not decode when the driver's weights are no longer that file's."""
    from dgx_monarch.vae_decode_plan import H3Replay

    channels = save_for_load_vae("minimax_h3", vae_folder / "small.safetensors")
    as_served(monkeypatch)
    replay, decoding, before = H3Replay.__call__, [], []

    def full(*_args, **_kwargs):
        raise torch.OutOfMemoryError("no room")

    def full_in_the_last_chunk(self, *args, **kwargs):
        if not before and self._next == len(self._plan) - 1:
            before.append(sum(self._board.stats.remote.values()))
            full()
        return replay(self, *args, **kwargs)

    def as_comfyui_says_it(said):
        if "Ran out of memory" in said.getMessage() and weights == "changed in between":
            weight = next(decoding[-1].first_stage_model.decoder.parameters())
            weight.data = weight.data * 1.5
        return True

    def node():
        with small_sizes(), gpu_defaults():
            vae, alone = load_vae("small.safetensors"), load_vae("small.safetensors")
        _, latent, _ = _decode_of(vae, "minimax_h3", channels)
        model = alone.first_stage_model
        monkeypatch.setattr(logging.getLogger(), "filters", [as_comfyui_says_it])
        decoding.append(alone)
        model.decode_temporal = lambda *args, **kwargs: (vars(model).pop("decode_temporal"), full())
        expected = comfy.sd.VAE.decode.__wrapped__(alone, latent)
        decoding.append(vae)
        monkeypatch.setattr(H3Replay, "__call__", full_in_the_last_chunk)
        assert same_bytes(vae.decode(latent), expected)
        record = vae_decode_telemetry.last()
        assert before, record
        again = record["remote"].get("1", 0) - before[0]
        if weights == "as they were":
            assert again > 0 and not record["failures"] and not record["reason"], record
        else:
            assert again == 0 and "weights that differ from the driver's VAE" in record["failures"][0], record

    in_prompt(node)


def test_the_h3_functions_rebuilt_as_they_are_still_split(comfy, vae_folder, wrappers, ranks, monkeypatch):
    """So the next test refuses what it changes and not how it changes it."""
    channels = save_for_load_vae("minimax_h3", vae_folder / "small.safetensors")
    as_served(monkeypatch)
    for name in H3_FUNCTIONS:
        _another_release(monkeypatch, name, lambda body: body)

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        _splits(comfy, vae, *_decode_of(vae, "minimax_h3", channels), decodes=1)

    in_prompt(node)


@pytest.mark.parametrize("name", H3_FUNCTIONS)
def test_a_later_h3_whose_decode_uses_the_encoder_stays_on_the_driver(
        comfy, vae_folder, wrappers, ranks, monkeypatch, name):
    """The order check leaves the encoder's weights out, so a decode that uses them must not split until these
    functions are reviewed again."""
    value, pattern, instead = H3_FUNCTIONS[name]

    def with_the_encoder(body):
        assert not pattern or re.search(pattern, body)
        body = re.sub(pattern, instead, body) if pattern else body
        return f"        {value} = {value} + self.encoder.conv_in.weight.mean()\n{body}"

    channels = save_for_load_vae("minimax_h3", vae_folder / "small.safetensors")
    as_served(monkeypatch)
    _another_release(monkeypatch, name, with_the_encoder)

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, "minimax_h3", channels)
        stock = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        image = getattr(vae, entry)(latent, **options)
        record = vae_decode_telemetry.last()
        assert not record["split"] and not record["remote"] and same_bytes(image, stock), record
        said = rf"unreviewed (definition for comfy\.ldm\.minimax\.vae\.MiniMaxH3VideoVAE\.)?{name}\b"
        assert re.search(said, record["reason"]), record

    in_prompt(node)


@pytest.fixture
def served(comfy, monkeypatch, tmp_path):
    """A small Wan 2.1 VAE of a driver as ComfyUI serves it, with its census."""
    path = tmp_path / "small.safetensors"
    save_family("wan21", path)
    as_served(monkeypatch)
    with torch.inference_mode():
        vae = family_vae("wan21", path)
        yield vae, census(vae)


def _same_text_elsewhere(fn, monkeypatch):
    """Rebind a ComfyUI function to a copy that does one more thing and reads the same names."""
    module = __import__("sys").modules[fn.__module__]
    code = fn.__code__.replace(co_consts=(*fn.__code__.co_consts, "changed"))
    comfys_file_holds(monkeypatch, fn.__module__, code)
    monkeypatch.setattr(module, fn.__name__, type(fn)(code, fn.__globals__, fn.__name__, fn.__defaults__))


@pytest.mark.parametrize("name, value, entry", [
    ("aimdo_enabled", 1, "data comfy.memory_management.aimdo_enabled"),
    ("RAM_CACHE_HEADROOM", 1.5, "data comfy.memory_management.RAM_CACHE_HEADROOM"),
    ("NUM_STREAMS", "2", "data comfy.model_management.NUM_STREAMS"),
    ("STREAMS", ["stream"], "table comfy.model_management.STREAMS"),
])
def test_a_value_that_comfyui_never_sets_is_compared(served, monkeypatch, name, value, entry):
    import comfy.memory_management as memory
    import comfy.model_management as management

    vae, before = served
    assert entry not in before
    monkeypatch.setattr(memory if hasattr(memory, name) else management, name, value)
    assert entry in census(vae)


@pytest.mark.parametrize("reader, entry", [
    ("mark_mmap_dirty", "table comfy.model_management.DIRTY_MMAPS"),
    ("ensure_pin_registerable", "data comfy.model_management.MAX_PINNED_MEMORY"),
    ("sync_all_offload_streams", "data comfy.model_management.NUM_STREAMS"),
])
def test_a_changed_reader_has_its_values_compared(served, monkeypatch, reader, entry):
    import comfy.model_management as management

    vae, before = served
    management.STREAMS.clear()  # a stream has no text, so a table of them would refuse before the comparison
    _same_text_elsewhere(getattr(management, reader), monkeypatch)
    assert entry not in before
    try:
        assert entry in census(vae)
    except NoCensus:
        pass  # refused before the comparison


def test_a_reviewed_function_has_only_its_own_values_left_out(comfy):
    """``get_cast_buffer`` is reviewed for the cast buffers. The number of streams is not its to read."""
    import comfy.model_management as management

    entry = ("comfy.model_management", "NUM_STREAMS", 2, vars(management))
    assert process_state(management.get_offload_stream, *entry)
    assert not process_state(management.get_cast_buffer, *entry)


def _release(monkeypatch, change):
    import comfy.memory_management as memory
    from comfy_execution import caching

    cache = caching.RAMPressureCache(caching.CacheKeySetInputSignature)
    callback = cache.ram_release
    if change == "function":
        def callback(target, free_active=False):
            return 0
    elif change == "subclass":
        callback = type("Cache", (caching.RAMPressureCache,), {})(caching.CacheKeySetInputSignature).ram_release
    elif change == "method":
        monkeypatch.setattr(caching.RAMPressureCache, "ram_release", lambda self, target, free_active=False: 0)
        callback = cache.ram_release
    elif change in ("code", "closure"):  # the right name in the right module
        fn = vars(caching.RAMPressureCache)["ram_release"]
        code = fn.__code__.replace(**({"co_consts": (*fn.__code__.co_consts, "changed")} if change == "code"
                                      else {"co_freevars": ("held",)}))
        cells = None if change == "code" else (CellType(1),)
        monkeypatch.setattr(caching.RAMPressureCache, "ram_release",
                            FunctionType(code, fn.__globals__, fn.__name__, fn.__defaults__, cells))
        callback = cache.ram_release
    elif change == "helper":
        monkeypatch.setattr(caching, "all_outputs_dynamic", lambda outputs: False)
    elif change == "memory reading":
        monkeypatch.setattr(caching, "virtual_memory_available", lambda: 1 << 40)
    monkeypatch.setattr(memory, "extra_ram_release_callback", callback)
    return callback


def test_comfyuis_own_release_of_cached_outputs_is_left_out(served, monkeypatch):
    vae, before = served
    assert _own_release(_release(monkeypatch, None))
    assert census(vae) == before


@pytest.mark.parametrize("change", ["function", "subclass", "method", "code", "closure", "helper", "memory reading"])
def test_a_release_that_is_not_comfyuis_own_is_never_left_out(served, monkeypatch, change):
    vae, before = served
    assert not _own_release(_release(monkeypatch, change))
    try:
        assert differences(census(vae), before)
    except NoCensus:
        pass


def test_a_function_that_holds_a_variable_of_its_class_is_not_followed(comfy):
    """``super()`` reads the class from a closure, and what it reaches there is by no name that the check follows."""
    from comfy_execution import caching

    fn = vars(caching.RAMPressureCache)["set_local"]
    assert fn.__code__.co_freevars == ("__class__",)
    assert not _as_in_file(fn, "RAMPressureCache.set_local", Path(loaded_root()))


def test_a_cast_in_flight_is_compared(served):
    import comfy.model_management as management

    if not hasattr(management, "PENDING_VBAR_CASTS"):
        skip_or_fail(management, "comfy.model_management.PENDING_VBAR_CASTS", PENDING_CASTS_RELEASE)
    vae, before = served
    management.PENDING_VBAR_CASTS[1] = (2, 3)
    try:
        assert differences(census(vae), before)
    finally:
        management.PENDING_VBAR_CASTS.clear()


@pytest.fixture
def lazy(comfy, monkeypatch, tmp_path):
    """A decoder ComfyUI built without weights, one of its Linears that has a bias, and its census."""
    path = tmp_path / "small.safetensors"
    save_family("minimax_h3", path)
    as_served(monkeypatch)
    with torch.inference_mode():
        vae = family_vae("minimax_h3", path)
        layers = [layer for layer in vae.first_stage_model.modules() if "comfy_need_lazy_init_bias" in vars(layer)]
        yield vae, next(layer for layer in layers if layer.bias is not None), census(vae)


def test_a_bias_that_was_never_filled_ends_the_split(lazy):
    vae, layer, _before = lazy
    layer.bias = None
    with pytest.raises(NoCensus, match="comfy_need_lazy_init_bias"):
        census(vae)
        _transfers(vae)


def test_a_plain_bias_that_is_not_none_ends_the_split(lazy):
    vae, layer, before = lazy
    del layer._parameters["bias"]
    vars(layer)["bias"] = 0.0
    try:
        assert differences(census(vae), before)
    except NoCensus:
        pass


def _transfers(vae):
    from dgx_monarch.vae_decode_stock import _review_transfers

    _review_transfers(vae, vae.first_stage_model, lazy=True)
