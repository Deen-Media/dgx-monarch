"""Real ComfyUI: a decode splits under the dynamic loader where both sides use the same weights and operations.

The driver's VAE is held by ComfyUI's own ``ModelPatcherDynamic``. Only the
native memory below it is a stand-in (vae_dynamic_loader_helpers.py). The
Worker's copy is built and placed as on a Worker, by the classic loader.

Only a GPU run can show that the real address range gives the same bytes under
memory pressure, that the pages stay in place while a layer runs, and that
cuDNN and cuBLAS pick the same routine for a weight at an address in it.
Skipped where ComfyUI is not importable.
"""
from __future__ import annotations

import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_remote, vae_decode_route, vae_decode_telemetry
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_env import Decline, weight_fingerprint
from dgx_monarch.vae_decode_loader import dynamic_loader, handed
from dgx_monarch.vae_decode_protocol import with_input
from test_vae_decode_coverage import _model
from test_vae_decode_driver_side import TILED, load_vae
from test_vae_decode_driver_side import vae_file as vae_file
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_split_comfy import _handle, _Ranks, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from vae_dynamic_loader_helpers import DEVICE, dynamic_patcher, dynamic_vram, native

FAMILIES = ("minimax_h3", "wan21", "wan22", "hunyuan_video", "hunyuan_video15", "ltx", "ltx_na")


@pytest.mark.parametrize("dynamic", [False, True])
def test_a_minimax_h3_vae_as_comfyui_builds_it_splits(comfy, vae_folder, wrappers, rank, monkeypatch, dynamic):
    """ComfyUI's price function for this decode holds the VAE itself, and its encoder keeps a list of block counts."""
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    from safetensors.torch import save_file

    native(monkeypatch)
    model, channels = MiniMaxH3VideoVAE(encoder_kept_blocks=set(), num_layers=1), 24
    generator = torch.Generator().manual_seed(7)
    save_file({key: torch.randn(value.shape, generator=generator) * 0.02 for key, value in model.state_dict().items()},
              str(vae_folder / "h3_small.safetensors"))
    with dynamic_vram() if dynamic else nullcontext():
        vae = load_vae("h3_small.safetensors")
    assert vae.patcher.is_dynamic() is dynamic
    latent = torch.randn(1, channels, 3 * model.tokens_chunk_size + 2, 4, 4, generator=generator)
    with torch.inference_mode():
        expected = comfy.sd.VAE.decode.__wrapped__(vae, latent)
        for _decode in range(2):
            image = vae.decode(latent)
            record = vae_decode_telemetry.last()
            assert record["split"] and record["family"] == "minimax_h3" and not record["failures"], record
            assert same_bytes(image, expected)


@pytest.fixture
def driver(comfy, vae_file, vae_folder, monkeypatch):
    """The VAE that Load VAE makes under DynamicVRAM, from a float32 file."""
    native(monkeypatch)
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    with dynamic_vram():
        vae = load_vae("wan_small.safetensors")
    assert type(vae.patcher) is comfy.sd.comfy.model_patcher.ModelPatcherDynamic
    return vae


def _prepare(vae):
    vae.patcher.load(DEVICE)
    return vae


class _RealWorker(_Ranks):
    """A rank that runs the actor's own decode with its own copy of the file."""

    def __init__(self):
        super().__init__(compute=None)
        self.worker = SimpleNamespace(rank=1, world=2, _setup_key=("topology",), _active_worker_args={},
                                      uma_reserve_gb=0.0)
        self.gpu = threading.Lock()

    def sender(self, handle, token, base, inputs):
        def send(rank, index):
            request = with_input({**base, **vae_decode_remote.address(handle, rank, base["context"]),
                                  "unit": index}, inputs[index])

            def run():
                with self.gpu:
                    return vae_decode.run(self.worker, request)
            return self.pool.submit(run)
        return send


@pytest.fixture
def rank(monkeypatch):
    simulated = _RealWorker()
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    monkeypatch.setattr(vae_decode_remote, "sender", simulated.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", simulated.waiter)
    yield simulated
    simulated.pool.shutdown(wait=True)
    vae_decode.drop_resident(simulated.worker)


def test_a_decode_splits_under_the_dynamic_loader_with_the_drivers_own_bytes(comfy, driver, wrappers, rank):
    latent = torch.randn(1, 16, 3, 12, 12, generator=torch.Generator().manual_seed(3))
    whole = comfy.sd.VAE.decode_tiled.__wrapped__
    with torch.inference_mode():
        expected = whole(driver, latent, **TILED)
        for _decode in range(2):
            image = driver.decode_tiled(latent, **TILED)
            record = vae_decode_telemetry.last()
            assert record["split"] and not record["failures"], record
            assert same_bytes(image, expected)
    assert rank.worker._vae_resident.vae.patcher.is_dynamic() is False


def test_the_census_is_the_workers_before_and_after_the_loader_prepared_the_model(comfy, driver, vae_file):
    worker = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_file)), dtype=driver.vae_dtype)
    bare = census(worker)
    assert census(driver) == bare
    _prepare(driver)
    layer = driver.first_stage_model.conv2
    assert driver.patcher.backup and driver.first_stage_model.dynamic_vbars
    assert any("_v" in vars(module) for module in driver.first_stage_model.modules()) and layer.comfy_cast_weights
    assert census(driver) == bare
    with torch.inference_mode():
        driver.first_stage_model.decode(torch.zeros(1, 16, 1, 4, 4, dtype=driver.vae_dtype))
    assert census(driver) == bare


# Moving or copying a tensor. The two loaders place a weight differently, and what reaches an operation is compared.
_MOVES = ("to", "_to_copy", "detach", "clone", "copy_", "empty", "alias", "lift_fresh", "contiguous")


class _Operations(torch.utils._python_dispatch.TorchDispatchMode):
    """Every torch operation with each operand's dtype, shape, strides and bytes."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if not any(f"aten.{move}." in name for move in _MOVES):
            operands = []
            # ComfyUI gives baddbmm an uninitialised first operand with beta 0, which leaves it unread.
            unread = "aten.baddbmm." in name and (kwargs or {}).get("beta") == 0
            for value in torch.utils._pytree.tree_leaves((args[1:] if unread else args, kwargs or {})):
                if isinstance(value, torch.Tensor):
                    flat = value.detach().flatten().clone(memory_format=torch.contiguous_format)
                    data = flat.view(torch.uint8).numpy().tobytes()
                    operands.append((value.dtype, tuple(value.shape), value.stride(), hash(data)))
                elif isinstance(value, torch.Generator):
                    operands.append(value.get_state().numpy().tobytes())
                else:
                    operands.append(str(value))
            self.seen.append((name, operands))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_each_familys_decoder_runs_the_same_operations_on_the_same_bytes(comfy, monkeypatch, family, dtype):
    """Built and placed as ``comfy.sd.VAE`` does it: float32 file weights, the VAE's dtype, one loader each."""
    import comfy.model_management as management
    from comfy.model_patcher import ModelPatcher

    native(monkeypatch)
    generator = torch.Generator().manual_seed(11)
    state, traces, images = None, [], []
    for loader in (ModelPatcher, dynamic_patcher):
        model, channels = _model(family)
        if state is None:
            state = {key: torch.randn(value.shape, generator=generator) * 0.05 if value.is_floating_point()
                     else value.clone() for key, value in model.state_dict().items()}
        model = model.eval().to(dtype)
        management.archive_model_dtypes(model)
        patcher = loader(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        model.current_patcher = patcher
        model.load_state_dict({key: value.clone() for key, value in state.items()}, strict=False,
                              assign=patcher.is_dynamic())
        if patcher.is_dynamic():
            patcher.load(DEVICE)
            assert any("_v" in vars(module) for module in model.modules())
        else:
            model.to(dtype)
            patcher.patch_model(device_to=torch.device("cpu"), lowvram_model_memory=0, load_weights=True)
        decode = model._adaptive_decode if family == "minimax_h3" else model.decode
        frames = model.tokens_chunk_size if family == "minimax_h3" else 2
        latent = torch.randn(1, channels, frames, 4, 4, generator=torch.Generator().manual_seed(5)).to(dtype)
        with torch.inference_mode(), _Operations() as trace:
            images.append(decode(latent))
        traces.append(trace.seen)
    assert len(traces[0]) > 20 and same_bytes(*images)
    assert [name for name, _ in traces[0]] == [name for name, _ in traces[1]]
    assert traces[0] == traces[1]


@pytest.fixture
def on_device(comfy, monkeypatch):
    """Send ComfyUI's cast down its GPU branch, through the address range and its signatures."""
    import comfy.model_management as management

    monkeypatch.setattr(management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(management, "DISABLE_PINNED_MEMORY", True)
    return management


def test_the_drivers_digest_reads_what_the_layers_are_handed(comfy, driver, on_device, vae_file):
    worker = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_file)), dtype=driver.vae_dtype)
    expected = weight_fingerprint(worker, str(vae_file)).digest
    with pytest.raises(Decline, match="has not prepared"):
        weight_fingerprint(driver, str(vae_file))
    _prepare(driver)
    vbar = driver.first_stage_model.dynamic_vbars[DEVICE]
    assert weight_fingerprint(driver, str(vae_file)).digest == expected
    assert vbar.copies and not vbar.pinned and not getattr(on_device, "PENDING_VBAR_CASTS", ())
    assert not any("_prefetch" in vars(module) for module in driver.first_stage_model.modules())
    assert weight_fingerprint(driver, str(vae_file)).digest == expected  # from the copies that stayed
    vbar.evict()
    assert weight_fingerprint(driver, str(vae_file)).digest == expected  # copied again
    _generation, copy = next(iter(vbar.copies.values()))
    copy[0] ^= 1  # a copy on the device that is no longer the file's weight
    assert weight_fingerprint(driver, str(vae_file)).digest != expected


def _patch(vae):
    vae.patcher.add_patches({"conv2.weight": (torch.ones(1),)})


def _writable(vae):
    vae.first_stage_model.comfy_writable = True


def _writable_pins(vae):
    vae.first_stage_model.dynamic_pins[DEVICE]["writable"] = True


def _subclass(vae):
    cls = type(vae.patcher)
    vae.patcher.__class__ = type("Other", (cls,), {})


def _transform(vae):
    vae.first_stage_model.conv2.weight_function = [lambda weight: weight + 1]


def _in_flight(vae):
    vae.first_stage_model.conv2._prefetch = {"signature": b"1", "resident": False}


def _foreign_range(vae):
    layer = next(module for module in vae.first_stage_model.modules() if "_v" in vars(module))
    layer._v = (object(), *layer._v[1:])


def _foreign_pins(vae):
    vae.first_stage_model.conv2._pin_state = {}


def _lowvram(vae):
    vae.first_stage_model.conv2.weight_lowvram_function = lambda weight: weight


def _object_patch(vae):
    vae.patcher.object_patches["conv2.forward"] = lambda x: x


def _hook(vae):
    vae.patcher.current_hooks = object()


@pytest.mark.parametrize("change", [_patch, _writable, _writable_pins, _subclass, _transform, _in_flight,
                                    _foreign_range, _foreign_pins, _lowvram, _object_patch, _hook])
def test_the_split_ends_when_the_dynamic_loader_could_change_a_weight(driver, wrappers, rank, change):
    latent = torch.randn(1, 16, 3, 12, 12)
    with torch.inference_mode():
        driver.decode_tiled(latent, **TILED)
        assert vae_decode_telemetry.last()["split"]
        change(driver)
        with pytest.raises(NoCensus):
            _reviewed(driver)


def _reviewed(vae):
    from dgx_monarch.vae_decode_stock import _review_transfers

    census(vae)
    _review_transfers(vae, vae.first_stage_model, lazy=True)


@pytest.mark.parametrize("change", [_writable, _writable_pins])
def test_a_loader_that_may_write_to_the_weights_is_refused_by_that_reason(driver, change):
    _prepare(driver)
    assert dynamic_loader(driver.patcher)
    change(driver)
    with pytest.raises(NoCensus, match="may write to this VAE's weights"):
        dynamic_loader(driver.patcher)


def test_a_worker_never_decodes_with_the_dynamic_loader(driver):
    from dgx_monarch.vae_decode_stock import _review_transfers

    _prepare(driver)
    _review_transfers(driver, driver.first_stage_model, lazy=True)
    with pytest.raises(NoCensus):
        _review_transfers(driver, driver.first_stage_model, lazy=False)


def test_an_entry_in_another_dtype_than_the_vaes_ends_the_split(driver, vae_file):
    _prepare(driver)
    assert handed(driver) and dynamic_loader(driver.patcher)
    layer = next(module for module in driver.first_stage_model.modules() if "_v" in vars(module))
    layer.weight_comfy_model_dtype = torch.float64
    with pytest.raises(Decline, match="a Worker as"):
        weight_fingerprint(driver, str(vae_file))
