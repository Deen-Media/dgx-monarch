"""A unit reaches a Worker in the memory order that the driver's own decode gives it.

torch picks a convolution's kernel by the order its input has in memory, and
two kernels can round differently. ComfyUI's upscale of a video latent leaves the
frames outside the channels, its bislerp the channels innermost, and any node can
permute a latent.
"""
from __future__ import annotations

import pickle
import threading
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_piece, vae_decode_protocol, vae_decode_remote
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_env import Decline
from dgx_monarch.vae_decode_families import H3_CHUNK, MULTIDIM
from dgx_monarch.vae_decode_plan import PlanError, h3_units, multidim_inputs, multidim_plan
from real_comfy_helpers import real_comfy
from test_vae_decode_route import (
    _Chunked,
    _handle,
    _route_for,
    _row_loop,
    _same_bytes,
    _Sends,
    _slow_once,
    _tile_arguments,
)
from test_vae_decode_worker import _request, _worker
from vae_decode_wire_helpers import evidence


@pytest.fixture(scope="module")
def utils():
    with real_comfy("vae-unit-order", "comfy.utils") as (_ops, module):
        yield module


def _noise(*shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(6))


def _order(latent):
    """The axes from the coarsest to the finest in memory; an axis of one value has no place."""
    axes = [axis for axis in range(latent.ndim) if latent.shape[axis] > 1]
    return sorted(axes, key=lambda axis: -latent.stride(axis))


def _kernel(latent):
    """The memory format that torch's cuDNN convolution takes for this input."""
    weight = torch.empty((8, latent.shape[1], *[3] * (latent.ndim - 2)), dtype=latent.dtype)
    return torch._C._conv_determine_backend_memory_format(latent, weight, torch._C._ConvBackend.Cudnn)


LATENTS = {
    "plain": lambda utils: _noise(1, 16, 5, 48, 48),
    "plain, a picture": lambda utils: _noise(1, 16, 48, 48),
    "bislerp": lambda utils: utils.common_upscale(_noise(1, 16, 5, 12, 12), 48, 48, "bislerp", "disabled"),
    "bislerp, two pictures": lambda utils: utils.common_upscale(_noise(2, 16, 12, 12), 48, 48, "bislerp", "disabled"),
    "bilinear": lambda utils: utils.common_upscale(_noise(1, 16, 5, 12, 12), 48, 48, "bilinear", "disabled"),
    "bislerp, a batch": lambda utils: utils.common_upscale(_noise(2, 16, 5, 12, 12), 48, 48, "bislerp", "disabled"),
    "height and width exchanged": lambda utils: _noise(1, 16, 5, 48, 48).transpose(-1, -2),
    "frames innermost": lambda utils: _noise(1, 16, 48, 48, 5).permute(0, 1, 4, 2, 3),
    "cut from a larger latent": lambda utils: _noise(1, 16, 9, 64, 60)[:, :, 2:7, 8:56, 6:54],
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("name", LATENTS)
def test_a_tile_goes_out_in_the_order_of_the_drivers_own_copy(utils, name, dtype):
    latent = LATENTS[name](utils)
    dims = latent.ndim - 2
    loop = {"tile": (5, 32, 32)[-dims:], "overlap": (1, 8, 8)[-dims:], "upscale_amount": (1, 1, 1)[-dims:],
            "out_channels": 16, "downscale": False, "index_formulas": None}
    plan = multidim_plan(utils.tiled_scale_multidim, latent, **loop)
    sent = multidim_inputs(latent, plan, dtype)
    mine = []

    def stock(tile):  # VAE.decode_tiled_3d: decode(a.to(self.vae_dtype).to(self.device)); meta stands for the GPU
        mine.append((tile.to(dtype).to("meta"), tile.to(dtype)))
        return tile

    utils.tiled_scale_multidim(latent, stock, output_device="cpu", **loop)
    assert len(plan) == len(mine) > 1
    for unit, (on_device, values) in enumerate(mine):
        assert sent[unit].stride() == on_device.stride() and torch.equal(sent[unit], values)
        assert _kernel(sent[unit]) == _kernel(on_device)
        assert sent[unit].untyped_storage().nbytes() == sent[unit].numel() * sent[unit].element_size()
    assert (_order(sent[0]) == list(range(latent.shape[0] == 1, latent.ndim))) is (name.startswith(("plain", "cut")))


@pytest.mark.parametrize("frames", [23, 22])  # without and with ComfyUI's own padding of the last chunk
@pytest.mark.parametrize("name", ["plain", "bislerp", "height and width exchanged"])
def test_an_h3_chunk_goes_out_in_the_order_of_the_drivers_own_window(utils, name, frames):
    small = _noise(1, 24, frames, 6, 6)
    z = {"plain": lambda: _noise(1, 24, frames, 12, 12),
         "bislerp": lambda: utils.common_upscale(small, 12, 12, "bislerp", "disabled"),
         "height and width exchanged": lambda: _noise(1, 24, frames, 12, 12).transpose(-1, -2)}[name]()
    seen = []

    class Watched(_Chunked):
        def _adaptive_decode(self, window, frames=slice(None)):
            seen.append(window)
            return super()._adaptive_decode(window)

    windows, sent = h3_units(_Chunked(), z)
    Watched().decode_temporal(z)
    assert len(windows) == len(seen) > 1
    for unit, window in enumerate(seen):
        assert windows[unit].stride() == window.stride() and torch.equal(sent[unit], window)
        assert sent[unit].stride() == window.to("meta").stride() and _order(sent[unit]) == _order(window)
        assert _kernel(sent[unit]) == _kernel(window)


def test_a_latent_whose_values_share_memory_is_not_split():
    for shared in (_noise(1, 4, 64).expand(3, 4, 64), _noise(1, 4, 1).expand(1, 4, 64),
                   _noise(1, 70).as_strided((1, 4, 64), (1, 2, 1))):
        with pytest.raises(PlanError, match="share memory"):
            multidim_plan(_row_loop, shared, tile=(8,), overlap=0, upscale_amount=1, out_channels=3,
                          downscale=False, index_formulas=None)
    with pytest.raises(PlanError, match="share memory"):
        h3_units(_Chunked(), _noise(1, 24, 1, 4, 4).expand(1, 24, 23, 4, 4))


def _by_order(x):
    """A decode whose rounding hangs on its input's memory order, as a GPU's convolution can."""
    return x[:, :3].to(torch.float32) + sum(place * axis for place, axis in enumerate(_order(x)))


def test_a_split_tiled_decode_of_a_permuted_latent_keeps_the_unsplit_bytes(monkeypatch):
    from vae_decode_witness import driver_example

    samples = _noise(2, 64, 4).transpose(1, 2)
    decode = lambda tile: _by_order(tile.to(torch.bfloat16))  # noqa: E731 - the stock decode function's cast
    stock = _row_loop(**_tile_arguments(samples, decode))
    simulated = _Sends(_by_order)
    vae = SimpleNamespace(vae_dtype=torch.bfloat16, vae_output_dtype=lambda: torch.float32)
    route = _route_for(monkeypatch, vae, MULTIDIM, simulated)
    operation = _slow_once(decode)
    driver_example(monkeypatch, vae, simulated, _row_loop, operation)
    split = route.split_multidim(_row_loop, _tile_arguments(samples, operation))
    assert _same_bytes(split, stock)
    assert sum(route.record.remote.values()) >= 1 and not route.record.failures


def test_the_sender_names_the_order_and_a_worker_declines_a_latent_in_another(monkeypatch):
    import dgx_monarch.mesh_setup as mesh_setup

    sent = []
    worker = SimpleNamespace(vae_decode=SimpleNamespace(call_one=sent.append))
    handle = _handle(world=2, gpus_per_host=1, workers=SimpleNamespace(
        extent=SimpleNamespace(labels=["hosts", "gpus"]), slice=lambda **coords: worker))
    monkeypatch.setattr(mesh_setup, "dispatch_endpoint", lambda handle, name, send_, setup_token=None: send_())
    latent = _noise(1, 5, 6, 4).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
    vae_decode_remote.sender(handle, None, evidence(), {0: latent})(1, 0)
    request, = sent
    assert request["strides"] == [120, 1, 24, 4] == list(latent.stride())
    arrived = pickle.loads(pickle.dumps(request))  # noqa: S301 - Monarch pickles a tensor with its strides
    vae_decode_protocol.require_order(arrived)
    for wrong in ({**arrived, "input": arrived["input"].contiguous()}, {**arrived, "strides": None},
                  {key: value for key, value in arrived.items() if key != "strides"}):
        with pytest.raises(Decline, match="memory order"):
            vae_decode_protocol.require_order(wrong)
    reply = vae_decode.run(_worker(), _request(strides=[1, 1, 1, 1, 1]))
    assert reply["ok"] is False and "memory order" in reply["reason"]


@pytest.mark.parametrize("kind", [MULTIDIM, H3_CHUNK])
def test_the_test_piece_lies_in_memory_as_the_units_do(kind):
    unit = _noise(1, 7, 16, 16, 24).permute(0, 4, 1, 2, 3).contiguous(memory_format=torch.channels_last_3d)
    piece = vae_decode_piece.noise(unit, (1, 3, 28, 128, 128), kind)
    plain = vae_decode_piece.noise(unit.contiguous(), (1, 3, 28, 128, 128), kind)
    assert _order(piece) == _order(unit) != _order(plain) and torch.equal(piece, plain)


def test_this_file_starts_no_thread_that_outlives_it():
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("dgxm-vae-decode-rank")]
