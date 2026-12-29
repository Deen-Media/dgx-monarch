"""Real ComfyUI PixelDiT and PiD: the sharded forward returns stock's output (CPU).

ComfyUI's own ``PixDiT_T2I`` and ``PidNet`` at toy size, stock's forward once,
then the adapter's on two and on four rank threads. The adapter splits the text
rows, the patches and each patch's pixels, and gathers every attention call's
rows back into stock's order, so the kernel must receive stock's q, k and v on
every rank, in the patch stage as in the pixel stage. Only the gather between
the ranks is stubbed (tests/pad_rows_comfy_helpers.py).

A stream that the ranks do not divide gets pad rows. They are NaN here, so a
pad row that reached a softmax, a kept row or the image cannot hide. With four
ranks some shapes leave the last rank nothing but pads.
"""
from __future__ import annotations

import threading

import pytest
import torch

from dgx_monarch.adapters import pixeldit_comfy
from dgx_monarch.adapters.base import InjectionContext
from dgx_monarch.adapters.pixeldit_comfy import PixelDiTAdapter
from pad_rows_comfy_helpers import (
    fill_parameters,
    install,
    nan_pads,
    real_comfy,
    replicas,
    run_ranks,
    same,
)
from stock_operand_helpers import assert_stock_operands, rank_calls, sdpa
from test_flux_pad_exclusion import _rank

PATCH, FEATURES, LQ_CHANNELS = 4, 12, 4
DEPTH = {"patch_depth": 3, "pixel_depth": 2}
# (text rows, height, width) in pixels, with a patch of four by four.
SHAPES = [
    (4, 8, 16),    # 4 text rows and 8 patches: nothing pads
    (5, 12, 12),   # 5 and 9: both pad
    (3, 8, 12),    # 3 and 6: at four ranks one of them holds only pads
    (8, 10, 14),   # 8 and 12: the image is padded to 12 by 16 and cut back
]


@pytest.fixture(scope="module")
def comfy_pixeldit():
    with real_comfy("pixeldit-exactness", "comfy.ldm.pixeldit.model", "comfy.ldm.pixeldit.modules",
                    "comfy.ldm.pixeldit.pid", "comfy.ldm.modules.attention") as modules:
        yield modules


def _toy(comfy_pixeldit, variant):
    ops, pixeldit, _modules, pid, _attention = comfy_pixeldit
    shape = {"in_channels": 3, "num_groups": 2, "hidden_size": 32, "pixel_hidden_size": 8,
             "pixel_attn_hidden_size": 32, "pixel_num_groups": 2, "patch_size": PATCH,
             "txt_embed_dim": FEATURES, "txt_max_length": 8, "dtype": torch.float32,
             "device": "cpu", "operations": ops.disable_weight_init, **DEPTH}
    if variant == "pixeldit":
        model = pixeldit.PixDiT_T2I(**shape)
    else:
        model = pid.PidNet(lq_latent_channels=LQ_CHANNELS, lq_hidden_dim=8, lq_num_res_blocks=1,
                           latent_spatial_down_factor=1, pit_lq_inject=variant == "pid-pixel-stage",
                           **shape)
    fill_parameters(model, seed=13, std=0.1)
    return model


def _call(variant, rows, height, width, batch):
    generator = torch.Generator().manual_seed(1000 * batch + 10 * rows + height)
    x = torch.randn(batch, 3, height, width, generator=generator)
    context = torch.randn(batch, rows, FEATURES, generator=generator)
    extra = {}
    if variant != "pixeldit":
        grid = (-(-height // PATCH), -(-width // PATCH))
        extra = {"lq_latent": torch.randn(batch, LQ_CHANNELS, *grid, generator=generator),
                 "degrade_sigma": torch.tensor([0.3])}
    return x, lambda model: model._forward(x, torch.tensor([400.0, 750.0])[:batch], context,
                                           transformer_options={}, **extra)


def _record_the_kernel(monkeypatch, comfy_pixeldit) -> dict[str, list]:
    """ComfyUI's SDPA for both stages, recording each call's operands by thread."""
    _ops, pixeldit, modules, _pid, attention = comfy_pixeldit
    kernel, calls = sdpa(attention), {}

    def recording(q, k, v, heads, mask=None, **options):
        calls.setdefault(threading.current_thread().name, []).append(
            tuple(t.clone() for t in (q, k, v)))
        return kernel(q, k, v, heads, mask, **options)

    wrapped = attention.wrap_attn(recording)
    for module in (pixeldit, modules):
        monkeypatch.setattr(module, "optimized_attention", wrapped)
    return calls


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("rows,height,width", SHAPES)
@pytest.mark.parametrize("variant", ["pixeldit", "pid", "pid-pixel-stage"])
def test_the_sharded_forward_returns_stock_output(
    monkeypatch, comfy_pixeldit, variant, rows, height, width, world, batch
):
    model = _toy(comfy_pixeldit, variant)
    x, call = _call(variant, rows, height, width, batch)
    calls = _record_the_kernel(monkeypatch, comfy_pixeldit)
    with torch.no_grad():
        expected = call(model)
    (stock_calls,) = calls.values()
    calls.clear()

    nan_pads(monkeypatch)
    harness = install(monkeypatch, kernel=None, world=world)   # the adapter calls stock's kernel
    monkeypatch.setattr(pixeldit_comfy, "sp_rank", _rank)
    monkeypatch.setattr(pixeldit_comfy, "sp_world", lambda: world)
    models = replicas(model, world)
    for rank_model in models:
        PixelDiTAdapter().inject_usp(rank_model, InjectionContext(
            topology_sp=world, usp_attention=None, pure_ulysses=True))
    outputs = run_ranks(harness, models, call)

    patches = -(-height // PATCH) * -(-width // PATCH)
    assert [q.shape[2] for q, _k, _v in stock_calls] == (
        [rows + patches] * DEPTH["patch_depth"] + [patches] * DEPTH["pixel_depth"])
    assert len(calls) == world
    for rank in range(world):
        assert_stock_operands(rank_calls(calls[f"rank-{rank}"]), stock_calls, same)
        assert torch.equal(outputs[rank], outputs[0]), rank
    assert outputs[0].shape == x.shape
    assert same(outputs[0], expected)
    assert expected.abs().max() > 1e-3   # not two empty results
