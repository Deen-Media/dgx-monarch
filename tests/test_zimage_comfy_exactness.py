"""Real ComfyUI Z-Image: the sharded joint blocks return stock's output (CPU).

Both variants are built at toy size from ComfyUI's own classes, the latent
``NextDiT`` with Z-Image's modulation and learned pad tokens and the pixel-space
one with its decoder. Stock's forward runs once, the adapter's on two and on
four rank threads, over the harness of tests/pad_rows_comfy_helpers.py with
ComfyUI's SDPA as the kernel on both sides.

Caption and image are each filled up to a multiple of 32 rows with a learned
token, so the joint stream divides and no zero row is ever added. The learned
rows are real keys: every attention call has to receive them, in stock's order
and with stock's rotary angles, which the recorded keys carry.
"""
from __future__ import annotations

import pytest
import torch

from dgx_monarch.adapters import base, zimage
from dgx_monarch.adapters.base import InjectionContext
from dgx_monarch.adapters.zimage import ZImageAdapter
from pad_rows_comfy_helpers import fill_parameters, install, real_comfy, replicas, run_ranks, same
from stock_operand_helpers import assert_stock_operands, options_through, sdpa

HEADS, LAYERS, FEATURES = 4, 2, 12
CHANNELS = {"latent": 4, "pixel": 3}
# (caption rows, height, width) with a patch of two by two.
SHAPES = [
    (5, 8, 10),    # 32 caption and 32 image rows, 27 and 12 of them learned
    (32, 16, 8),   # neither stream is filled up
    (33, 11, 13),  # 64 and 64 rows; the image is padded to 12 by 14 and cut back
    (3, 14, 14),   # 32 and 64 rows: the image starts inside a rank's share
]


@pytest.fixture(scope="module")
def comfy_zimage():
    with real_comfy("zimage-exactness", "comfy.ldm.lumina.model",
                    "comfy.ldm.modules.attention") as modules:
        yield modules


def _toy(comfy_zimage, variant):
    ops, lumina, _attention = comfy_zimage
    # Z-Image's modulation is 256 wide, whatever the model's width.
    shape = {"patch_size": 2, "in_channels": CHANNELS[variant], "dim": 256, "n_layers": LAYERS,
             "n_refiner_layers": 1, "n_heads": HEADS, "n_kv_heads": HEADS, "multiple_of": 16,
             "ffn_dim_multiplier": 1.0, "qk_norm": True, "cap_feat_dim": FEATURES,
             "axes_dims": (16, 24, 24), "axes_lens": (128, 32, 32), "z_image_modulation": True,
             "time_scale": 1000.0, "pad_tokens_multiple": 32, "dtype": torch.float32,
             "device": "cpu", "operations": ops.disable_weight_init}
    if variant == "pixel":
        model = lumina.NextDiTPixelSpace(decoder_hidden_size=16, decoder_num_res_blocks=1,
                                         decoder_max_freqs=2, **shape)
    else:
        model = lumina.NextDiT(**shape)
    fill_parameters(model, seed=3, std=0.05)
    return model


def _inputs(variant, rows, height, width, batch):
    generator = torch.Generator().manual_seed(1000 * batch + 10 * rows + height)
    x = torch.randn(batch, CHANNELS[variant], height, width, generator=generator)
    context = torch.randn(batch, rows, FEATURES, generator=generator)
    return x, torch.tensor([0.35, 0.8])[:batch], context, rows


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("rows,height,width", SHAPES)
@pytest.mark.parametrize("variant", ["latent", "pixel"])
def test_the_sharded_forward_returns_stock_output(
    monkeypatch, comfy_zimage, variant, rows, height, width, world, batch
):
    kernel = sdpa(comfy_zimage[2])
    model = _toy(comfy_zimage, variant)
    inputs = _inputs(variant, rows, height, width, batch)
    stock_calls: list = []
    with torch.no_grad():
        expected = model._forward(*inputs, transformer_options=options_through(kernel, stock_calls))

    harness = install(monkeypatch, kernel, world=world)
    monkeypatch.setattr(zimage, "sp_world", lambda: world)  # the adapter holds it by name
    dispatch = base.make_usp_attention("TORCH_FLASH")
    models = replicas(model, world)
    for rank_model in models:
        ZImageAdapter().inject_usp(rank_model, InjectionContext(
            topology_sp=world, usp_attention=dispatch, pure_ulysses=True))
    outputs = run_ranks(harness, models, lambda m: m._forward(
        *inputs, transformer_options=options_through(kernel)))

    assert len(stock_calls) == 2 + LAYERS   # one refiner for the caption, one for the image
    joint = stock_calls[-1][0].shape[1]
    assert joint % 32 == 0 and joint >= rows + ((height + 1) // 2) * ((width + 1) // 2)
    for rank in range(world):
        assert_stock_operands(harness.seen[rank], stock_calls[-LAYERS:], same)
        assert torch.equal(outputs[rank], outputs[0]), rank
    assert outputs[0].shape == inputs[0].shape
    assert same(outputs[0], expected)
    assert expected.abs().max() > 1e-3   # not two empty results
