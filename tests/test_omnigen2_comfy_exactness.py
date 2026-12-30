"""Real ComfyUI OmniGen2: the ring's sharded forward returns stock's output (CPU).

The family takes a ring only (tests/test_omnigen2_adapter.py), so the ranks
hold a share of the joined text, reference and image rows and of the rotary
rows that go with them, and every rank gathers the stream before it keeps the
image rows at the tail. This file builds ComfyUI's own
``OmniGen2Transformer2DModel`` at toy size, runs its forward once, and runs the
adapter's forward on two and on four rank threads. The harness is
tests/pad_rows_comfy_helpers.py with ComfyUI's SDPA as the kernel on both
sides; only the exchange between the ranks is stubbed, and a ring's stand-in
attends each rank's queries against every rank's keys.

Every attention call must receive stock's q, k and v. The keys carry the rotary
embedding, so a rank that rotated its rows by another rank's angles shows
there. The image tail starts inside a rank's share in most cases and spans
several ranks in others, so a tail cut from a rank's own rows cannot pass.
"""
from __future__ import annotations

import pytest
import torch

from dgx_monarch.adapters import base, stream_rows
from dgx_monarch.adapters.base import InjectionContext, UnsupportedModelError
from dgx_monarch.adapters.omnigen2 import Omnigen2Adapter
from pad_rows_comfy_helpers import fill_parameters, install, real_comfy, replicas, run_ranks, same
from stock_operand_helpers import assert_stock_operands, options_through, sdpa

HEADS, KV_HEADS, HEAD_DIM = 3, 1, 8
CHANNELS, FEATURES, LAYERS = 4, 16, 2

# (text rows, latent height, latent width, patches of each reference image),
# with a patch of two latent rows and columns. The comment gives the joined
# rows, and where the image rows begin.
SHAPES = [
    (3, 6, 6, ()),         # 12, from row 3: the first rank's share holds both
    (7, 6, 6, ()),         # 16, from row 7
    (5, 4, 4, (3,)),       # 12, from row 8
    (3, 6, 4, (2, 5)),     # 16, from row 10: two references of unequal size
    (4, 5, 7, ()),         # 16, from row 4: padded to 6 by 8, and cut back at the end
]


@pytest.fixture(scope="module")
def comfy_omnigen2():
    with real_comfy("omnigen2-exactness", "comfy.ldm.omnigen.omnigen2",
                    "comfy.ldm.modules.attention") as modules:
        yield modules


def _toy(comfy_omnigen2):
    ops, omnigen2, _attention = comfy_omnigen2
    model = omnigen2.OmniGen2Transformer2DModel(
        patch_size=2, in_channels=CHANNELS, hidden_size=HEADS * HEAD_DIM, num_layers=LAYERS,
        num_refiner_layers=1, num_attention_heads=HEADS, num_kv_heads=KV_HEADS, multiple_of=16,
        axes_dim_rope=(2, 2, 4), axes_lens=(64, 64, 64), text_feat_dim=FEATURES,
        timestep_scale=1000.0, dtype=torch.float32, device="cpu",
        operations=ops.disable_weight_init)
    fill_parameters(model, seed=7)
    return model


def _inputs(text_rows, height, width, refs, batch):
    generator = torch.Generator().manual_seed(100 * batch + 10 * text_rows + height + width)
    x = torch.randn(batch, CHANNELS, height, width, generator=generator)
    timesteps = torch.tensor([0.3, 0.8])[:batch]
    context = torch.randn(batch, text_rows, FEATURES, generator=generator)
    ref_latents = [torch.randn(batch, CHANNELS, 2, 2 * patches, generator=generator)
                   for patches in refs] or None
    return x, timesteps, context, text_rows, ref_latents


def _forward(model, inputs, options):
    x, timesteps, context, text_rows, ref_latents = inputs
    refs = None if ref_latents is None else [ref.clone() for ref in ref_latents]
    return model.forward(x, timesteps, context, text_rows, ref_latents=refs,
                         transformer_options=options)


def _sharded(monkeypatch, comfy_omnigen2, model, inputs, world):
    kernel = sdpa(comfy_omnigen2[2])
    harness = install(monkeypatch, kernel, ring_world=world, world=world)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    models = replicas(model, world)
    for rank_model in models:
        Omnigen2Adapter().inject_usp(rank_model, InjectionContext(
            topology_sp=world, usp_attention=dispatch, pure_ulysses=False))
    return run_ranks(harness, models, lambda m: _forward(m, inputs, options_through(kernel))), harness


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("text_rows,height,width,refs", SHAPES)
def test_the_ring_returns_stock_output(
    monkeypatch, comfy_omnigen2, world, text_rows, height, width, refs, batch
):
    model = _toy(comfy_omnigen2)
    inputs = _inputs(text_rows, height, width, refs, batch)
    assert _counted(monkeypatch, inputs, world) is None
    stock_calls: list = []
    with torch.no_grad():
        expected = _forward(model, inputs, options_through(sdpa(comfy_omnigen2[2]), stock_calls))
    outputs, harness = _sharded(monkeypatch, comfy_omnigen2, model, inputs, world)

    # The refiners come first and run whole on every rank; the main stack is last.
    assert len(stock_calls) == LAYERS + (3 if refs else 2)
    for rank in range(world):
        seen = harness.seen[rank]
        assert [entry for entry, *_ in seen] == ["xfuser"] * LAYERS
        assert_stock_operands(seen, stock_calls[-LAYERS:], same)
        assert outputs[rank].shape == inputs[0].shape
        assert torch.equal(outputs[rank], outputs[0]), rank
    assert same(outputs[0], expected)
    assert expected.abs().max() > 1e-3   # not two empty results


def _counted(monkeypatch, inputs, world):
    """What the driver counts for this call, from the shapes alone (adapters/stream_rows.py)."""
    x, _timesteps, context, _text_rows, refs = inputs
    monkeypatch.setattr(stream_rows, "unet_config", lambda _path: {"patch_size": 2})
    extras = {"attention_mask": (tuple(context.shape[:2]),), "attention_mask.all_ones": ()}
    if refs is not None:
        extras["reference_latents"] = tuple(tuple(ref.shape) for ref in refs)
    return stream_rows.undivided_rows(
        "omnigen2", "file", tuple(x.shape), [("positive", context.shape[1], tuple(extras.items()), True)], world)


@pytest.mark.parametrize("world,text_rows,height,width,refs", [
    (2, 4, 6, 6, ()), (4, 4, 6, 6, ()), (4, 5, 6, 6, ()), (4, 6, 6, 6, ()),
    (2, 4, 5, 7, (3,)), (4, 3, 6, 4, (2, 6)),
])
def test_a_stream_the_ring_cannot_share_out_evenly_refuses(
    monkeypatch, comfy_omnigen2, world, text_rows, height, width, refs
):
    """These rows leave a rest. A ring cannot leave pad rows out of its attention, so the
    forward refuses before the main stack, at the count that the driver reads beforehand."""
    model = _toy(comfy_omnigen2)
    inputs = _inputs(text_rows, height, width, refs, 1)
    rows = _counted(monkeypatch, inputs, world)
    assert rows is not None
    with pytest.raises(UnsupportedModelError, match=rf"omnigen2: .* one model call add up to {rows}, "
                                                    rf"and ring attention over {world} GPUs"):
        _sharded(monkeypatch, comfy_omnigen2, model, inputs, world)
