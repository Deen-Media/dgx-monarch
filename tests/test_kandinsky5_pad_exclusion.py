"""Kandinsky5 visual pad rows: excluded under Ulysses, refused on ring (real Comfy, CPU).

The sharded forward runs the text blocks whole on every rank, then shards the
flattened visual stream and its 3D RoPE rows for the visual block loop. An odd
visual token count leaves a pad row at the stream's tail on the last rank. Its
RoPE row is zero, so its key is a zero vector, which still takes softmax weight
in every real row's self-attention. The forward names the pad rows on every
topology: pure Ulysses drops them at its full-axis point, and ring or hybrid
refuses class K unless the ring_pad waiver is granted.

One stream chunked in order gathers in stock's key order, so each visual
self-attention call must receive stock's q, k and v. The harness is
tests/pad_rows_comfy_helpers.py: comfy's own model at toy size in float32 (the
widest dtype comfy-kitchen's RoPE kernel takes), NaN pad rows.
"""
from __future__ import annotations

import math
import threading

import pytest
import torch

from dgx_monarch.adapters import adapter_for, base, cfg_pad_rows
from dgx_monarch.adapters.base import InjectionContext, UnsupportedModelError
from dgx_monarch.adapters.kandinsky5 import Kandinsky5Adapter
from pad_rows_comfy_helpers import (
    WORLD,
    ScaleRecorder,
    assert_every_block_linear_named,
    assert_ring_pad_refusal,
    assert_scales_match,
    fabric_max,
    fill_parameters,
    grant_ring_pad_waiver,
    install,
    nan_pads,
    plain,
    real_comfy,
    replicas,
    role_table_of,
    run_ranks,
    same,
)

CHANNELS, TEXT_DIM, POOLED_DIM, TEXT_ROWS = 4, 12, 10, 5
# (latent T, H, W) with patch (1, 2, 2): 18 tokens, then 45, 9 and 15.
LATENTS = [(2, 6, 6), (3, 6, 10), (1, 6, 6), (1, 6, 10)]


@pytest.fixture(scope="module")
def comfy_kandinsky5():
    with real_comfy("kandinsky5-pad-exclusion", "comfy.ldm.kandinsky5.model",
                    "comfy.patcher_extension") as modules:
        yield modules[:2]


def _toy(comfy_kandinsky5, **options):
    ops, k5 = comfy_kandinsky5
    model = k5.Kandinsky5(
        in_visual_dim=CHANNELS, out_visual_dim=CHANNELS, in_text_dim=TEXT_DIM,
        in_text_dim2=POOLED_DIM, time_dim=16, model_dim=32, ff_dim=64, visual_embed_dim=16,
        patch_size=(1, 2, 2), num_text_blocks=1, num_visual_blocks=2, axes_dims=(4, 6, 6),
        dtype=torch.float32, device="cpu", operations=ops.disable_weight_init, **options)
    fill_parameters(model, seed=5)
    return model


def _tokens(latent):
    return latent[0] * (latent[1] // 2) * (latent[2] // 2)


def _inputs(latent, batch):
    generator = torch.Generator().manual_seed(10 * batch + sum(latent))
    x = torch.randn(batch, CHANNELS, *latent, generator=generator)
    timestep = torch.tensor([0.4, 0.7])[:batch]
    context = torch.randn(batch, TEXT_ROWS, TEXT_DIM, generator=generator)
    pooled = torch.randn(batch, POOLED_DIM, generator=generator)
    return x, timestep, context, pooled


def _stock(monkeypatch, comfy_kandinsky5, model, inputs, tokens):
    """Stock's class forward, recording each visual self-attention's operands."""
    _ops, k5 = comfy_kandinsky5
    kernel = k5.optimized_attention
    calls: list[tuple] = []

    def record(q, k, v, heads, skip_reshape=False, **options):
        # Stock's wrapper hands (B, H, L, D) under skip_reshape; the harness
        # records comfy's (B, L, H*D) layout.
        q, k, v = (plain(t) for t in (q, k, v))
        flat = [t.transpose(1, 2).reshape(t.shape[0], t.shape[2], -1) if skip_reshape else t
                for t in (q, k, v)]
        if flat[0].shape[1] == flat[1].shape[1] == tokens:
            calls.append(tuple(t.clone() for t in flat))
        return kernel(q, k, v, heads, skip_reshape=skip_reshape)

    monkeypatch.setattr(k5, "optimized_attention", record)
    try:
        with torch.no_grad():
            out = type(model)._forward(model, *inputs, transformer_options={})
    finally:
        monkeypatch.setattr(k5, "optimized_attention", kernel)
    return out, calls, kernel


def _sharded(monkeypatch, model, inputs, kernel, *, pure_ulysses=True, ring_world=1):
    harness = install(monkeypatch, kernel, ring_world=ring_world)
    models = replicas(model)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    for rank_model in models:
        Kandinsky5Adapter().inject_usp(rank_model, InjectionContext(
            topology_sp=WORLD, usp_attention=dispatch, pure_ulysses=pure_ulysses))
    outputs = run_ranks(harness, models, lambda m: m._forward(*inputs, transformer_options={}))
    return outputs, harness


def test_a_zero_text_row_does_not_embed_to_zero(comfy_kandinsky5):
    """Why the adapter trims the Worker's zero text rows: ComfyUI's TextEmbeddings
    has a bias and an affine norm, so such a row embeds to values of its own, and
    the text blocks and every cross-attention would attend to it."""
    model = _toy(comfy_kandinsky5)
    with torch.no_grad():
        embedded = model.text_embeddings(torch.zeros(1, 1, TEXT_DIM))
    assert embedded.abs().sum() > 0


@pytest.mark.parametrize("force", ["auto", "kandinsky5"])
def test_only_plain_text_conditioned_models_bind(comfy_kandinsky5, force):
    import comfy.model_base as mb

    model = _toy(comfy_kandinsky5)
    for cls in (mb.Kandinsky5, mb.Kandinsky5Image):
        for candidate in (cls, type("Derived", (cls,), {})):
            base_model = object.__new__(candidate)
            object.__setattr__(base_model, "diffusion_model", model)
            model.baked_timesteps = None
            if candidate is cls or force != "auto":
                assert adapter_for(base_model, force).family == "kandinsky5"
            model.baked_timesteps = (0.1, 0.2)
            with pytest.raises(UnsupportedModelError, match="baked timesteps"):
                adapter_for(base_model, force)
    if hasattr(mb, "KandinskyImageSR"):
        for cls in (mb.KandinskyImageSR, type("Derived", (mb.KandinskyImageSR,), {})):
            with pytest.raises(UnsupportedModelError):
                adapter_for(object.__new__(cls), force)


@pytest.mark.parametrize("use_property", [True, False])
def test_force_checks_the_network_on_the_actual_image_derivative(comfy_kandinsky5, use_property):
    import comfy.model_base as mb

    from dgx_monarch.refusal import RefusalClass, parse_refusal_tag

    class PropertyImage(mb.Kandinsky5Image):
        @property
        def diffusion_model(self):
            return self.network

    class SlotImage(mb.Kandinsky5Image):
        __slots__ = ("diffusion_model",)

    wrapped = object.__new__(PropertyImage if use_property else SlotImage)
    torch.nn.Module.__init__(wrapped)

    def expose(model):
        if use_property:
            wrapped.network = model
        else:
            object.__setattr__(wrapped, "diffusion_model", model)
        assert wrapped.diffusion_model is model

    expose(_toy(comfy_kandinsky5))
    assert adapter_for(wrapped, "kandinsky5").family == "kandinsky5"
    with pytest.raises(UnsupportedModelError):
        adapter_for(wrapped, "auto")
    steps = (0.1, 0.2)
    if hasattr(mb, "KandinskyImageSR"):
        baked = _toy(comfy_kandinsky5, baked_timesteps=steps)
    else:
        baked = _toy(comfy_kandinsky5)
        baked.baked_timesteps = steps
    expose(baked)
    for family in ("kandinsky5", "auto"):
        with pytest.raises(UnsupportedModelError, match="baked timesteps") as error:
            adapter_for(wrapped, family)
        tag = parse_refusal_tag(str(error.value))
        assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
        assert "Use stock ComfyUI on one GPU instead." in str(error.value)


@pytest.mark.parametrize("image", [True, False])
@pytest.mark.parametrize("side", [5, 6])
@pytest.mark.parametrize("mode", ["cfg", "usp", "composition"])
@torch.no_grad()
def test_public_forward_tracks_stock_shape_and_values(
    monkeypatch, comfy_kandinsky5, image, side, mode
):
    _, k5 = comfy_kandinsky5
    model = _toy(comfy_kandinsky5)
    x, t, text, y = _inputs((1 if image else 3, side, side + 2), 1)
    extra = {}
    if image:
        x = x.squeeze(2)
        text.zero_()
    else:
        extra["time_dim_replace"] = x[:, :, :1].clone() * 0.5

    def invoke(m, context, **kwargs):
        return m(x.clone(), t, context=context, y=y, transformer_options={}, **extra, **kwargs)

    expected = invoke(model, text)

    def call(m):
        if mode == "usp":
            return invoke(m, text)
        padded = torch.nn.functional.pad(text, (0, 0, 0, 3))
        return invoke(m, padded, **{cfg_pad_rows.TEXT_ROWS: torch.tensor([text.shape[1]])})

    if mode == "cfg":
        Kandinsky5Adapter().inject_cfg_pad_forward(model)
        assert torch.equal(call(model), expected)
        assert torch.equal(invoke(model, text), expected)
        return

    harness = install(monkeypatch, k5.optimized_attention, ring_world=1)
    models = replicas(model)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    for rank_model in models:
        adapter = Kandinsky5Adapter()
        adapter.inject_usp(rank_model, InjectionContext(
            topology_sp=WORLD, usp_attention=dispatch, pure_ulysses=True))
        if mode == "composition":  # A separate control. The Worker selects USP alone.
            adapter.inject_cfg_pad_forward(rank_model)
    for output in run_ranks(harness, models, call):
        assert same(output, expected)


@pytest.mark.parametrize("nest", [True, False])
def test_a_forward_reentered_from_a_block_keeps_the_outer_pads(monkeypatch, comfy_kandinsky5,
                                                                nest):
    """A visual block that runs the model once more on a different unpadded
    geometry clears the active pad rows during the inner call; on return the
    outer forward must restore its own NaN-filled pad rows so no pad reaches
    its output."""
    model = _toy(comfy_kandinsky5)
    outer_latent = (1, 6, 6)  # 9 visual tokens: one pad row on two ranks
    inner_latent = (1, 6, 8)  # 12 visual tokens: even, clears pads[0]
    outer_inputs = _inputs(outer_latent, 1)
    inner_inputs = _inputs(inner_latent, 1)
    expected, _calls, kernel = _stock(monkeypatch, comfy_kandinsky5, model, outer_inputs,
                                      _tokens(outer_latent))
    nan_pads(monkeypatch)
    harness = install(monkeypatch, kernel)
    models = replicas(model)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    for rank_model in models:
        Kandinsky5Adapter().inject_usp(rank_model, InjectionContext(
            topology_sp=WORLD, usp_attention=dispatch, pure_ulysses=True))
    entered_by_rank: list[bool] = [False] * WORLD

    def call(rank_model):
        rank_idx = models.index(rank_model)
        entered: list[bool] = []

        def reenter(_module, _args, _kwargs):
            if nest and not entered:
                entered.append(True)
                entered_by_rank[rank_idx] = True
                rank_model._forward(*inner_inputs, transformer_options={})

        block = rank_model.visual_transformer_blocks[0]
        handle = block.register_forward_pre_hook(reenter, with_kwargs=True)
        try:
            return rank_model._forward(*outer_inputs, transformer_options={})
        finally:
            handle.remove()

    outputs = run_ranks(harness, models, call)
    assert entered_by_rank == [nest] * WORLD
    assert not torch.isnan(outputs[0]).any()
    assert torch.equal(outputs[0], outputs[1])
    assert same(outputs[0], expected)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("latent", LATENTS)
def test_pure_ulysses_attends_stock_keys_and_returns_stock_output(
    monkeypatch, comfy_kandinsky5, latent, batch
):
    model = _toy(comfy_kandinsky5)
    inputs = _inputs(latent, batch)
    expected, stock_calls, kernel = _stock(monkeypatch, comfy_kandinsky5, model, inputs,
                                           _tokens(latent))
    nan_pads(monkeypatch)
    outputs, harness = _sharded(monkeypatch, model, inputs, kernel)

    assert len(stock_calls) == 2
    for rank in range(WORLD):
        seen = harness.seen[rank]
        assert len(seen) == len(stock_calls)
        for (_entry, q, k, v), (stock_q, stock_k, stock_v) in zip(seen, stock_calls, strict=True):
            assert k.shape == stock_k.shape
            assert same(k, stock_k) and same(v, stock_v) and same(q, stock_q)
    assert torch.equal(outputs[0], outputs[1])
    assert not torch.isnan(outputs[0]).any()
    assert same(outputs[0], expected)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("latent", [
    (1, 6, 10), (1, 60, 60), (1, 66, 66), (1, 92, 92)])  # 15, 900, 1089 and 2116 visual tokens
def test_every_norm_on_a_rank_launches_at_one_gpus_rows(monkeypatch, comfy_kandinsky5, latent, batch):
    """comfy-kitchen's fused AdaLN may pick its kernel by a call's rows, batch times rows,
    so a rank's half of the visual stream must launch as many rows as one GPU's call. Up to
    0.2.41 the limit was 1024 rows; from 0.2.42 on a GB10 takes one kernel at widths of 512 or
    more. The sizes put one GPU and a rank on the same side of 1024 and on both sides."""
    _ops, k5 = comfy_kandinsky5
    stock_norm = k5.apply_scale_shift_norm
    launches: dict[object, list[int]] = {}

    def record(norm, x, scale, shift):
        launches.setdefault(threading.current_thread().name, []).append(math.prod(x.shape[:-1]))
        return stock_norm(norm, x, scale, shift)

    monkeypatch.setattr(k5, "apply_scale_shift_norm", record)
    model = _toy(comfy_kandinsky5)
    inputs = _inputs(latent, batch)
    expected, _calls, kernel = _stock(monkeypatch, comfy_kandinsky5, model, inputs, _tokens(latent))
    (one_gpu,) = launches.values()
    rows = batch * _tokens(latent)
    # One text block of two norms, two visual blocks of three, then the out layer.
    assert one_gpu == [batch * TEXT_ROWS] * 2 + [rows] * 7
    launches.clear()
    outputs, _harness = _sharded(monkeypatch, model, inputs, kernel)
    assert launches == {f"rank-{rank}": one_gpu for rank in range(WORLD)}
    assert same(outputs[0], expected)


@pytest.mark.parametrize("latent", [*LATENTS, (9, 2, 2)])
def test_the_shared_nvfp4_scale_counts_only_real_rows(monkeypatch, comfy_kandinsky5, latent):
    """Every Linear quantizes as NVFP4 with the shared scale; each call reduces
    to the one GPU's amax. Nine visual tokens shard to five local rows, the
    text's own row count, and the text's last row is made the loudest, so a
    scale that cut the replicated cross-attention keys and values as if they
    were the visual stream would lose it."""
    model = _toy(comfy_kandinsky5)
    assert_every_block_linear_named(model, role_table_of(Kandinsky5Adapter))
    inputs = _inputs(latent, 1)
    inputs[2][:, -1] *= 100.0
    recorder = ScaleRecorder(monkeypatch)
    stock = replicas(model, 1)[0]
    assert ScaleRecorder.install(stock) > 0
    with torch.no_grad():
        type(stock)._forward(stock, *inputs, transformer_options={})
    expected = recorder.take()[0]
    nan_pads(monkeypatch)
    _o, _calls, kernel = _stock(monkeypatch, comfy_kandinsky5, model, inputs, _tokens(latent))
    harness = install(monkeypatch, kernel)
    models = replicas(model)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    for rank_model in models:
        Kandinsky5Adapter().inject_usp(rank_model, InjectionContext(
            topology_sp=WORLD, usp_attention=dispatch, pure_ulysses=True))
        ScaleRecorder.install(rank_model, fabric_max(harness))
    run_ranks(harness, models, lambda m: m._forward(*inputs, transformer_options={}))
    assert_scales_match(expected, recorder.take(), WORLD)


def _mean_attention(q, k, v, heads, skip_reshape=False, **_options):
    """Every query against the mean key and value: linear in the rows, for streams too
    long for a CPU softmax. Rows, their order and the pads still decide the output."""
    q, k, v = (plain(t) for t in (q, k, v))
    if skip_reshape:
        q, k, v = (t.transpose(1, 2).flatten(2) for t in (q, k, v))
    return q + k.mean(1, keepdim=True) * v.mean(1, keepdim=True)


@pytest.mark.parametrize("latent", [
    (1, 260, 260),  # 16,900 tokens: over 8,192 on each rank too
    (1, 256, 256),  # 16,384 tokens: 8,192 a rank, over in total only
    (1, 182, 182),  # 8,281 tokens: over in total only, with a pad row
    (1, 128, 256),  # 8,192 tokens: stock cuts nothing
])
def test_each_piece_stock_cuts_takes_its_own_nvfp4_scale(monkeypatch, comfy_kandinsky5, latent):
    """Above 8,192 tokens stock runs the feed-forward in four pieces and, in every
    release through 0.49.3, the query and key in two, so an NVFP4 layer takes a
    scale a piece. Each rank must reduce to one GPU's scale for every piece of the
    whole stream, call for call, and return one GPU's output."""
    _ops, k5 = comfy_kandinsky5
    monkeypatch.setattr(k5, "optimized_attention", _mean_attention)
    model = _toy(comfy_kandinsky5)
    inputs = _inputs(latent, 1)
    recorder = ScaleRecorder(monkeypatch)
    stock = replicas(model, 1)[0]
    ScaleRecorder.install(stock)
    with torch.no_grad():
        output = type(stock)._forward(stock, *inputs, transformer_options={})
    expected = recorder.take()[0]
    calls = [path for path, _value in expected]
    cut = _tokens(latent) > 8192
    block = model.visual_transformer_blocks[0]
    for name, count in {
        "feed_forward.in_layer": 4, "feed_forward.out_layer": 4,
        # After 0.49.3 ComfyUI runs both projections on the whole stream.
        "self_attention.to_query": getattr(block.self_attention, "num_chunks", 1),
        "self_attention.to_key": getattr(block.self_attention, "num_chunks", 1),
        "self_attention.to_value": 1, "self_attention.out_layer": 1,
        "cross_attention.to_query": 1, "cross_attention.out_layer": 1,
    }.items():
        assert calls.count(f"visual_transformer_blocks.0.{name}") == (count if cut else 1), name

    nan_pads(monkeypatch)
    harness = install(monkeypatch, _mean_attention)
    models = replicas(model)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    for rank_model in models:
        Kandinsky5Adapter().inject_usp(rank_model, InjectionContext(
            topology_sp=WORLD, usp_attention=dispatch, pure_ulysses=True))
        ScaleRecorder.install(rank_model, fabric_max(harness))
    outputs = run_ranks(harness, models, lambda m: m._forward(*inputs, transformer_options={}))
    assert_scales_match(expected, recorder.take(), WORLD)
    assert torch.equal(outputs[0], outputs[1])
    assert same(outputs[0], output)


@pytest.mark.parametrize("latent", [(3, 6, 10), (1, 6, 6)])
def test_a_padded_ring_render_refuses_class_k_by_default(monkeypatch, comfy_kandinsky5, latent):
    model = _toy(comfy_kandinsky5)
    inputs = _inputs(latent, 1)
    _expected, _calls, kernel = _stock(monkeypatch, comfy_kandinsky5, model, inputs,
                                       _tokens(latent))
    with pytest.raises(base.UnsupportedModelError) as caught:
        _sharded(monkeypatch, model, inputs, kernel, pure_ulysses=False, ring_world=2)
    assert_ring_pad_refusal(caught.value)


def test_a_waived_ring_render_attends_the_pad_and_differs_from_stock(
    monkeypatch, comfy_kandinsky5
):
    model = _toy(comfy_kandinsky5)
    inputs = _inputs((3, 6, 10), 1)
    tokens = _tokens((3, 6, 10))
    expected, _calls, kernel = _stock(monkeypatch, comfy_kandinsky5, model, inputs, tokens)
    grant_ring_pad_waiver(monkeypatch)
    outputs, harness = _sharded(monkeypatch, model, inputs, kernel, pure_ulysses=False,
                                ring_world=2)
    assert harness.seen[0][0][2].shape[1] == tokens + 1
    assert torch.isfinite(outputs[0]).all()
    assert not same(outputs[0], expected)


def test_an_unpadded_ring_render_needs_no_waiver(monkeypatch, comfy_kandinsky5):
    model = _toy(comfy_kandinsky5)
    inputs = _inputs((2, 6, 6), 1)
    expected, _calls, kernel = _stock(monkeypatch, comfy_kandinsky5, model, inputs,
                                      _tokens((2, 6, 6)))
    outputs, _harness = _sharded(monkeypatch, model, inputs, kernel, pure_ulysses=False,
                                 ring_world=2)
    assert same(outputs[0], expected)
