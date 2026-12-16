"""Ideogram4's sharded forward against comfy's own forward with exact tensor equality (CPU).

Builds comfy's real Ideogram4Transformer2DModel at toy size in float32 and runs
its stock `_forward` once. Then it runs the adapter's bound forward for two
ranks, one thread each, with only the all-to-all, the sequence gather and the
kernel stubbed (tests/test_flux_pad_exclusion.py `_install_stubs`). One CPU
attention serves both sides, so the comparison is of operands: every kernel
call must receive stock's q, k and v, the same rows in the same order, and the
latent must equal stock's with a largest difference of exactly zero.

It covers odd and even text and image row counts, batch 1 and 2, and the
unconditional model's image-only call. Ideogram 4 takes no reference latents
and no guidance. The shipped template feeds no attention mask; a padded text
mask, which only a custom encoder makes, is covered after that: pure Ulysses
leaves the masked tokens out of attention as stock's segment mask does, and
ring or a batch of differently masked prompts refuses.

ComfyUI 7f20a415 (0.48.0) rebuilt the packed stream and added Ideogram 4.6,
whose reference latents sit between the text and the image. The tests above
run on every tree, each against that tree's own `_forward`; the Ideogram 4.6
tests at the end run where the tree has it and skip on an older one.

The zero bound holds only where this CPU's GEMM gives a row the same bits at
the shard's row count as at stock's. The per-block Linears are not treated for
row count, so a CPU that breaks that would fail this test on the untreated
departure rather than on the one under test; a precondition checks it and
skips the equality with that reason, and the negative control still runs.
It skips where ComfyUI is not importable; the comfy-canary job runs it against
comfy master. comfy.cli_args parses argv on import, so the fixture forces
``--cpu``.
"""
from __future__ import annotations

import copy
import os
import sys
import threading

import pytest
import torch

from dgx_monarch.adapters import base
from dgx_monarch.adapters.base import InjectionContext
from dgx_monarch.adapters.pixeldit import Ideogram4Adapter
from module_location_helpers import from_checkout
from pad_rows_comfy_helpers import assert_ring_pad_refusal, grant_ring_pad_waiver
from test_flux_pad_exclusion import _LOCAL, _Fabric, _install_stubs, _rank

WORLD = 2
# (text rows, image grid); None is the unconditional model's image-only call.
# The packed total decides the pad: 4 + 8 and 5 + 9 divide two, 5 + 8 and
# 4 + 9 pad one row, and an image-only call pads when the grid is odd.
CASES = [
    (4, (2, 4)), (5, (2, 4)), (4, (3, 3)), (5, (3, 3)),
    (None, (2, 4)), (None, (3, 3)),
]


def _comfy_dir() -> str:
    return os.path.abspath(os.environ.get("COMFYUI_DIR", os.path.expanduser("~/ComfyUI")))


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy_ideogram4():
    """Import real `comfy.ops` and the Ideogram4 model, then put sys.modules back.

    The restore also drops modules the import pulled in from the checkout
    under other names, so later stub-based files find the namespace as it was.
    One intra-op thread keeps the CPU reductions on one schedule and the run light.
    """
    comfy_dir = _comfy_dir()
    preserved = {name: module for name, module in sys.modules.items()
                 if _is_comfy_module(name)}
    for name in preserved:
        sys.modules.pop(name, None)
    path_before, argv_before = list(sys.path), list(sys.argv)
    threads_before = torch.get_num_threads()
    if os.path.isdir(comfy_dir) and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        sys.argv = ["pytest-ideogram4-stock-equivalence", "--cpu"]
        try:
            options = pytest.importorskip(
                "comfy.options", reason="no ComfyUI on sys.path (comfy-canary job covers it)")
            options.enable_args_parsing()
            ops = pytest.importorskip("comfy.ops")
            ideogram = pytest.importorskip("comfy.ldm.ideogram4.model")
        finally:
            sys.argv[:] = argv_before
        torch.set_num_threads(1)
        yield ops, ideogram
    finally:
        torch.set_num_threads(threads_before)
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or from_checkout(module, comfy_dir)]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        sys.path[:] = path_before


def _model(ops, ideogram):
    """Comfy's model at toy size; every dimension a multiple of 16."""
    torch.manual_seed(4)
    model = ideogram.Ideogram4Transformer2DModel(
        in_channels=16, num_layers=2, num_attention_heads=2, attention_head_dim=16,
        intermediate_size=64, adaln_dim=16, llm_features_dim=32, rope_theta=10000.0,
        mrope_section=(4, 2, 2), dtype=torch.float32, device="cpu",
        operations=ops.disable_weight_init)
    with torch.no_grad():
        # disable_weight_init leaves every parameter uninitialized.
        for name, parameter in model.named_parameters():
            centre = 1.0 if "norm" in name else 0.0
            parameter.copy_(torch.randn_like(parameter) * 0.2 + centre)
    return model.eval()


def _inputs(text_rows, grid, batch):
    generator = torch.Generator().manual_seed(1000 * batch + 10 * (text_rows or 0) + grid[1])
    x = torch.randn(batch, 16, *grid, generator=generator)
    timesteps = torch.tensor([0.3, 0.65])[:batch]
    context = None
    if text_rows is not None:
        context = torch.randn(batch, text_rows, 32, generator=generator)
    return x, timesteps, context


def _attend(q, k, v):
    """One attention for both sides over (B, L, H, D), the same op sequence.

    Each score and each output row reduces over a fixed axis in float64, so the
    number of query rows in a call cannot change a row's bits.
    """
    q_h, k_h, v_h = (t.transpose(1, 2).to(torch.float64) for t in (q, k, v))
    scores = (q_h.unsqueeze(-2) * k_h.unsqueeze(-3)).sum(-1) / q_h.shape[-1] ** 0.5
    weights = torch.softmax(scores, dim=-1)
    out = (weights.unsqueeze(-1) * v_h.unsqueeze(-3)).sum(-2)
    return out.transpose(1, 2).to(q.dtype)


class _Kernel:
    """The fabric the stubs exchange through, and the operands each call saw."""

    def __init__(self, world: int) -> None:
        self.world = world
        self.fabric = _Fabric(world)
        self.calls: list[tuple] = []

    def attend(self, entry, q, k, v):
        self.calls.append((_rank(), entry, q.clone(), k.clone(), v.clone()))
        return _attend(q, k, v)


def _stock(model, x, timesteps, context):
    """Comfy's own `_forward`, its attention routed to `_attend` and recorded."""
    calls = []

    def override(_func, q, k, v, heads, mask=None, **kwargs):
        assert mask is None and kwargs.get("skip_reshape") is True
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, H, L, D) -> (B, L, H, D)
        calls.append((q.clone(), k.clone(), v.clone()))
        out = _attend(q, k, v)
        return out.reshape(out.shape[0], out.shape[1], -1)

    out = model._forward(x, timesteps, context, attention_mask=None,
                         transformer_options={"optimized_attention_override": override})
    return out, calls


def _stock_masked(model, x, timesteps, context, attention_mask):
    """Comfy's own `_forward` with a text mask: its block-diagonal segment mask
    reaches the attention, which applies it as -inf before the softmax."""

    def override(_func, q, k, v, heads, mask=None, **kwargs):
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, H, L, D) -> (B, L, H, D)
        q_h, k_h, v_h = (t.transpose(1, 2).to(torch.float64) for t in (q, k, v))
        scores = (q_h.unsqueeze(-2) * k_h.unsqueeze(-3)).sum(-1) / q_h.shape[-1] ** 0.5
        if mask is not None:
            # Boolean keep-mask, or the additive form comfy may hand an override.
            scores = (scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool
                      else scores + mask.to(torch.float64))
        weights = torch.softmax(scores, dim=-1)
        out = (weights.unsqueeze(-1) * v_h.unsqueeze(-3)).sum(-2).transpose(1, 2).to(q.dtype)
        return out.reshape(out.shape[0], out.shape[1], -1)

    return model._forward(x, timesteps, context, attention_mask=attention_mask,
                          transformer_options={"optimized_attention_override": override})


def _sharded(monkeypatch, model, x, timesteps, context, *, pure_ulysses=True, ring_world=1,
             attention_mask=None):
    """The adapter's bound forward, one thread and one model copy per rank."""
    kernel = _Kernel(WORLD)
    _install_stubs(monkeypatch, kernel, ring_world=ring_world)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    drops: list = []

    def attn(*args, **kwargs):
        drops.append(kwargs.get("drop_rows"))
        return dispatch(*args, **kwargs)

    models = [copy.deepcopy(model) for _ in range(WORLD)]
    for copied in models:
        Ideogram4Adapter().inject_usp(copied, InjectionContext(
            topology_sp=WORLD, usp_attention=attn, pure_ulysses=pure_ulysses))
    outputs: list = [None] * WORLD
    errors: list = [None] * WORLD

    def body(rank):
        try:
            _LOCAL.rank = rank
            outputs[rank] = models[rank]._forward(
                x, timesteps, context, attention_mask=attention_mask, transformer_options={})
        except BaseException as exc:  # re-raised in the test body
            errors[rank] = exc
            kernel.fabric.barrier.abort()

    threads = [threading.Thread(target=body, args=(rank,)) for rank in range(WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=90)
    for error in errors:
        if error is not None:
            raise error
    return outputs, kernel, drops


def _gemm_bits_follow_row_count(model, batch, rows) -> bool:
    """Whether this CPU's GEMM gives a row other bits at the shard's row count.

    Checks every Linear the blocks run on a shard, on the same padded split the
    forward makes, so a skip names the untreated departure and nothing else. The
    adaLN modulation reads the per-batch time conditioning, never a shard, so it
    is left out: its bits at another row count say nothing about this forward.
    """
    local = -(-rows // WORLD)
    generator = torch.Generator().manual_seed(rows)
    with torch.no_grad():
        for name, module in model.layers.named_modules():
            if not isinstance(module, torch.nn.Linear) or "adaln_modulation" in name:
                continue
            padded = torch.randn(batch, local * WORLD, module.in_features, generator=generator)
            full = module(padded[:, :rows].contiguous())
            parts = torch.cat([module(part.contiguous()) for part in padded.chunk(WORLD, dim=1)],
                              dim=1)[:, :rows]
            if not torch.equal(full, parts):
                return True
    return False


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("text_rows,grid", CASES)
def test_every_kernel_sees_stock_operands_and_the_latent_is_stock(
    monkeypatch, comfy_ideogram4, text_rows, grid, batch
):
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    rows = grid[0] * grid[1] + (text_rows or 0)
    if _gemm_bits_follow_row_count(model, batch, rows):
        pytest.skip("this CPU's GEMM changes a row's bits with the row count, which is the "
                    "untreated block-Linear departure, not the pad exclusion under test")
    x, timesteps, context = _inputs(text_rows, grid, batch)
    expected, stock_calls = _stock(model, x, timesteps, context)
    outputs, kernel, drops = _sharded(monkeypatch, model, x, timesteps, context)

    padded = rows % WORLD != 0
    local = -(-rows // WORLD)
    assert len(stock_calls) == len(model.layers)
    for rank in range(WORLD):
        calls = [call[1:] for call in kernel.calls if call[0] == rank]
        assert len(calls) == len(stock_calls)
        for (entry, q, k, v), (stock_q, stock_k, stock_v) in zip(calls, stock_calls, strict=True):
            assert tuple(k.shape) == tuple(stock_k.shape), "the kernel saw a key stock does not have"
            assert torch.equal(k, stock_k) and torch.equal(v, stock_v)
            # A padded stream reaches the kernel on the full axis past its pad;
            # an even one keeps xfuser's own call with this rank's queries.
            if entry == "xfuser":
                stock_q = stock_q[:, rank * local:(rank + 1) * local]
            assert torch.equal(q, stock_q)
            assert entry == ("exact" if padded else "xfuser")
        assert outputs[rank].shape == expected.shape
        assert (outputs[rank] - expected).abs().max().item() == 0.0
    # The pad is the tail of the one packed stream, and an even stream names none.
    assert all(drop == list(range(rows, local * WORLD)) for drop in drops)


@pytest.mark.parametrize("text_rows,grid", [(5, (2, 4)), (None, (3, 3))])
def test_a_waived_ring_render_still_attends_the_pad_row(
    monkeypatch, comfy_ideogram4, text_rows, grid
):
    """The negative control on the real model, and ring's path: the pad row
    is named, so a padded ring render refuses class K by default; under the
    ring_pad waiver the kernel sees one key more than stock, and the latent
    moves.

    It also pins how the pad row acts on this model. Its modulation only
    scales and RMSNorm keeps zero at zero, so the first block's pad key and
    value are exactly zero, yet that key still takes softmax weight; its zero
    query takes the mean of the values, so the second block's pad key is not
    zero.
    """
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    x, timesteps, context = _inputs(text_rows, grid, 1)
    expected, stock_calls = _stock(model, x, timesteps, context)
    with pytest.raises(base.UnsupportedModelError) as caught:
        _sharded(monkeypatch, model, x, timesteps, context, pure_ulysses=False, ring_world=2)
    assert_ring_pad_refusal(caught.value)
    grant_ring_pad_waiver(monkeypatch)
    outputs, kernel, drops = _sharded(monkeypatch, model, x, timesteps, context,
                                      pure_ulysses=False, ring_world=2)
    rows = grid[0] * grid[1] + (text_rows or 0)
    assert drops and all(drop == [rows] for drop in drops)
    assert all(call[3].shape[1] == rows + 1 for call in kernel.calls)
    assert stock_calls[0][1].shape[1] == rows
    assert (outputs[0] - expected).abs().max().item() > 0.0
    first, second = [call for call in kernel.calls if call[0] == 0][:2]
    assert torch.count_nonzero(first[3][:, rows]) == 0
    assert torch.count_nonzero(first[4][:, rows]) == 0
    assert torch.count_nonzero(second[3][:, rows]) > 0


# (text mask, image grid): masked tail and a masked token mid-prompt, on a
# packed total that also pads (5 + 8) and one that does not (5 + 9).
MASKS = [([1, 1, 1, 0, 0], (2, 4)), ([1, 0, 1, 1, 0], (3, 3)), ([1, 0, 1, 1, 1], (2, 4))]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("mask,grid", MASKS)
def test_a_padded_text_mask_is_applied_exactly_under_pure_ulysses(
    monkeypatch, comfy_ideogram4, mask, grid, batch
):
    """Stock's segment mask keeps real rows off the masked text tokens, which
    attend only each other and never reach the output. Leaving them out of the
    real rows' attention is the same math, so the latent is stock's to float32
    rounding (the masked keys add only zero terms to each real row's sums), and
    every kernel call sees exactly stock's unmasked keys. With no Linear under
    the shared nvfp4 scale, no real row reads the masked tokens, so no block
    runs their segment: one call per block (test_scale_rows_families pins the
    segment call where the scale wraps a Linear)."""
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    x, timesteps, context = _inputs(len(mask), grid, batch)
    attention_mask = torch.tensor([mask] * batch)
    expected = _stock_masked(model, x, timesteps, context, attention_mask)
    outputs, kernel, drops = _sharded(monkeypatch, model, x, timesteps, context,
                                      attention_mask=attention_mask)
    rows = grid[0] * grid[1] + len(mask)
    masked = [index for index, keep in enumerate(mask) if not keep]
    tail = list(range(rows, -(-rows // WORLD) * WORLD))
    assert all(drop == masked + tail for drop in drops)
    for rank in range(WORLD):  # each block: the real rows' call alone
        keys = [call[3].shape[1] for call in kernel.calls if call[0] == rank]
        assert keys == [rows - len(masked)] * len(model.layers), rank
    assert torch.equal(outputs[0], outputs[1])
    assert (outputs[0] - expected).abs().max().item() <= 1e-6
    # Dropping the mask instead (the behaviour this replaced) moves the latent.
    unmasked = _stock_masked(model, x, timesteps, context, None)
    assert (unmasked - expected).abs().max().item() > 1e-3


def test_a_padded_text_mask_refuses_on_ring_and_for_mixed_prompts(monkeypatch, comfy_ideogram4):
    """No row set can carry the mask on ring or hybrid, nor two prompts' masks
    in one call, so both refuse class P on every rank, with no kernel call."""
    from dgx_monarch.refusal import RefusalClass, parse_refusal_tag

    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    for batch, mask, pure, ring in ((1, [[1, 1, 0, 0]], False, 2),
                                    (2, [[1, 1, 0, 0], [1, 1, 1, 0]], True, 1)):
        x, timesteps, context = _inputs(4, (3, 3), batch)
        with pytest.raises(base.UnsupportedModelError) as caught:
            _sharded(monkeypatch, model, x, timesteps, context, pure_ulysses=pure,
                     ring_world=ring, attention_mask=torch.tensor(mask))
        tag = parse_refusal_tag(str(caught.value))
        assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS


# Ideogram 4.6 (ComfyUI 7f20a415). (text rows, image grid, reference latent
# sizes): each reference is a 16-channel latent, padded to even sides as stock
# pads it, one token per 2x2 cells. With references stock drops the prompt's
# last three tokens. None is the image-only call; [] passes no reference.
CASES46 = [
    (5, (2, 4), [(2, 2)]), (6, (3, 3), [(4, 2)]), (7, (2, 4), [(3, 3), (2, 2)]),
    (6, (2, 4), []), (None, (3, 3), [(2, 2)]),
]


def _require_46(ideogram) -> None:
    if not hasattr(ideogram, "ASSISTANT_PROMPT_TOKENS"):
        pytest.skip("this ComfyUI predates Ideogram 4.6 (7f20a415); the tests above cover its form")


def _model46(ops, ideogram):
    """Comfy's Ideogram 4.6 model at toy size: references of 4 * 16 channels."""
    torch.manual_seed(46)
    model = ideogram.Ideogram4Transformer2DModel(
        in_channels=16, num_layers=2, num_attention_heads=2, attention_head_dim=16,
        intermediate_size=64, adaln_dim=16, llm_features_dim=32, rope_theta=10000.0,
        mrope_section=(4, 2, 2), ref_in_channels=64, dtype=torch.float32, device="cpu",
        operations=ops.disable_weight_init)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            centre = 1.0 if "norm" in name else 0.0
            parameter.copy_(torch.randn_like(parameter) * 0.2 + centre)
    assert model.ref_latent_proj is not None and model.reference_latent_indicator is not None
    return model.eval()


def _inputs46(text_rows, grid, refs, batch):
    x, timesteps, context = _inputs(text_rows, grid, batch)
    generator = torch.Generator().manual_seed(4600 + batch)
    return x, timesteps, context, [torch.randn(batch, 16, *size, generator=generator)
                                   for size in refs]


def _packed_rows(text_rows, grid, refs) -> int:
    """Stock's packed rows: the trimmed text, the reference tokens, the image."""
    text = (text_rows or 0) - (3 if text_rows and refs else 0)
    return text + sum(-(-h // 2) * -(-w // 2) for h, w in refs) + grid[0] * grid[1]


def _masked_attention(q, k, v, mask):
    """`_attend` with comfy's mask applied before the softmax, over (B, L, H, D)."""
    q_h, k_h, v_h = (t.transpose(1, 2).to(torch.float64) for t in (q, k, v))
    scores = (q_h.unsqueeze(-2) * k_h.unsqueeze(-3)).sum(-1) / q_h.shape[-1] ** 0.5
    scores = (scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool
              else scores + mask.to(torch.float64))
    weights = torch.softmax(scores, dim=-1)
    return (weights.unsqueeze(-1) * v_h.unsqueeze(-3)).sum(-2).transpose(1, 2).to(q.dtype)


def _stock46(model, x, timesteps, context, refs, attention_mask=None):
    """Comfy's own `_forward` with references; unmasked calls are recorded."""
    calls = []

    def override(_func, q, k, v, heads, mask=None, **kwargs):
        assert kwargs.get("skip_reshape") is True
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, H, L, D) -> (B, L, H, D)
        if mask is None:
            calls.append((q.clone(), k.clone(), v.clone()))
            out = _attend(q, k, v)
        else:
            out = _masked_attention(q, k, v, mask)
        return out.reshape(out.shape[0], out.shape[1], -1)

    out = model._forward(x, timesteps, context, attention_mask=attention_mask,
                         transformer_options={"optimized_attention_override": override},
                         ref_latents=refs)
    return out, calls


def _sharded46(monkeypatch, model, x, timesteps, context, refs, *, pure_ulysses=True,
               ring_world=1, attention_mask=None):
    """`_sharded` with the references stock's model_base hands the forward."""
    kernel = _Kernel(WORLD)
    _install_stubs(monkeypatch, kernel, ring_world=ring_world)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    drops: list = []

    def attn(*args, **kwargs):
        drops.append(kwargs.get("drop_rows"))
        return dispatch(*args, **kwargs)

    models = [copy.deepcopy(model) for _ in range(WORLD)]
    for copied in models:
        Ideogram4Adapter().inject_usp(copied, InjectionContext(
            topology_sp=WORLD, usp_attention=attn, pure_ulysses=pure_ulysses))
    outputs: list = [None] * WORLD
    errors: list = [None] * WORLD

    def body(rank):
        try:
            _LOCAL.rank = rank
            outputs[rank] = models[rank]._forward(
                x, timesteps, context, attention_mask=attention_mask, transformer_options={},
                ref_latents=refs)
        except BaseException as exc:  # re-raised in the test body
            errors[rank] = exc
            kernel.fabric.barrier.abort()

    threads = [threading.Thread(target=body, args=(rank,)) for rank in range(WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=90)
    for error in errors:
        if error is not None:
            raise error
    return outputs, kernel, drops


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("text_rows,grid,refs", CASES46)
def test_ideogram46_every_kernel_sees_stock_operands_and_the_latent_is_stock(
    monkeypatch, comfy_ideogram4, text_rows, grid, refs, batch
):
    """Stock's construction on its own rows: the trimmed prompt, the reference
    tokens at their own grid positions, the reference indicator on every row.
    Each kernel call sees stock's keys, and the latent is stock's, bit for bit."""
    ops, ideogram = comfy_ideogram4
    _require_46(ideogram)
    model = _model46(ops, ideogram)
    rows = _packed_rows(text_rows, grid, refs)
    if _gemm_bits_follow_row_count(model, batch, rows):
        pytest.skip("this CPU's GEMM changes a row's bits with the row count, which is the "
                    "untreated block-Linear departure, not the construction under test")
    x, timesteps, context, latents = _inputs46(text_rows, grid, refs, batch)
    expected, stock_calls = _stock46(model, x, timesteps, context, latents)
    outputs, kernel, drops = _sharded46(monkeypatch, model, x, timesteps, context, latents)

    padded = rows % WORLD != 0
    local = -(-rows // WORLD)
    assert len(stock_calls) == len(model.layers)
    assert all(call[1].shape[1] == rows for call in stock_calls)
    for rank in range(WORLD):
        calls = [call[1:] for call in kernel.calls if call[0] == rank]
        assert len(calls) == len(stock_calls)
        for (entry, q, k, v), (stock_q, stock_k, stock_v) in zip(calls, stock_calls, strict=True):
            assert torch.equal(k, stock_k) and torch.equal(v, stock_v)
            if entry == "xfuser":
                stock_q = stock_q[:, rank * local:(rank + 1) * local]
            assert torch.equal(q, stock_q)
            assert entry == ("exact" if padded else "xfuser")
        assert outputs[rank].shape == expected.shape
        assert (outputs[rank] - expected).abs().max().item() == 0.0
    assert all(drop == list(range(rows, local * WORLD)) for drop in drops)
    if refs:
        # The negative control: the references move stock's latent, so the
        # equality above holds only because the forward carries them.
        without, _calls = _stock46(model, x, timesteps, context, None)
        assert (without - expected).abs().max().item() > 1e-3


# The Linears outside the blocks run replicated, before the shard and after the
# gather, so one GPU's kernels see stock's rows there only if each runs on
# stock's row set. A CPU whose GEMM gives a row the same bits at any row count
# cannot tell row sets apart through the latent, so the rows are pinned here.
_OUTER = ("input_proj", "llm_cond_proj", "ref_latent_proj", "final_layer.linear")


def _outer_rows(model, run) -> dict[str, list[tuple[int, ...]]]:
    """The input shape of every call to each outer Linear while ``run`` runs.

    The hooks sit on ``model`` before ``_sharded46`` copies it, so every rank's
    copy records into the same lists.
    """
    seen: dict[str, list[tuple[int, ...]]] = {}
    handles = []
    for name in _OUTER:
        module = model
        for part in name.split("."):
            module = getattr(module, part, None)
        if module is None:  # an Ideogram 4.0 model has no reference projection
            continue
        handles.append(module.register_forward_pre_hook(
            lambda _module, args, name=name: seen.setdefault(name, []).append(tuple(args[0].shape))))
    try:
        run()
    finally:
        for handle in handles:
            handle.remove()
    return seen


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("text_rows,grid,refs", [
    (5, (2, 4), None), (4, (3, 3), None), (None, (3, 3), None),
    (5, (2, 4), [(2, 2)]), (7, (2, 4), [(3, 3), (2, 2)]), (None, (3, 3), [(2, 2)]),
])
def test_every_linear_outside_the_blocks_runs_on_stocks_rows(
    monkeypatch, comfy_ideogram4, text_rows, grid, refs, batch
):
    """On every tree, each projection and the final layer see the rows the
    tree's own forward gives them: before 7f20a415 input_proj and the final
    layer take every packed row, from it each part its own rows."""
    ops, ideogram = comfy_ideogram4
    if refs is None:
        model = _model(ops, ideogram)
        x, timesteps, context = _inputs(text_rows, grid, batch)
        latents = None
    else:
        _require_46(ideogram)
        model = _model46(ops, ideogram)
        x, timesteps, context, latents = _inputs46(text_rows, grid, refs, batch)
    stock = _outer_rows(model, lambda: _stock46(model, x, timesteps, context, latents))
    sharded = _outer_rows(model, lambda: _sharded46(monkeypatch, model, x, timesteps, context,
                                                    latents))
    assert stock["input_proj"] and stock["final_layer.linear"]
    assert ("llm_cond_proj" in stock) == (text_rows is not None)
    assert ("ref_latent_proj" in stock) == bool(refs)
    assert sharded == {name: shapes * WORLD for name, shapes in stock.items()}


def _loop_calls(monkeypatch, model, run) -> dict[str, list[tuple]]:
    """Each prefetch call and each block's ``block_index``, in order, by thread.

    The prefetch queue does nothing on a CPU, so its calls are recorded
    instead. Stock runs on the test's thread and each rank on its own; the
    hooks and the layer numbers ride on ``model`` into each rank's copy.
    """
    import comfy.model_prefetch

    calls: dict[str, list[tuple]] = {}

    def note(entry):
        calls.setdefault(threading.current_thread().name, []).append(entry)

    for number, layer in enumerate(model.layers):
        layer.loop_number = number
    monkeypatch.setattr(comfy.model_prefetch, "make_prefetch_queue",
                        lambda queue, device, options: note(("make", len(queue))))
    monkeypatch.setattr(
        comfy.model_prefetch, "prefetch_queue_pop",
        lambda queue, device, module, dtype=None, **kwargs: note(
            ("pop", getattr(module, "loop_number", module), dtype, kwargs)))
    handles = [layer.register_forward_pre_hook(
        lambda _layer, _args, kwargs: note(
            ("block", kwargs["transformer_options"].get("block_index"))), with_kwargs=True)
        for layer in model.layers]
    try:
        run()
    finally:
        for handle in handles:
            handle.remove()
    return calls


def test_the_layer_loop_pops_stocks_prefetch_queue_and_names_each_block(
    monkeypatch, comfy_ideogram4
):
    """On every tree each rank's block loop makes the prefetch calls the
    tree's own loop makes, and hands each block the block_index it hands."""
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    x, timesteps, context = _inputs(5, (2, 4), 1)
    stock = _loop_calls(monkeypatch, model, lambda: _stock46(model, x, timesteps, context, None))
    sharded = _loop_calls(monkeypatch, model, lambda: _sharded46(
        monkeypatch, model, x, timesteps, context, None))
    (stock_calls,) = stock.values()
    assert [call for call in stock_calls if call[0] == "block"]
    assert len(sharded) == WORLD and all(calls == stock_calls for calls in sharded.values())


def test_ideogram4_on_the_new_tree_ignores_references_as_stock_does(monkeypatch, comfy_ideogram4):
    """An Ideogram 4.0 model has no reference projection: stock drops
    references without trimming the prompt, and so does the forward."""
    ops, ideogram = comfy_ideogram4
    _require_46(ideogram)
    model = _model(ops, ideogram)
    assert model.ref_latent_proj is None
    x, timesteps, context, latents = _inputs46(5, (2, 4), [(2, 2)], 1)
    expected, stock_calls = _stock46(model, x, timesteps, context, latents)
    assert stock_calls[0][1].shape[1] == 5 + 8
    if _gemm_bits_follow_row_count(model, 1, 5 + 8):
        pytest.skip("this CPU's GEMM changes a row's bits with the row count")
    outputs, _kernel, _drops = _sharded46(monkeypatch, model, x, timesteps, context, latents)
    assert all((out - expected).abs().max().item() == 0.0 for out in outputs)


# (prompt mask before the trim, image grid, references): a masked token kept by
# the trim, one on a packed total that pads, and masked tokens only in the
# trimmed tail, which leaves no masked row.
MASKS46 = [([1, 1, 0, 1, 1, 1, 1], (2, 4), [(2, 2)]),
           ([1, 0, 1, 1, 0, 1, 1, 1], (3, 3), [(4, 2)]),
           ([1, 1, 1, 1, 0, 0, 0], (2, 4), [(2, 2)])]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("mask,grid,refs", MASKS46)
def test_ideogram46_a_padded_text_mask_is_trimmed_and_applied_under_pure_ulysses(
    monkeypatch, comfy_ideogram4, mask, grid, refs, batch
):
    """Stock trims the mask with the prompt, then keeps real rows off the
    masked tokens. The forward names exactly the masked rows the trim keeps,
    and the latent is stock's to float32 rounding, as for Ideogram 4."""
    ops, ideogram = comfy_ideogram4
    _require_46(ideogram)
    model = _model46(ops, ideogram)
    x, timesteps, context, latents = _inputs46(len(mask), grid, refs, batch)
    attention_mask = torch.tensor([mask] * batch)
    expected, _calls = _stock46(model, x, timesteps, context, latents, attention_mask)
    outputs, kernel, drops = _sharded46(monkeypatch, model, x, timesteps, context, latents,
                                        attention_mask=attention_mask)
    rows = _packed_rows(len(mask), grid, refs)
    kept = mask[:-3]
    masked = [index for index, keep in enumerate(kept) if not keep]
    tail = list(range(rows, -(-rows // WORLD) * WORLD))
    assert all(drop == masked + tail for drop in drops)
    for rank in range(WORLD):
        keys = [call[3].shape[1] for call in kernel.calls if call[0] == rank]
        assert keys == [rows - len(masked)] * len(model.layers), rank
    assert torch.equal(outputs[0], outputs[1])
    assert (outputs[0] - expected).abs().max().item() <= 1e-6
    if masked:
        unmasked, _calls = _stock46(model, x, timesteps, context, latents, None)
        assert (unmasked - expected).abs().max().item() > 1e-3


def test_ideogram46_a_padded_ring_render_refuses(monkeypatch, comfy_ideogram4):
    """Ring cannot leave the pad row out with references either: class K."""
    ops, ideogram = comfy_ideogram4
    _require_46(ideogram)
    model = _model46(ops, ideogram)
    x, timesteps, context, latents = _inputs46(5, (2, 4), [(2, 2)], 1)
    assert _packed_rows(5, (2, 4), [(2, 2)]) % WORLD
    with pytest.raises(base.UnsupportedModelError) as caught:
        _sharded46(monkeypatch, model, x, timesteps, context, latents, pure_ulysses=False,
                   ring_world=2)
    assert_ring_pad_refusal(caught.value)
