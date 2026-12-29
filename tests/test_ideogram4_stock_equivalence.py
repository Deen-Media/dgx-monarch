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

The zero bound holds only where this CPU's GEMM gives a row the same bits on a
rank as in stock. A rank runs each block Linear on its shard's row count,
which the per-block Linears are not treated for, so a CPU that rounds with the
row count would fail these tests on the untreated departure rather than on the
one under test. Both sides hand every block Linear dense rows: the head gather
returns a rank its rows in a tensor of their own, and so does the stand-in
(tests/test_flux_pad_exclusion.py, ``_a_ranks_rows_back``), and each case
checks that no rank ran a Linear on a view. Each case logs the layout of every Linear
GEMM both forwards run and replays each block Linear on tensors laid out as
stock and as the rank handed them to it; where the bits differ on this host
the comparisons still hold the structure and every value within float
rounding, and their failure text names the Linear and the two layouts. The
masked cases keep a largest difference of their own on every host.
It skips where ComfyUI is not importable; the comfy-canary job runs it against
comfy master. comfy.cli_args parses argv on import, so the fixture forces
``--cpu``.
"""
from __future__ import annotations

import copy
import sys
import threading
from collections import Counter

import pytest
import torch

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from comfy_version_helpers import IDEOGRAM46_RELEASE, skip_or_fail, stock_module
from dgx_monarch.adapters import base
from dgx_monarch.adapters.base import InjectionContext
from dgx_monarch.adapters.pixeldit import Ideogram4Adapter
from gemm_layout_helpers import (
    Comparisons,
    Layout,
    a_gemm_of_one_row_at_a_time,
    a_gemm_of_these_rows_rounds_apart,
    a_gemm_per_batch_item_rounds_apart,
    assert_the_probe_tried_what_the_forward_ran,
    attributed,
    bits_differ,
    calling,
    counting,
    differing,
    forward_pairs,
    hand_back,
    in_a_view_torch_cannot_fold,
    largest_difference,
    shard,
)
from module_location_helpers import from_checkout
from pad_rows_comfy_helpers import assert_ring_pad_refusal, grant_ring_pad_waiver
from rank_thread_helpers import take_torch_thread_count
from test_flux_pad_exclusion import _LOCAL, _Fabric, _install_stubs, _rank

WORLD = 2
# (text rows, image grid); None is the unconditional model's image-only call.
# The packed total decides the pad: 4 + 8 and 5 + 9 divide two, 5 + 8 and
# 4 + 9 pad one row, and an image-only call pads when the grid is odd.
CASES = [
    (4, (2, 4)), (5, (2, 4)), (4, (3, 3)), (5, (3, 3)),
    (None, (2, 4)), (None, (3, 3)),
]
# Every comparison against stock that the cases below made, by how it was held,
# and what the probe measured on this host (the last test of the file reads it).
_HELD = Comparisons()


def _comfy_dir() -> str | None:
    path = optional_comfy_dir()
    return str(path) if path is not None else None


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy_ideogram4():
    """Import real `comfy.ops` and the Ideogram4 model, then put sys.modules back.

    The restore also drops modules the import pulled in from the checkout
    under other names, so later stub-based files find the namespace as it was.
    One intra-op thread keeps the CPU reductions on one schedule and the run light.
    """
    configured = comfy_dir_configured()
    comfy_dir = _comfy_dir()
    preserved = {name: module for name, module in sys.modules.items()
                 if _is_comfy_module(name)}
    for name in preserved:
        sys.modules.pop(name, None)
    path_before, argv_before = list(sys.path), list(sys.argv)
    threads_before = torch.get_num_threads()
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        sys.argv = ["pytest-ideogram4-stock-equivalence", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_dir):
                pytest.skip("no ComfyUI on sys.path (comfy-canary job covers it)")
            import comfy.options as options
            options.enable_args_parsing()
            ops = pytest.importorskip("comfy.ops")
            ideogram = stock_module("comfy.ldm.ideogram4.model")
        finally:
            sys.argv[:] = argv_before
        torch.set_num_threads(1)
        yield ops, ideogram
    finally:
        torch.set_num_threads(threads_before)
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or (comfy_dir is not None and from_checkout(module, comfy_dir))]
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
    # ComfyUI freezes every diffusion model's weights (comfy/model_base.py,
    # BaseModel.__init__: self.diffusion_model.requires_grad_(False)), and the
    # toy is frozen so that it is in the state the real model is in. torch
    # picks a Linear's GEMM by the weight too: with a weight that requires
    # grad it folds every input into one GEMM, in a copy, where a frozen one
    # runs a view it cannot fold as one GEMM per batch item. Both sides of
    # this model hand every Linear dense rows, so the freeze changes no GEMM
    # here; it keeps the logged layouts true of the kernel torch ran, which
    # the probe requires of any model it is handed.
    model.requires_grad_(False)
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
             attention_mask=None, gemm=None, rows_back=None):
    """The adapter's bound forward, one thread and one model copy per rank.
    ``gemm``, a GEMM log, is told each rank's model. ``rows_back``, which only
    a made-host test gives, is put on what the head gather hands a rank."""
    kernel = _Kernel(WORLD)
    _install_stubs(monkeypatch, kernel, ring_world=ring_world)
    if rows_back is not None:
        hand_back(monkeypatch, sys.modules, rows_back)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    drops: list = []

    def attn(*args, **kwargs):
        drops.append(kwargs.get("drop_rows"))
        return dispatch(*args, **kwargs)

    models = [copy.deepcopy(model) for _ in range(WORLD)]
    if gemm is not None:
        gemm.models.update(enumerate(models))
    for copied in models:
        Ideogram4Adapter().inject_usp(copied, InjectionContext(
            topology_sp=WORLD, usp_attention=attn, pure_ulysses=pure_ulysses))
    outputs: list = [None] * WORLD
    errors: list = [None] * WORLD

    def body(rank):
        take_torch_thread_count()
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


class _GemmLog:
    """The layout of every Linear GEMM the forwards run while it is open, by
    model ("stock" or the rank) and Linear path, in call order, held to every
    Linear module call they make. Open it before stock's forward, hand it to
    ``_sharded``, and read ``pairs`` once both forwards are done."""

    def __init__(self, monkeypatch, stock) -> None:
        self.models: dict = {"stock": stock}
        self._monkeypatch = monkeypatch
        self._seen: list = []
        self._called: Counter = Counter()
        self._originals = torch.nn.functional.linear, torch.nn.Linear.__call__
        # Every Linear reaches torch's GEMM through this name, so the log holds
        # the tensor each GEMM really ran on.
        monkeypatch.setattr(torch.nn.functional, "linear", counting(self._originals[0], self._seen))
        monkeypatch.setattr(torch.nn.Linear, "__call__",
                            calling(self._originals[1], self._called, threading.Lock()))

    def pairs(self, batch: int) -> dict[str, set[tuple[Layout, Layout]]]:
        """Closes the log. Each Linear path's (stock layout, rank layout) pairs,
        i-th call against i-th call, where the two differ."""
        self._monkeypatch.setattr(torch.nn.functional, "linear", self._originals[0])
        self._monkeypatch.setattr(torch.nn.Linear, "__call__", self._originals[1])
        assert len(self.models) == 1 + WORLD, "the sharded forward was not given this log"
        return forward_pairs(attributed(self._seen, batch, self.models, self._called), WORLD)


def _dense_pairs(model, batch, rows) -> dict[str, set[tuple[Layout, Layout]]]:
    """What the log shows of a case whose every block Linear gets dense rows on
    both sides: stock's on every row, a rank's on its padded shard."""
    local = shard(rows, WORLD)
    return {f"layers.{name}": {(Layout.dense(batch, rows, module.in_features),
                                Layout.dense(batch, local, module.in_features))}
            for name, module in _block_linears(model)}


def _block_linears(model) -> list:
    """The Linears the blocks run on a shard. The adaLN modulation reads the
    per-batch time conditioning, never a shard, so it is left out."""
    return [(name, module) for name, module in model.layers.named_modules()
            if isinstance(module, torch.nn.Linear) and "adaln_modulation" not in name]


def _gemm_bits_follow_row_count(model, batch, rows, ran=None) -> list[str]:
    """The block Linears whose rows this CPU's GEMM gives other bits on a rank
    than in stock, each with the two layouts; empty where there is none.

    Replays every Linear the blocks run on a shard at each (stock layout, rank
    layout) pair the forwards ran it at (``ran``, from the GEMM log), on the
    same padded split of the one packed stream the forward makes and on tensors
    laid out as each forward handed them over, in the grad mode the forwards ran
    in. It is held to those pairs: a pair it cannot try (a Linear outside the
    blocks at another layout on a rank, or rows that are no shard of the
    stream) fails by name. With no ``ran`` it tries dense rows at the stream's
    row count against the shard's, which is all a row count can say.
    """
    ran = _dense_pairs(model, batch, rows) if ran is None else ran
    generator = torch.Generator().manual_seed(rows)
    found: list[str] = []
    tried: dict[str, set] = {}
    for name, module in _block_linears(model):
        path = f"layers.{name}"
        for pair in sorted(ran.get(path, ())):
            stream = (pair[0].rows // batch, pair[1].rows // batch)
            if stream[0] == stream[1]:
                segments = None        # every row, in another layout
            elif stream == (rows, shard(rows, WORLD)):
                segments = (rows,)
            else:
                continue
            built = tried.setdefault(path, set())
            if bits_differ(module, pair, segments, batch, WORLD, generator, tried=built):
                found.append(differing(path, pair))
    assert_the_probe_tried_what_the_forward_ran(ran, tried)
    return found


def _measured(model, batch, rows, gemm) -> list[str]:
    """What the probe finds of a case on this host, from the case's own GEMM
    log, kept for the file's record. The log must show no Linear that a rank
    ran on a view where stock's input folds: the head gather hands a rank
    dense rows, in the library and in the stand-in, and the pack makes no
    view of its own ahead of a Linear."""
    ran = gemm.pairs(batch)
    assert not _views(ran), (
        "a rank ran a Linear on a view torch cannot fold where stock's rows fold",
        sorted(_views(ran)))
    found = _gemm_bits_follow_row_count(model, batch, rows, ran)
    _HELD.measured.update(found)
    return found


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("text_rows,grid", CASES)
def test_every_kernel_sees_stock_operands_and_the_latent_is_stock(
    monkeypatch, comfy_ideogram4, text_rows, grid, batch
):
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    rows = grid[0] * grid[1] + (text_rows or 0)
    x, timesteps, context = _inputs(text_rows, grid, batch)
    gemm = _GemmLog(monkeypatch, model)
    expected, stock_calls = _stock(model, x, timesteps, context)
    outputs, kernel, drops = _sharded(monkeypatch, model, x, timesteps, context, gemm=gemm)
    found = _measured(model, batch, rows, gemm)
    _assert_matches_stock(model, rows, expected, stock_calls, outputs, kernel, found, _HELD)
    # The pad is the tail of the one packed stream, and an even stream names none.
    assert all(drop == list(range(rows, -(-rows // WORLD) * WORLD)) for drop in drops)


def _assert_matches_stock(model, rows, expected, stock_calls, outputs, kernel, found,
                          held) -> None:
    """Every kernel call's q, k and v and the latent against stock's. Stock's
    bits hold unless a block Linear rounds a rank's rows apart on this CPU
    (``found``, from the probe); then every value holds within float rounding
    and the failure text says which Linear and layouts. ``held`` counts the
    comparisons of each kind."""
    exact = not found
    padded = rows % WORLD != 0
    local = -(-rows // WORLD)
    assert len(stock_calls) == len(model.layers)
    for rank in range(WORLD):
        calls = [call[1:] for call in kernel.calls if call[0] == rank]
        assert len(calls) == len(stock_calls)
        for (entry, q, k, v), (stock_q, stock_k, stock_v) in zip(calls, stock_calls, strict=True):
            assert tuple(k.shape) == tuple(stock_k.shape), "the kernel saw a key stock does not have"
            assert held.same(k, stock_k, exact) and held.same(v, stock_v, exact), found
            # A padded stream reaches the kernel on the full axis past its pad;
            # an even one keeps xfuser's own call with this rank's queries.
            if entry == "xfuser":
                stock_q = stock_q[:, rank * local:(rank + 1) * local]
            assert held.same(q, stock_q, exact), found
            assert entry == ("exact" if padded else "xfuser")
        assert outputs[rank].shape == expected.shape
        assert held.same(outputs[rank], expected, exact), found
        if exact:
            assert (outputs[rank] - expected).abs().max().item() == 0.0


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
    local = shard(rows, WORLD)
    zero_probe = model.layers[0].attention.qkv(
        torch.zeros(1, local, model.layers[0].attention.qkv.in_features))
    if torch.count_nonzero(zero_probe) == 0:
        assert torch.count_nonzero(first[3][:, rows]) == 0
        assert torch.count_nonzero(first[4][:, rows]) == 0
    else:
        # A synthetic row-drift host can shift exact zeros by a subnormal ULP.
        assert first[3][:, rows].abs().max().item() < 1e-30
        assert first[4][:, rows].abs().max().item() < 1e-30
    assert second[3][:, rows].abs().max().item() > 1e-4

    # Missing-pad control: dropping the named pad row under pure Ulysses restores stock.
    uly_outputs, uly_kernel, uly_drops = _sharded(monkeypatch, model, x, timesteps, context,
                                                  pure_ulysses=True, ring_world=1)
    assert uly_drops and all(drop == [rows] for drop in uly_drops)
    assert all(call[3].shape[1] == rows for call in uly_kernel.calls)
    assert torch.allclose(uly_outputs[0], expected, rtol=1e-4, atol=1e-5)


# (text mask, image grid): masked tail and a masked token mid-prompt, on a
# packed total that also pads (5 + 8) and one that does not (5 + 9).
MASKS = [([1, 1, 1, 0, 0], (2, 4)), ([1, 0, 1, 1, 0], (3, 3)), ([1, 0, 1, 1, 1], (2, 4))]
# The largest difference a masked latent may show from stock's. 1e-6 on every
# CPU whose GEMM gives a row the same bits on a rank as in stock. Where the
# probe finds a block Linear that does not, 1e-6 cannot hold: a GEMM that
# moves a rank's rows by two units in the last place moves these latents by
# up to 3e-6 (the made hosts below). There the bound is 1e-5, which that
# rounding stays inside and a latent scaled by 3e-5 does not.
_MASKED_BOUND = 1e-6
_MASKED_BOUND_WHERE_A_LINEAR_ROUNDS = 1e-5


def _masked_latent_is_stocks(held, latent, expected, found) -> bool:
    """A masked latent against stock's, to the bound this host calls for:
    ``found`` is what the probe found of the case. ``held`` counts it."""
    return held.same(latent, expected, not found, bound=_MASKED_BOUND,
                     loosened=_MASKED_BOUND_WHERE_A_LINEAR_ROUNDS)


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
    gemm = _GemmLog(monkeypatch, model)
    expected = _stock_masked(model, x, timesteps, context, attention_mask)
    outputs, kernel, drops = _sharded(monkeypatch, model, x, timesteps, context,
                                      attention_mask=attention_mask, gemm=gemm)
    rows = grid[0] * grid[1] + len(mask)
    found = _measured(model, batch, rows, gemm)
    masked = [index for index, keep in enumerate(mask) if not keep]
    tail = list(range(rows, -(-rows // WORLD) * WORLD))
    assert all(drop == masked + tail for drop in drops)
    for rank in range(WORLD):  # each block: the real rows' call alone
        keys = [call[3].shape[1] for call in kernel.calls if call[0] == rank]
        assert keys == [rows - len(masked)] * len(model.layers), rank
    assert torch.equal(outputs[0], outputs[1])
    # Within 1e-6 of stock; within 1e-5 only where a block Linear rounds a
    # rank's rows apart on this CPU (``found`` says which). Neither bound
    # takes a latent that is off by 3e-5 of itself.
    assert _masked_latent_is_stocks(_HELD, outputs[0], expected, found), found
    assert not _masked_latent_is_stocks(Comparisons(), outputs[0] * (1.0 + 3e-5), expected, found)
    # Dropping the mask instead (the behaviour this replaced) moves the latent,
    # by far more than either bound takes.
    unmasked = _stock_masked(model, x, timesteps, context, None)
    assert largest_difference(unmasked, expected) > 1e-3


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
        # The tests above cover the form of an older ComfyUI.
        skip_or_fail(ideogram, "Ideogram 4.6 (ASSISTANT_PROMPT_TOKENS)", IDEOGRAM46_RELEASE)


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
    # Frozen as ComfyUI freezes every diffusion model's weights
    # (comfy/model_base.py, BaseModel.__init__), for the reason `_model` gives:
    # the toy is in the state the real model is in, and the probe refuses one
    # that is not.
    model.requires_grad_(False)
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
               ring_world=1, attention_mask=None, gemm=None, rows_back=None, world=WORLD):
    """`_sharded` with the references stock's model_base hands the forward."""
    kernel = _Kernel(world)
    _install_stubs(monkeypatch, kernel, ring_world=ring_world)
    monkeypatch.setattr(
        sys.modules["xfuser.core.distributed"],
        "get_ulysses_parallel_world_size",
        lambda: world // ring_world,
        raising=False,
    )
    if rows_back is not None:
        hand_back(monkeypatch, sys.modules, rows_back)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    drops: list = []

    def attn(*args, **kwargs):
        drops.append(kwargs.get("drop_rows"))
        return dispatch(*args, **kwargs)

    models = [copy.deepcopy(model) for _ in range(world)]
    if gemm is not None:
        gemm.models.update(enumerate(models))
    for copied in models:
        Ideogram4Adapter().inject_usp(copied, InjectionContext(
            topology_sp=world, usp_attention=attn, pure_ulysses=pure_ulysses))
    outputs: list = [None] * world
    errors: list = [None] * world

    def body(rank):
        take_torch_thread_count()
        try:
            _LOCAL.rank = rank
            outputs[rank] = models[rank]._forward(
                x, timesteps, context, attention_mask=attention_mask, transformer_options={},
                ref_latents=refs)
        except BaseException as exc:  # re-raised in the test body
            errors[rank] = exc
            kernel.fabric.barrier.abort()

    threads = [threading.Thread(target=body, args=(rank,)) for rank in range(world)]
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
    x, timesteps, context, latents = _inputs46(text_rows, grid, refs, batch)
    gemm = _GemmLog(monkeypatch, model)
    expected, stock_calls = _stock46(model, x, timesteps, context, latents)
    outputs, kernel, drops = _sharded46(monkeypatch, model, x, timesteps, context, latents,
                                        gemm=gemm)
    found = _measured(model, batch, rows, gemm)
    assert all(call[1].shape[1] == rows for call in stock_calls)
    _assert_matches_stock(model, rows, expected, stock_calls, outputs, kernel, found, _HELD)
    assert all(drop == list(range(rows, -(-rows // WORLD) * WORLD)) for drop in drops)
    if refs:
        # The negative control: the references move stock's latent, so the
        # equality above holds only because the forward carries them.
        without, _calls = _stock46(model, x, timesteps, context, None)
        assert (without - expected).abs().max().item() > 1e-3
        assert not Comparisons().same(without, expected, False)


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
    tree's own loop makes. With the 4.6 form it hands each block its index as
    block_index, which the tree's own loop does since ComfyUI 0.49.0; before that
    ComfyUI hands none, and with the older form neither do the ranks."""
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    x, timesteps, context = _inputs(5, (2, 4), 1)
    stock = _loop_calls(monkeypatch, model, lambda: _stock46(model, x, timesteps, context, None))
    sharded = _loop_calls(monkeypatch, model, lambda: _sharded46(
        monkeypatch, model, x, timesteps, context, None))
    (stock_calls,) = stock.values()
    given = [call[1] for call in stock_calls if call[0] == "block"]
    layers = list(range(len(model.layers)))
    assert given in (layers, [None] * len(layers))
    numbers = iter(layers)
    named = ([("block", next(numbers)) if call[0] == "block" else call for call in stock_calls]
             if hasattr(ideogram, "ASSISTANT_PROMPT_TOKENS") else stock_calls)
    assert len(sharded) == WORLD and all(calls == named for calls in sharded.values())


def test_ideogram4_on_the_new_tree_ignores_references_as_stock_does(monkeypatch, comfy_ideogram4):
    """An Ideogram 4.0 model has no reference projection: stock drops
    references without trimming the prompt, and so does the forward."""
    ops, ideogram = comfy_ideogram4
    _require_46(ideogram)
    model = _model(ops, ideogram)
    assert model.ref_latent_proj is None
    x, timesteps, context, latents = _inputs46(5, (2, 4), [(2, 2)], 1)
    gemm = _GemmLog(monkeypatch, model)
    expected, stock_calls = _stock46(model, x, timesteps, context, latents)
    assert stock_calls[0][1].shape[1] == 5 + 8
    outputs, _kernel, _drops = _sharded46(monkeypatch, model, x, timesteps, context, latents,
                                          gemm=gemm)
    found = _measured(model, 1, 5 + 8, gemm)
    assert all(_HELD.same(out, expected, not found) for out in outputs), found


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
    gemm = _GemmLog(monkeypatch, model)
    expected, _calls = _stock46(model, x, timesteps, context, latents, attention_mask)
    outputs, kernel, drops = _sharded46(monkeypatch, model, x, timesteps, context, latents,
                                        attention_mask=attention_mask, gemm=gemm)
    rows = _packed_rows(len(mask), grid, refs)
    found = _measured(model, batch, rows, gemm)
    kept = mask[:-3]
    masked = [index for index, keep in enumerate(kept) if not keep]
    tail = list(range(rows, -(-rows // WORLD) * WORLD))
    assert all(drop == masked + tail for drop in drops)
    for rank in range(WORLD):
        keys = [call[3].shape[1] for call in kernel.calls if call[0] == rank]
        assert keys == [rows - len(masked)] * len(model.layers), rank
    assert torch.equal(outputs[0], outputs[1])
    # Within 1e-6 of stock; within 1e-5 only where a block Linear rounds a
    # rank's rows apart on this CPU (``found`` says which). Neither bound
    # takes a latent that is off by 3e-5 of itself.
    assert _masked_latent_is_stocks(_HELD, outputs[0], expected, found), found
    assert not _masked_latent_is_stocks(Comparisons(), outputs[0] * (1.0 + 3e-5), expected, found)
    if masked:
        unmasked, _calls = _stock46(model, x, timesteps, context, latents, None)
        assert (unmasked - expected).abs().max().item() > 1e-3


def test_ideogram46_a_padded_ring_render_refuses(monkeypatch, comfy_ideogram4):
    """Ring cannot leave the pad row out with references either: class K naming
    trimmed text, reference and image row contributions, while preserving head
    constraints, ring_pad waiver behavior, and class P for masked ring/hybrid."""
    from dgx_monarch.refusal import RefusalClass, parse_refusal_tag

    ops, ideogram = comfy_ideogram4
    _require_46(ideogram)
    model = _model46(ops, ideogram)

    # 7 input text - 3 assistant = 4 trimmed text, 1 reference (2x2), 8 image (2x4) = 13 at degree 4.
    x, timesteps, context, one_ref = _inputs46(7, (2, 4), [(2, 2)], 1)
    assert _packed_rows(7, (2, 4), [(2, 2)]) == 13
    with pytest.raises(base.UnsupportedModelError) as caught:
        _sharded46(monkeypatch, model, x, timesteps, context, one_ref,
                   pure_ulysses=False, ring_world=2, world=4)
    assert_ring_pad_refusal(caught.value)
    text = str(caught.value)
    assert "divisible by 4" in text, text
    assert "current packed stream: 4 trimmed text + 1 reference + 8 image = 13" in text, text
    assert "2 attention heads do not split 4 ways" in text, text
    assert "render on 2 machines with uly2" in text and "topology 'single'" in text, text

    # 4 reference tokens (both single 4x4 and four 2x2 latents) give 4 + 4 + 8 = 16, divisible by 4.
    for refs_spec in ([(4, 4)], [(2, 2), (2, 2), (2, 2), (2, 2)]):
        assert _packed_rows(7, (2, 4), refs_spec) == 16
        x_div, ts_div, ctx_div, lat_div = _inputs46(7, (2, 4), refs_spec, 1)
        outputs, _kernel, drops = _sharded46(
            monkeypatch, model, x_div, ts_div, ctx_div, lat_div,
            pure_ulysses=False, ring_world=2, world=4,
        )
        assert all(drop == [] for drop in drops)
        assert all(torch.equal(outputs[0], out) for out in outputs[1:])

    # Image-only call with a reference names reference and image rows without claiming trimmed text.
    x_img, ts_img, ctx_img, img_ref = _inputs46(None, (3, 3), [(2, 2)], 1)
    assert _packed_rows(None, (3, 3), [(2, 2)]) == 10
    with pytest.raises(base.UnsupportedModelError) as img_caught:
        _sharded46(monkeypatch, model, x_img, ts_img, ctx_img, img_ref,
                   pure_ulysses=False, ring_world=2, world=4)
    assert_ring_pad_refusal(img_caught.value)
    img_text = str(img_caught.value)
    assert "divisible by 4" in img_text, img_text
    assert "current packed stream: 1 reference + 9 image = 10" in img_text and "trimmed text" not in img_text, img_text

    # Independent head-divisibility refusal remains class P at inject time for uly4 on 2 heads.
    x_head, ts_head, ctx_head, lat_head = _inputs46(7, (2, 4), [(4, 4)], 1)
    with pytest.raises(base.UnsupportedModelError) as head_err:
        _sharded46(
            monkeypatch, model, x_head, ts_head, ctx_head, lat_head,
            pure_ulysses=True, ring_world=1, world=4,
        )
    head_tag = parse_refusal_tag(str(head_err.value))
    assert head_tag is not None and head_tag.refusal_class is RefusalClass.PHYSICS

    # Unmasked padded ring proceeds under an explicit ring_pad waiver, while a nontrivial
    # masked prompt on ring/hybrid still refuses class P even with ring_pad waived.
    with monkeypatch.context() as waived:
        grant_ring_pad_waiver(waived)
        waived_out, _kernel, waived_drops = _sharded46(
            waived, model, x, timesteps, context, one_ref,
            pure_ulysses=False, ring_world=2, world=4,
        )
        assert waived_drops and all(drop == [13, 14, 15] for drop in waived_drops)
        assert all(torch.equal(waived_out[0], out) for out in waived_out[1:])
        masked = torch.tensor([[1, 1, 0, 1, 1, 1, 1]])
        with pytest.raises(base.UnsupportedModelError) as masked_caught:
            _sharded46(
                waived, model, x, timesteps, context, one_ref,
                pure_ulysses=False, ring_world=2, world=4, attention_mask=masked,
            )
        tag = parse_refusal_tag(str(masked_caught.value))
        assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
        assert not tag.waivable


@pytest.mark.parametrize("text_rows,grid", [(5, (2, 4)), (None, (3, 3))])
def test_a_gemm_that_rounds_a_view_apart_holds_the_latent_to_rounding(
    monkeypatch, comfy_ideogram4, text_rows, grid
):
    """The log and the probe see a view wherever one comes from. No exchange
    hands a rank a view, so this test hands one over itself: at batch 2 each
    rank gets its attention rows back as the first rows of a longer axis,
    which torch cannot fold into one GEMM, where stock's input folds. A GEMM
    that rounds such a view apart then moves a rank's values by float rounding
    whatever the pack does. The log shows the view, the probe replays that
    Linear on it and finds the difference, and the latent holds within
    rounding and the reason names the Linear and the view. A probe of dense
    rows of the shard's count learns nothing of this host: it finds what the
    CPU's own GEMM gives it, and no more."""
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    rows = grid[0] * grid[1] + (text_rows or 0)
    x, timesteps, context = _inputs(text_rows, grid, 2)
    of_dense_rows_on_this_cpu = _gemm_bits_follow_row_count(model, 2, rows)
    monkeypatch.setattr(torch.nn.functional, "linear",
                        a_gemm_per_batch_item_rounds_apart(torch.nn.functional.linear))
    assert _gemm_bits_follow_row_count(model, 2, rows) == of_dense_rows_on_this_cpu
    gemm = _GemmLog(monkeypatch, model)
    expected, stock_calls = _stock(model, x, timesteps, context)
    outputs, kernel, _drops = _sharded(monkeypatch, model, x, timesteps, context, gemm=gemm,
                                       rows_back=in_a_view_torch_cannot_fold)
    ran = gemm.pairs(2)
    found = _gemm_bits_follow_row_count(model, 2, rows, ran)
    assert _views(ran) == {f"layers.{index}.attention.o" for index in range(len(model.layers))}
    for path in _views(ran):
        assert any(text.startswith(f"{path}: ") and text.endswith("for each of 2 batch items)")
                   for text in found), found
    held = Comparisons()
    _assert_matches_stock(model, rows, expected, stock_calls, outputs, kernel, found, held)
    assert held.rounded and not held.exact


def _views(ran: dict) -> set[str]:
    """The Linears a rank ran on a view torch cannot fold where stock's input folds."""
    return {path for path, pairs in ran.items() for stock, rank in pairs
            if stock.folds and not rank.folds}


@pytest.mark.parametrize("text_rows,grid", [(5, (2, 4)), (None, (3, 3))])
def test_a_gemm_of_one_row_at_a_time_loosens_no_comparison(
    monkeypatch, comfy_ideogram4, text_rows, grid
):
    """The other way round, on any CPU: with every Linear's rows run as GEMMs
    of one row each, no row count and no layout reaches a row's bits. On the
    same padded batch 2 cases, with the same view handed to each rank by the
    test, so that views stand against stock's folded rows, the probe finds no
    Linear, and no comparison is loosened for a difference that is not there:
    each one is held to stock's bits."""
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    rows = grid[0] * grid[1] + (text_rows or 0)
    x, timesteps, context = _inputs(text_rows, grid, 2)
    monkeypatch.setattr(torch.nn.functional, "linear",
                        a_gemm_of_one_row_at_a_time(torch.nn.functional.linear))
    gemm = _GemmLog(monkeypatch, model)
    expected, stock_calls = _stock(model, x, timesteps, context)
    outputs, kernel, _drops = _sharded(monkeypatch, model, x, timesteps, context, gemm=gemm,
                                       rows_back=in_a_view_torch_cannot_fold)
    ran = gemm.pairs(2)
    assert _views(ran) == {f"layers.{index}.attention.o" for index in range(len(model.layers))}
    found = _gemm_bits_follow_row_count(model, 2, rows, ran)
    assert not found
    held = Comparisons()
    _assert_matches_stock(model, rows, expected, stock_calls, outputs, kernel, found, held)
    assert held.exact and not held.rounded


def _a_view_rounds_apart(linear, _rows):
    return a_gemm_per_batch_item_rounds_apart(linear)


def _a_ranks_row_count_rounds_apart(linear, rows):
    return a_gemm_of_these_rows_rounds_apart(linear, {rows})


def _one_row_at_a_time(linear, _rows):
    return a_gemm_of_one_row_at_a_time(linear)


# (the host's GEMM, what the test puts on a rank's rows back from the head
# gather, whether the probe must find a Linear on that host, the batches the
# host is one at). A view of one batch item folds into one GEMM, so at batch 1
# the first host would round nothing and leave the CPU's own GEMM to answer.
_MADE_HOSTS = {
    "a view rounds apart": (_a_view_rounds_apart, in_a_view_torch_cannot_fold, True, (2,)),
    "a rank's row count rounds apart": (_a_ranks_row_count_rounds_apart, None, True, (1, 2)),
    "one row at a time": (_one_row_at_a_time, in_a_view_torch_cannot_fold, False, (1, 2)),
}
_MADE_HOST_CASES = [(host, batch) for host, made in _MADE_HOSTS.items() for batch in made[3]]


@pytest.mark.parametrize("host,batch", _MADE_HOST_CASES)
@pytest.mark.parametrize("mask,grid", MASKS)
def test_a_made_host_holds_the_masked_latent_to_its_own_bound(
    monkeypatch, comfy_ideogram4, mask, grid, host, batch
):
    """The masked cases at batch 1 and 2 on each made host, on any CPU. A host
    that rounds a rank's rows apart, in a view the test hands over or at the
    rank's row count, moves the latent past 1e-6 whatever the pack does; the
    probe finds the Linear, and the latent is then held to 1e-5 and to no
    more. A host that runs each row alone loosens nothing, at either batch,
    and the latent keeps 1e-6. So a departure of the masked path that is
    larger than 1e-6 fails here on any CPU, whatever bound the CPU's own GEMM
    gives the plain masked test."""
    gemm_of, rows_back, rounds, _batches = _MADE_HOSTS[host]
    ops, ideogram = comfy_ideogram4
    model = _model(ops, ideogram)
    rows = grid[0] * grid[1] + len(mask)
    x, timesteps, context = _inputs(len(mask), grid, batch)
    attention_mask = torch.tensor([mask] * batch)
    monkeypatch.setattr(torch.nn.functional, "linear",
                        gemm_of(torch.nn.functional.linear, batch * shard(rows, WORLD)))
    gemm = _GemmLog(monkeypatch, model)
    expected = _stock_masked(model, x, timesteps, context, attention_mask)
    outputs, _kernel, _drops = _sharded(monkeypatch, model, x, timesteps, context,
                                        attention_mask=attention_mask, gemm=gemm,
                                        rows_back=rows_back)
    found = _gemm_bits_follow_row_count(model, batch, rows, gemm.pairs(batch))
    assert bool(found) is rounds, found
    held = Comparisons()
    assert _masked_latent_is_stocks(held, outputs[0], expected, found), (
        found, largest_difference(outputs[0], expected))
    assert (held.rounded, held.exact) == ((1, 0) if rounds else (0, 1))
    # The bound in force on this host still refuses a latent off by 3e-5 of itself.
    assert not _masked_latent_is_stocks(Comparisons(), outputs[0] * (1.0 + 3e-5), expected, found)


@pytest.mark.parametrize("host,batch", _MADE_HOST_CASES)
@pytest.mark.parametrize("mask,grid,refs", MASKS46)
def test_a_made_host_holds_the_masked_ideogram46_latent_to_its_own_bound(
    monkeypatch, comfy_ideogram4, mask, grid, refs, host, batch
):
    """`test_a_made_host_holds_the_masked_latent_to_its_own_bound` for
    Ideogram 4.6, whose reference rows sit between the text and the image."""
    gemm_of, rows_back, rounds, _batches = _MADE_HOSTS[host]
    ops, ideogram = comfy_ideogram4
    _require_46(ideogram)
    model = _model46(ops, ideogram)
    rows = _packed_rows(len(mask), grid, refs)
    x, timesteps, context, latents = _inputs46(len(mask), grid, refs, batch)
    attention_mask = torch.tensor([mask] * batch)
    monkeypatch.setattr(torch.nn.functional, "linear",
                        gemm_of(torch.nn.functional.linear, batch * shard(rows, WORLD)))
    gemm = _GemmLog(monkeypatch, model)
    expected, _calls = _stock46(model, x, timesteps, context, latents, attention_mask)
    outputs, _kernel, _drops = _sharded46(monkeypatch, model, x, timesteps, context, latents,
                                          attention_mask=attention_mask, gemm=gemm,
                                          rows_back=rows_back)
    found = _gemm_bits_follow_row_count(model, batch, rows, gemm.pairs(batch))
    assert bool(found) is rounds, found
    held = Comparisons()
    assert _masked_latent_is_stocks(held, outputs[0], expected, found), (
        found, largest_difference(outputs[0], expected))
    assert (held.rounded, held.exact) == ((1, 0) if rounds else (0, 1))
    assert not _masked_latent_is_stocks(Comparisons(), outputs[0] * (1.0 + 3e-5), expected, found)


def test_a_host_whose_gemm_keeps_its_bits_held_every_comparison_to_its_own_bound():
    """The loosening is for a host whose GEMM gives a row other bits at a rank's
    layout, and for nothing else. Where the probe measured no such Linear in
    any case that ran before this test (it is the last of the file), every
    comparison those cases made held its own bound, stock's bits or the masked
    cases' 1e-6, and none was held to the wider rounding bound. Where the probe
    did measure one, the test skips and says which, so a run's summary shows
    that the host took the loosened comparisons."""
    if _HELD.measured:
        pytest.skip(f"this host's GEMM gives a row other bits at a rank's layout, so "
                    f"{_HELD.rounded} comparisons held to float rounding and {_HELD.exact} to "
                    f"their own bound; first of {len(_HELD.measured)}: {min(_HELD.measured)}")
    if not _HELD.exact and not _HELD.rounded:
        pytest.skip("no real-ComfyUI case of this file ran before this test")
    assert _HELD.rounded == 0, (
        "comparisons were held to float rounding though the probe measured nothing", _HELD.rounded)
