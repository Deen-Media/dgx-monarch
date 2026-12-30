"""Real ComfyUI Boogu: the two-rank pure-Ulysses forward produces exactly the stock output.

This builds ComfyUI's own ``BooguTransformer2DModel`` at toy size (float32,
GQA kept, one refiner layer per stage, two double and two single blocks), runs
its stock forward once, then runs the adapter's sharded forward on two rank
threads through the real ``base.make_usp_attention`` dispatch and full-axis
call. Only the collectives are stubbed (the fabric of
tests/test_flux_pad_exclusion.py), and the stub hands each rank every query
row, as Ulysses does.

The kernel is pinned to comfy's SDPA attention on both sides, because the CPU
default (sub-quadratic) picks its chunk size from free memory. The harness
kernel undoes the adapter's K/V head expansion and calls SDPA exactly as stock
does, with ``enable_gqa`` and the K/V heads stock passes, so whether a GQA
flash kernel equals an expanded one is a hardware question this file does not
answer. It does show that every attention call receives stock's q, k and v, in
stock's order, with no pad row, and the output equals stock's with a largest
absolute difference of 0.0. That bit equality holds only where this CPU's GEMM
gives a row the same bits on a rank as in stock, and a rank does not run a
Linear as stock does: it runs fewer rows. The exchange hands a rank dense
rows, as the real one does (tests/test_flux_pad_exclusion.py,
``_a_ranks_rows_back``), so no rank runs a view where stock runs dense rows.
The model's own code makes views on both sides: its double block slices the
joint attention output into instruct and image rows and runs a Linear on each
slice, so at batch 2 stock and a rank both run the image rows' Linear as one
GEMM per batch item, stock at all the image rows and a rank at its share,
where dense rows would run as one GEMM over every row. Where a rank's share
is one row, as at this file's smallest grid and at no render's size, its view
folds into one GEMM while stock's does not (tests/gemm_layout_helpers.py). A
precondition checks it per case and per Linear, on tensors laid out exactly as
each forward handed them to that Linear, and where it fails (an x86 BLAS, or
oneDNN off) the comparisons behind that Linear's part still hold the structure
and every value within float rounding, and their failure text names the Linear
and the two layouts. Each case logs the layout of every GEMM both forwards run
(shape and strides, so the row count, the batch and whether the input folds),
holds that log to every Linear call both forwards make (path and count, from a
call counter apart from the GEMM patch), and holds the precondition to exactly
those layouts, Linear by Linear. Boogu takes no guidance input, and
ComfyUI publishes no text mask when every token is real; a partial mask fails
the ``num_tokens`` guard before any shard, so neither is a case here.

ComfyUI imports from ``COMFYUI_DIR`` (default ``~/ComfyUI``); the file skips
where it is not importable. comfy.cli_args parses argv on import, so the
fixture forces ``--cpu``.
"""
from __future__ import annotations

import sys
import threading
from collections import Counter

import pytest
import torch

import test_flux_pad_exclusion as flux_harness
from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from comfy_version_helpers import stock_module
from dgx_monarch.adapters import boogu_ulysses, chroma_text
from dgx_monarch.adapters.base import (
    USP_ATTENTION_OVERRIDE_ATTR,
    InjectionContext,
    UnsupportedModelError,
    make_usp_attention,
)
from dgx_monarch.adapters.boogu import BooguAdapter
from gemm_layout_helpers import (
    Comparisons,
    Layout,
    a_gemm_of_one_row_at_a_time,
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
    shard,
)
from pad_rows_comfy_helpers import assert_ring_pad_refusal, grant_ring_pad_waiver
from rank_thread_helpers import take_torch_thread_count
from test_boogu_ulysses_order import SHAPES
from test_flux_pad_exclusion import _LOCAL, _a_ranks_rows_back, _Harness, _install_stubs, _rank

WORLD = 2
HEADS, KV_HEADS, HIDDEN, FEATURES, CHANNELS = 4, 2, 32, 16, 4
# Every comparison against stock that the cases below made with the real probe,
# by how it was held, and what the probe measured on this host (the last test
# of the file reads it).
_HELD = Comparisons()


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy():
    """Import real comfy ops, Boogu and attention, then undo it."""
    configured = comfy_dir_configured()
    comfy_path = optional_comfy_dir()
    comfy_dir = str(comfy_path) if comfy_path is not None else None
    preserved = {n: m for n, m in sys.modules.items() if _is_comfy_module(n)}
    for name in preserved:
        sys.modules.pop(name, None)
    original_path = list(sys.path)
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    original_argv = sys.argv
    try:
        sys.argv = ["pytest-boogu-exactness", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_dir):
                pytest.skip("no ComfyUI on sys.path (comfy-canary job covers it)")
            import comfy.options as options
            options.enable_args_parsing()
            ops = pytest.importorskip("comfy.ops")
            boogu = stock_module("comfy.ldm.boogu.model")
            attention = stock_module("comfy.ldm.modules.attention")
        finally:
            sys.argv = original_argv
        yield ops, boogu, attention
    finally:
        for name in [n for n in sys.modules if _is_comfy_module(n)]:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        sys.path[:] = original_path


@pytest.fixture
def one_thread():
    """Keep the CPU light and every GEMM on one partition."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _model(comfy, state=None):
    ops, boogu, _attention = comfy
    model = boogu.BooguTransformer2DModel(
        patch_size=2, in_channels=CHANNELS, hidden_size=HIDDEN, num_layers=2,
        num_double_stream_layers=2, num_refiner_layers=1, num_attention_heads=HEADS,
        num_kv_heads=KV_HEADS, multiple_of=16, axes_dim_rope=(2, 2, 4), axes_lens=(64, 64, 64),
        instruction_feat_dim=FEATURES, timestep_scale=1000.0, dtype=torch.float32,
        device="cpu", operations=ops.disable_weight_init)
    if state is None:
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, std=0.2)
    else:
        model.load_state_dict(state)
    # ComfyUI freezes every diffusion model's weights (comfy/model_base.py,
    # BaseModel.__init__: self.diffusion_model.requires_grad_(False)), and the
    # toy is frozen so that it is in the state the real model is in. torch
    # picks a Linear's GEMM by the weight too: a frozen one runs a view it
    # cannot fold as one GEMM per batch item, and one that requires grad folds
    # every input into one GEMM, in a copy. This model's double block hands
    # its own Linears such views (slices of the joint attention output), in
    # stock and on a rank alike, so only a frozen toy runs the GEMMs the real
    # model runs there. It also keeps autograd off every rank's thread, which
    # a no_grad on this one cannot.
    model.requires_grad_(False)
    return model


def _sdpa(comfy):
    attention = comfy[2].attention_pytorch
    return getattr(attention, "__wrapped__", attention)


class _ComfyHarness(_Harness):
    """The flux fabric with comfy's SDPA as the kernel, recording its operands."""

    def __init__(self, world, sdpa):
        super().__init__(world, strict=False)
        self.sdpa = sdpa
        self.operands: dict[int, list] = {rank: [] for rank in range(world)}
        self.rows_back = None   # only a made-host test sets it (see _run)

    def attend(self, entry, q, k, v):
        """(B, L, H, D) over the whole axis, K and V expanded to the query heads."""
        repeats = q.shape[2] // KV_HEADS
        k_kv, v_kv = (t[:, :, ::repeats].contiguous() for t in (k, v))
        assert torch.equal(k, k_kv.repeat_interleave(repeats, dim=2))
        assert torch.equal(v, v_kv.repeat_interleave(repeats, dim=2))
        q_h, k_h, v_h = (t.transpose(1, 2) for t in (q, k_kv, v_kv))
        self.operands[_rank()].append((entry, q_h, k_h, v_h))
        out = self.sdpa(q_h, k_h, v_h, q_h.shape[1], None, skip_reshape=True,
                        skip_output_reshape=True, enable_gqa=True)
        return out.transpose(1, 2)


class _WholeAxisUSP:
    """xfuser's own Ulysses call as each rank sees it: every query row
    against every key, then this rank's rows back."""

    ulysses_pg = ring_pg = attn_type = attn_processor = None
    q_descale = k_descale = v_descale = None

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __call__(self, attn, q_l, k_l, v_l, **kwargs):
        harness = flux_harness._ACTIVE
        q, k, v = (torch.cat(harness.fabric.exchange(t), dim=1) for t in (q_l, k_l, v_l))
        # This rank's rows in a tensor of their own, as the real head gather
        # returns them (yunchang/comm/all_to_all.py, lines 65 and 100 in 0.6.4;
        # the pack reshapes what it gets, adapters/base.py: ``out.reshape(b,
        # -1, h * d)``), never a slice of the whole axis: see _a_ranks_rows_back.
        back = _a_ranks_rows_back(harness.attend("xfuser", q, k, v), harness.world, _rank())
        return back if harness.rows_back is None else harness.rows_back(back)

    @staticmethod
    def ring_attn_fn(q, k, v, **kwargs):
        return flux_harness._ACTIVE.attend("exact", q, k, v)


def _recorder(sdpa, calls):
    """The override stock and the replicated caption refiner run through."""
    def override(func, q, k, v, heads, mask=None, **kwargs):
        calls[_rank()].append(("comfy", q, k, v))
        return sdpa(q, k, v, heads, mask, skip_reshape=kwargs.get("skip_reshape", False),
                    enable_gqa=kwargs.get("enable_gqa", False))
    # The rank calls ride the pack's own hook, so the sharded forward keeps it.
    setattr(override, USP_ATTENTION_OVERRIDE_ATTR, True)
    return override


def _inputs(text_rows, grid, refs, batch):
    generator = torch.Generator().manual_seed(1000 * batch + 10 * text_rows + len(refs))
    x = torch.randn(batch, CHANNELS, 2 * grid[0], 2 * grid[1], generator=generator)
    context = torch.randn(batch, text_rows, FEATURES, generator=generator)
    timesteps = torch.rand(batch, generator=generator)
    # Each reference is one latent row of `count` patches.
    ref_latents = [torch.randn(batch, CHANNELS, 2, 2 * count, generator=generator)
                   for count in refs] or None
    return x, timesteps, context, ref_latents


def _run(monkeypatch, comfy, text_rows, grid, refs, batch, *, pure_ulysses=True, prepare=None,
         ring_world=1, gemm_log=None, rows_back=None):
    """Stock's forward, then the two-rank sharded one. ``gemm_log``, when given, is
    filled with the input layout of every Linear GEMM each forward ran, by model
    ("stock" or the rank) and path, in call order, and the log is held to every
    Linear module call both forwards made. ``rows_back``, which only a made-host
    test gives, is put on the rows each stand-in hands a rank back."""
    sdpa = _sdpa(comfy)
    stock = _model(comfy)
    x, timesteps, context, ref_latents = _inputs(text_rows, grid, refs, batch)
    stock_calls: dict[int, list] = {0: []}
    seen: list = []
    called: Counter = Counter()
    linear, call = torch.nn.functional.linear, torch.nn.Linear.__call__
    if gemm_log is not None:
        # Every Linear reaches torch's GEMM through this name, comfy's and the
        # full-row helper's calls included, so the log holds the tensor each
        # GEMM really ran on, not the one its caller was handed.
        monkeypatch.setattr(torch.nn.functional, "linear", counting(linear, seen))
        monkeypatch.setattr(torch.nn.Linear, "__call__", calling(call, called, threading.Lock()))
    expected = stock.forward(x, timesteps, context, text_rows, ref_latents=ref_latents,
                             transformer_options={"optimized_attention_override":
                                                  _recorder(sdpa, stock_calls)})

    harness = _ComfyHarness(WORLD, sdpa)
    _install_stubs(monkeypatch, harness, ring_world=ring_world)
    monkeypatch.setattr(sys.modules["xfuser.core.long_ctx_attention"],
                        "xFuserLongContextAttention", _WholeAxisUSP)
    if rows_back is not None:
        harness.rows_back = rows_back
        hand_back(monkeypatch, sys.modules, rows_back)
    monkeypatch.setattr(chroma_text, "sp_rank", _rank)
    monkeypatch.setattr(chroma_text, "sp_world", lambda: WORLD)
    kernel = make_usp_attention("TORCH_FLASH")
    replicated: dict[int, list] = {rank: [] for rank in range(WORLD)}
    models = [_model(comfy, stock.state_dict()) for _ in range(WORLD)]
    for rank, model in enumerate(models):
        if prepare is not None:
            prepare(model, rank)
        BooguAdapter().inject_usp(model, InjectionContext(
            topology_sp=WORLD, usp_attention=kernel, pure_ulysses=pure_ulysses))
    outputs: list = [None] * WORLD
    errors: list = [None] * WORLD

    def body(rank):
        take_torch_thread_count()
        try:
            _LOCAL.rank = rank
            outputs[rank] = models[rank].forward(
                x, timesteps, context, text_rows, ref_latents=ref_latents,
                transformer_options={"optimized_attention_override": _recorder(sdpa, replicated)})
        except BaseException as exc:  # re-raised in the test body
            errors[rank] = exc
            harness.fabric.barrier.abort()

    threads = [threading.Thread(target=body, args=(rank,)) for rank in range(WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    if gemm_log is not None:
        monkeypatch.setattr(torch.nn.functional, "linear", linear)
        monkeypatch.setattr(torch.nn.Linear, "__call__", call)
    for error in errors:
        if error is not None:
            raise error
    if gemm_log is not None:
        gemm_log.update(attributed(seen, batch, {"stock": stock, **dict(enumerate(models))},
                                   called))
    calls = {rank: replicated[rank] + harness.operands[rank] for rank in range(WORLD)}
    return expected, outputs, stock_calls[0], calls, stock


def _shard(rows: int) -> int:
    """A rank's share of one stream: ``shard_seq``'s ceil(rows / WORLD), tail padded."""
    return shard(rows, WORLD)


def _pair(segments: tuple[int, ...]) -> tuple[int, int]:
    """(stock rows, rank rows) of a stream a rank holds as each segment's own shard."""
    return sum(segments), sum(_shard(rows) for rows in segments)


def _part_streams(text_rows, image, refs) -> dict[str, tuple[tuple[int, ...], ...]]:
    """The streams each part's Linears run a rank's shard of, as segment lengths.

    A rank holds each segment's own shard, side by side. The double blocks'
    joint ``to_out`` runs on the instruct shard beside the image shard (the
    reference rows lead the image stream), so its row count is the sum of the
    two shards, not the shard of the sum. Their other Linears run on the image
    shard, or, under pure Ulysses, on every instruct row as stock does. The
    embedders, the caption refiner and ``norm_out`` run whole on every rank, at
    stock's own row count and layout, so nothing they compute can round with
    the split; the check of what the probe tried fails if the log ever shows
    one of them at another layout on a rank.
    """
    ref = sum(refs)
    streams = {"noise_refiner": ((image,),),
               "double_stream_layers": ((ref + image,), (text_rows, ref + image)),
               "single_stream_layers": ((text_rows + ref + image,),)}
    if refs:
        streams["ref_image_refiner"] = ((ref,),)
    return streams


def _probed_linears(stage) -> list:
    """The stage's token-row Linears. The adaLN modulation Linears
    (``norm*.linear``) read the time embedding, never a shard."""
    return [(name, module) for name, module in stage.named_modules()
            if isinstance(module, torch.nn.Linear) and "norm" not in name]


def _path(part: str, name: str) -> str:
    """A Linear's path in the model, from its part and its name in that part."""
    return f"{part}.{name}" if name else part


def _path_streams(model, text_rows, image, refs, ran, batch) -> dict[str, dict[str, tuple]]:
    """For each part, each token-row Linear the probe runs, with what it runs
    that Linear at: every (stock layout, rank layout) pair at which the forward
    ran that very Linear (``ran``, from the GEMM log), beside the part's stream
    whose rows the pair holds, or None where the rank ran every row stock ran
    and only the layout differs. A Linear that ran at stock's own layout on
    every call is not probed at all, and a pair that no stream of its part
    explains is left out, so the check of what the probe tried names it."""
    found: dict[str, dict[str, tuple]] = {}
    for part, streams in _part_streams(text_rows, image, refs).items():
        found[part] = {}
        for name, _module in _probed_linears(getattr(model, part)):
            chosen: list = []
            for pair in sorted(ran.get(_path(part, name), ())):
                rows = (pair[0].rows // batch, pair[1].rows // batch)
                if rows[0] == rows[1]:
                    chosen.append((pair, None))
                else:
                    chosen.extend((pair, segments) for segments in streams
                                  if _pair(segments) == rows)
            if chosen:
                found[part][name] = tuple(chosen)
    return found


def _gemm_bits_follow_row_count(stage, batch, streams, tried=None) -> list[str]:
    """The Linears of ``stage`` whose rows this CPU's GEMM gives other bits on a
    rank than in stock, each with the two layouts; empty where there is none.

    Runs each token-row Linear of the stage at every pair of layouts ``streams``
    names for it, on tensors laid out as the forward laid them out: stock's rows
    whole in stock's layout, and each rank's rows (every segment's shard side by
    side, tail pads included) in the rank's layout. ``tried``, when given, gets
    each Linear's pairs of layouts as the probe built them. Where a Linear's
    bits follow the row count or the layout (an x86 BLAS, or oneDNN off), the
    part departs from stock by float rounding whatever the pack does.
    """
    seed = sum(layout.rows for chosen in streams.values() for pair, _ in chosen for layout in pair)
    generator = torch.Generator().manual_seed(seed)
    found = []
    with torch.no_grad():
        for name, module in _probed_linears(stage):
            for pair, segments in streams.get(name, ()):
                built = None if tried is None else tried.setdefault(name, set())
                if bits_differ(module, pair, segments, batch, WORLD, generator, tried=built):
                    found.append(differing(name, pair))
    return found


# What each kind of attention call has behind it, in the order stock makes the
# calls: the model parts whose Linears ran on a rank's shard before the call's
# operands were built. The caption refiner runs whole on every rank, on text
# no rank has split, so nothing a split can round stands behind it; the
# embedders and ``norm_out`` run whole too (see _part_streams).
_BEHIND = {
    "caption": (),
    "noise": ("noise_refiner",),
    "reference": ("ref_image_refiner",),
    "double": ("noise_refiner", "ref_image_refiner", "double_stream_layers"),
    "single": ("noise_refiner", "ref_image_refiner", "double_stream_layers",
               "single_stream_layers"),
    "output": ("noise_refiner", "ref_image_refiner", "double_stream_layers",
               "single_stream_layers"),
}


def _call_kinds(model, refs) -> list[str]:
    """The kind of each attention call, in stock's order."""
    return (["caption"] * len(model.context_refiner) + ["noise"] * len(model.noise_refiner)
            + (["reference"] * len(model.ref_image_refiner) if refs else [])
            + ["double"] * (2 * len(model.double_stream_layers))
            + ["single"] * len(model.single_stream_layers))


def _bit_exact(model, batch, text_rows, image, refs, ran,
               probe=_gemm_bits_follow_row_count, tried=None, found=None) -> dict[str, bool]:
    """For each kind of call and for the output: whether stock's bits must hold.

    Bit equality is dropped for a comparison only when a Linear of a part
    behind it gives a row other bits on this CPU at a pair of layouts that
    Linear ran at (``ran``, each Linear path's pairs from the GEMM log); then
    the values hold within that rounding and no more. A part that rounds leaves
    every comparison ahead of it exact, a part that runs whole on every rank at
    stock's own layout cannot round with the split, and the caption refiner's
    calls are exact on any CPU. ``tried`` collects, by part, the pairs the
    probe ran each Linear at. ``found``, when given, gets for each kind the
    Linears and layouts that cost it its bit equality, for the failure text.
    """
    rounds: dict[str, tuple[str, ...]] = {}
    for part, streams in _path_streams(model, text_rows, image, refs, ran, batch).items():
        args = (getattr(model, part), batch, streams)
        answer = probe(*args) if tried is None else probe(*args, tried=tried.setdefault(part, {}))
        if not answer:
            rounds[part] = ()
        elif isinstance(answer, list):
            rounds[part] = tuple(_path(part, text) for text in answer)
        else:   # a probe a test supplied, which answers yes or no
            rounds[part] = (f"{part}: taken to round by the test",)
    behind = {kind: tuple(text for part in parts for text in rounds.get(part, ()))
              for kind, parts in _BEHIND.items()}
    if found is not None:
        found.update(behind)
    return {kind: not texts for kind, texts in behind.items()}


def _assert_the_probe_tries_what_the_forward_runs(ran, tried):
    """Linear by Linear, the probe ran each one at exactly the pairs of layouts
    the forward ran it at where stock's and a rank's differ (``ran``), and at
    no other; ``tried`` is what the probe built, by part and Linear."""
    assert_the_probe_tried_what_the_forward_ran(
        ran, {_path(part, name): pairs for part, names in tried.items()
              for name, pairs in names.items()})


# Streams of two rows leave each rank one row, the smallest shard there is,
# where a GEMM may take a kernel of its own; and odd streams side by side give
# the joint a rank count that no single stream's shard has.
ONE_ROW_SHAPES = [(2, (1, 2), ()), (3, (1, 2), (1,)), (2, (2, 2), (2,)), (5, (1, 1), (2,))]


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("text_rows,grid,refs", SHAPES + ONE_ROW_SHAPES)
def test_two_rank_pure_ulysses_is_stock_bit_for_bit(
    monkeypatch, comfy, text_rows, grid, refs, batch
):
    gemm_log: dict = {}
    expected, outputs, stock_calls, calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, batch, gemm_log=gemm_log)
    exact, found = _probed(stock, batch, text_rows, grid, refs, gemm_log)
    _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact, found, _HELD)


def _probed(stock, batch, text_rows, grid, refs, gemm_log) -> tuple[dict, dict]:
    """What the real probe says of one case: for each kind of comparison whether
    stock's bits must hold, and the Linears and layouts behind each one that
    need not. The probe is held to exactly the layouts the forwards ran, and
    what it measured on this host goes to the file's record. The log must show
    no Linear that a rank ran on a view where stock's rows fold: the exchange
    hands a rank dense rows, and the views this model makes are on both sides."""
    ran, tried, found = forward_pairs(gemm_log, WORLD), {}, {}
    views = sorted(path for path, pairs in ran.items() for stock, rank in pairs
                   if stock.folds and not rank.folds)
    assert not views, (
        "a rank ran a Linear on a view torch cannot fold where stock's rows fold", views)
    exact = _bit_exact(stock, batch, text_rows, grid[0] * grid[1], refs, ran, tried=tried,
                       found=found)
    _assert_the_probe_tries_what_the_forward_runs(ran, tried)
    _HELD.measured.update(text for texts in found.values() for text in texts)
    return exact, found


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("text_rows,grid,refs", [(5, (3, 3), (2,)), (3, (1, 2), (1,))])
def test_every_comparison_holds_to_rounding_where_every_part_rounds(
    monkeypatch, comfy, text_rows, grid, refs, batch
):
    """The loosened comparisons a CPU that rounds with the row count or the
    layout takes run here on any CPU: every part is taken to round, so all but
    the caption refiner's calls are held to float rounding, and those stay
    exact."""
    expected, outputs, stock_calls, calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, batch)
    found: dict = {}
    exact = _bit_exact(stock, batch, text_rows, grid[0] * grid[1], refs, {},
                       probe=lambda *_args: True, found=found)
    assert [kind for kind, holds in exact.items() if holds] == ["caption"]
    held = Comparisons()
    _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact, found, held)
    assert held.rounded and held.exact == WORLD * 3 * len(stock.context_refiner)


def _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact, found,
                          held) -> None:
    """Every attention operand and the output against stock's: stock's bits
    where ``exact`` says so, and otherwise every value within float rounding,
    with the Linears and layouts that loosened it (``found``) in the failure
    text. ``held`` counts the comparisons of each kind."""
    # One caption-refiner call per layer stays on comfy's own path; every
    # sharded stage reaches the full-axis kernel or xfuser's own call.
    refiner = len(stock.context_refiner)
    kinds = _call_kinds(stock, refs)
    assert len(stock_calls) == len(kinds)
    assert exact["caption"]
    for rank in range(WORLD):
        assert len(calls[rank]) == len(stock_calls), rank
        assert [entry for entry, *_ in calls[rank][:refiner]] == ["comfy"] * refiner
        for index, ((_entry, *got), (_stock, *want)) in enumerate(
                zip(calls[rank], stock_calls, strict=True)):
            kind = kinds[index]
            for name, value, reference in zip("qkv", got, want, strict=True):
                assert value.shape == reference.shape, (rank, index, name)
                assert held.same(value, reference, exact[kind]), (rank, index, name, found[kind])
        assert outputs[rank].shape == expected.shape
        assert held.same(outputs[rank], expected, exact["output"]), (rank, found["output"])
        if exact["output"]:
            assert (outputs[rank] - expected).abs().max().item() == 0.0, rank


@pytest.mark.parametrize("rounding,refs,loose", [
    (None, (3,), []),
    ("single_stream_layers", (3,), ["single", "output"]),
    ("double_stream_layers", (), ["double", "single", "output"]),
    ("noise_refiner", (3,), ["noise", "double", "single", "output"]),
    ("ref_image_refiner", (3,), ["reference", "double", "single", "output"]),
    ("ref_image_refiner", (), []),      # no reference image, so that part never runs
    # These run whole on every rank, at stock's own row count.
    ("x_embedder", (), []),
    ("ref_image_patch_embedder", (3,), []),
    ("context_refiner", (3,), []),
    ("norm_out", (3,), []),
])
def test_a_part_that_rounds_with_the_row_count_loosens_only_what_follows_it(
    comfy, rounding, refs, loose
):
    """One part whose GEMM rounds with the row count costs the comparisons behind
    it their bit equality and no other: the caption refiner's calls, and every
    call ahead of that part, still have to carry stock's bits. A part that runs
    whole on every rank runs stock's own row count, so it costs nothing."""
    model = _model(comfy)
    exact = _bit_exact(model, 1, 4, 9, refs, {},
                       probe=lambda stage, _batch, _streams: stage is getattr(
                           model, rounding or "", None))
    assert sorted(kind for kind, holds in exact.items() if not holds) == sorted(loose)
    kinds = _call_kinds(model, refs)
    assert kinds[:len(model.context_refiner)] == ["caption"] * len(model.context_refiner)
    assert ("reference" in kinds) is bool(refs)
    assert set(kinds) | {"output"} | ({"reference"} - set(kinds)) == set(_BEHIND)


class _RoundsAt(torch.nn.Linear):
    """A toy Linear whose bits follow the row count or the layout only where
    the test says so.

    Its product is exact on any CPU at any row count and in any layout: each
    output is one input times one and every other term a zero, so no BLAS
    rounds it, and it takes torch's matmul rather than ``F.linear``, which a
    GEMM drift harness wraps. Given ``rows``, it gives every row other bits at
    exactly that row count, as an x86 BLAS may at one row count and not at
    another. With ``unfolded``, it gives every row other bits where torch
    cannot fold its input into one GEMM, as a BLAS may whose kernel for a
    batch item's few rows rounds apart from its kernel for all the rows.
    """

    def __init__(self, rows: int | None = None, unfolded: bool = False) -> None:
        super().__init__(4, 4, bias=False)
        with torch.no_grad():
            self.weight.copy_(torch.eye(4).roll(1, dims=0))
        self.requires_grad_(False)   # frozen as the real model is; the probe refuses any other
        self.rows = rows
        self.unfolded = unfolded

    def forward(self, input):
        out = torch.matmul(input, self.weight.t())
        # Exact: float64 gives the same values, so no CPU's GEMM can round them.
        assert torch.equal(out.double(), torch.matmul(input.double(), self.weight.double().t()))
        if input.shape[-2] == self.rows or (self.unfolded and not Layout.of(input).folds):
            out = torch.nextafter(out, torch.full_like(out, float("inf")))
        return out


def _toy_model(joint: torch.nn.Module, image: torch.nn.Module) -> torch.nn.Module:
    """The parts of a Boogu model, each one exact Linear, but the double blocks:
    a joint ``to_out`` and an image-stream Linear."""
    model = torch.nn.Module()
    for part in ("x_embedder", "noise_refiner", "ref_image_patch_embedder", "ref_image_refiner",
                 "single_stream_layers", "norm_out"):
        setattr(model, part, _RoundsAt())
    model.double_stream_layers = torch.nn.Module()
    model.double_stream_layers.joint = joint
    model.double_stream_layers.image = image
    return model


# (text rows, image rows), each odd, so the joint's rank count, the sum of each
# stream's own shard, is one more than the shard of the sum; and neither the
# joint's rank count nor the image stream's is a count stock runs either at.
_ODD_PAIRS = [(5, 9), (5, 3), (3, 7), (7, 5), (3, 9)]


@pytest.mark.parametrize("text_rows,image", _ODD_PAIRS)
def test_the_probe_runs_the_joint_at_the_rows_a_rank_runs_it_at(text_rows, image):
    """The double blocks' joint ``to_out`` runs on a rank's instruct shard beside
    its image shard. A GEMM that rounds at that row count loosens the
    comparisons behind the double blocks; one that rounds at the shard of the
    joint's sum, a count no rank runs the joint at, loosens nothing. An image
    Linear is probed only at the rows it runs: rounding at the joint's rank
    count costs nothing, rounding at the image shard's does. Every toy part but
    the forced drift is exact, so the answer is the same on any CPU."""
    local = _shard(text_rows) + _shard(image)
    whole = _shard(text_rows + image)
    alone = _shard(image)
    assert len({local, whole, alone, text_rows + image, image}) == 5
    image_pair = _dense_pair((image,))
    ran = {"noise_refiner": {image_pair},
           "double_stream_layers.joint": {_dense_pair((text_rows, image))},
           "double_stream_layers.image": {image_pair},
           "single_stream_layers": {_dense_pair((text_rows + image,))}}
    behind_double = ["double", "output", "single"]
    for joint_rows, image_rows, loose in [(local, None, behind_double), (whole, None, []),
                                          (None, local, []), (None, alone, behind_double)]:
        tried: dict = {}
        with torch.no_grad():
            exact = _bit_exact(_toy_model(_RoundsAt(joint_rows), _RoundsAt(image_rows)),
                               1, text_rows, image, (), ran, tried=tried)
        _assert_the_probe_tries_what_the_forward_runs(ran, tried)
        assert sorted(kind for kind, holds in exact.items() if not holds) == loose, (
            joint_rows, image_rows, exact)


def _dense_pair(segments: tuple[int, ...], batch: int = 1) -> tuple[Layout, Layout]:
    """The layouts of a toy Linear's call where both forwards hand it dense
    rows: stock's on the whole stream, a rank's on each segment's shard."""
    stock_rows, rank_rows = _pair(segments)
    return Layout.dense(batch, stock_rows, 4), Layout.dense(batch, rank_rows, 4)


@pytest.mark.parametrize("text_rows,image", _ODD_PAIRS)
def test_the_probe_hands_each_linear_the_layout_a_rank_handed_it(text_rows, image):
    """On made layouts, with no forward: at batch 2 one side can hand a Linear
    a view that torch cannot fold into one GEMM where the other side's input
    folds, the same values through another kernel (here the view is the
    rank's). A GEMM that rounds such a view apart loosens the comparisons behind a
    Linear the forward ran on one, whether the rank ran fewer rows than stock or
    the very rows stock ran; it loosens nothing where both forwards handed that
    Linear dense rows, at whatever row counts. A Linear whose GEMM keeps its
    bits costs nothing on a view either. Every toy part but the forced drift is
    exact, so the answer is the same on any CPU."""
    batch = 2
    joint_stock, joint_rank = _dense_pair((text_rows, image), batch)
    image_stock, image_rank = _dense_pair((image,), batch)
    joint_view = Layout.sliced(batch, joint_rank.shape[1], 4)
    image_view = Layout.sliced(batch, image_rank.shape[1], 4)
    same_rows_view = Layout.sliced(batch, image, 4)
    assert not joint_view.folds and joint_rank.folds and joint_view.rows == joint_rank.rows
    behind_double = ["double", "output", "single"]
    for joint_pair, image_pair, loose in [
            ((joint_stock, joint_view), (image_stock, image_rank), behind_double),
            ((joint_stock, joint_rank), (image_stock, image_view), behind_double),
            ((joint_stock, joint_rank), (image_stock, same_rows_view), behind_double),
            ((joint_stock, joint_rank), (image_stock, image_rank), [])]:
        # The noise refiner's toy keeps its bits, so its view costs nothing.
        ran = {"noise_refiner": {(image_stock, image_view)},
               "double_stream_layers.joint": {joint_pair},
               "double_stream_layers.image": {image_pair},
               "single_stream_layers": {_dense_pair((text_rows + image,), batch)}}
        tried: dict = {}
        found: dict = {}
        with torch.no_grad():
            exact = _bit_exact(_toy_model(_RoundsAt(unfolded=True), _RoundsAt(unfolded=True)),
                               batch, text_rows, image, (), ran, tried=tried, found=found)
        _assert_the_probe_tries_what_the_forward_runs(ran, tried)
        assert sorted(kind for kind, holds in exact.items() if not holds) == loose, (
            joint_pair, image_pair, exact)
        # A loosened comparison says which Linear and which layouts.
        for kind in loose:
            (text,) = found[kind]
            view = next(pair[1] for pair in (joint_pair, image_pair) if not pair[1].folds)
            assert text.startswith("double_stream_layers.") and str(view) in text, text
            assert f"strides {view.stride}" in text and "for each of 2 batch items" in text


def _spy_instruct_linears(model, sink):
    """Record the operand every real instruct Linear receives. The full-row
    helper wraps the instance forward it finds, so the spy sees what the
    wrapped call hands the original module."""
    for index, block in enumerate(model.double_stream_layers):
        for module, joint in boogu_ulysses.instruct_projections(block):
            original = module.forward

            def spy(value, original=original, joint=joint, index=index):
                sink.append((index, joint, value.shape[1], value.stride()))
                return original(value)
            module.forward = spy


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("text_rows,grid,refs", [(5, (3, 3), ()), (4, (2, 3), (3,))])
def test_real_instruct_linears_see_every_instruct_row(
    monkeypatch, comfy, text_rows, grid, refs, batch
):
    """Where this CPU's GEMM gives the same bits at either row count, the output
    test above cannot see the projection treatment; the operands can. The output
    is held to stock's bits where the probe finds no part that rounds with the
    split, and to float rounding where it does."""
    seen: dict[int, list] = {rank: [] for rank in range(WORLD)}
    gemm_log: dict = {}
    expected, outputs, _stock_calls, _calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, batch, gemm_log=gemm_log,
        prepare=lambda model, rank: _spy_instruct_linears(model, seen[rank]))
    image = grid[0] * grid[1] + sum(refs)
    exact, found = _probed(stock, batch, text_rows, grid, refs, gemm_log)
    for rank in range(WORLD):
        assert len(seen[rank]) == 7 * 2, rank
        for _index, joint, rows, stride in seen[rank]:
            assert rows == text_rows
            if joint:
                assert stride == ((text_rows + image) * HIDDEN, HIDDEN, 1)
        assert _HELD.same(outputs[rank], expected, exact["output"]), (rank, found["output"])


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("text_rows,grid,refs", [(4, (2, 3), ()), (5, (3, 3), (2,)),
                                                 (2, (1, 2), ())])
def test_a_host_that_rounds_a_gemm_per_batch_item_apart_holds_to_rounding(
    monkeypatch, comfy, text_rows, grid, refs
):
    """The log and the probe see a view wherever one comes from. No exchange
    hands a rank a view, so this test hands one over itself: at batch 2 each
    rank gets its attention rows back as the first rows of a longer axis,
    which torch cannot fold into one GEMM, where stock's input folds. A host
    whose two kernels round a row apart then moves a rank's values by float
    rounding whatever the pack does. The probe replays those Linears on the
    rank's own layouts, so it finds them, and the comparisons behind them hold
    within rounding and name them; the caption refiner's calls, which no view
    stands behind, still hold stock's bits. A probe of dense rows of the right
    count finds nothing here."""
    monkeypatch.setattr(torch.nn.functional, "linear",
                        a_gemm_per_batch_item_rounds_apart(torch.nn.functional.linear))
    gemm_log: dict = {}
    expected, outputs, stock_calls, calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, 2, gemm_log=gemm_log,
        rows_back=in_a_view_torch_cannot_fold)
    ran, tried, found = forward_pairs(gemm_log, WORLD), {}, {}
    exact = _bit_exact(stock, 2, text_rows, grid[0] * grid[1], refs, ran, tried=tried, found=found)
    _assert_the_probe_tries_what_the_forward_runs(ran, tried)
    held = Comparisons()
    _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact, found, held)
    assert exact["caption"] and not exact["output"] and held.rounded
    views = [pair for pairs in ran.values() for pair in pairs
             if pair[0].folds and not pair[1].folds and pair[1].batch == 2]
    assert views, "no Linear of this case ran on a view on a rank where stock's input folds"
    # The failure text of a loosened comparison names the Linear and the view.
    assert any("for each of 2 batch items" in text for text in found["output"]), found
    if grid[0] * grid[1] >= 4:   # a rank's share of the image stream is more than one row
        assert any(text.startswith("noise_refiner.") and "to_out" in text
                   and text.endswith("for each of 2 batch items)") for text in found["double"]), found


@pytest.mark.usefixtures("one_thread")
def test_the_models_own_slices_round_apart_where_a_ranks_share_is_one_row(monkeypatch, comfy):
    """The layout probe on the real forward, with nothing handed over by the
    test, at the one shape where the model's own slices differ in kind.
    ComfyUI's double block slices the joint attention output into instruct and
    image rows and runs a Linear on each slice, in stock and on a rank. At
    batch 2 both run the image rows' Linear as one GEMM per batch item, at
    different row counts, at any size; that is why the probe replays logged
    layouts and not dense rows. This file's smallest grid, two image rows,
    adds a case no render has: a rank's share is one row, so at batch 2
    stock's slice is a view torch runs as one GEMM per batch item, and the
    rank's one-row slice folds into one GEMM. On a host whose two kernels round
    a row apart the probe finds that Linear at exactly those layouts, and the
    comparisons behind the double blocks hold within rounding and name it,
    while the caption calls ahead of them still hold stock's bits. A probe
    keyed on the row count alone tries dense rows there, and learns of this
    host only what the CPU's own GEMM does at those counts."""
    text_rows, grid, refs = 2, (1, 2), ()
    this_cpus = torch.nn.functional.linear
    monkeypatch.setattr(torch.nn.functional, "linear",
                        a_gemm_per_batch_item_rounds_apart(this_cpus))
    gemm_log: dict = {}
    expected, outputs, stock_calls, calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, 2, gemm_log=gemm_log)
    ran, tried, found = forward_pairs(gemm_log, WORLD), {}, {}
    mixed = {path: pairs for path, pairs in ran.items()
             if any(whole.folds != local.folds for whole, local in pairs)}
    if not mixed:
        pytest.skip("this ComfyUI's double block hands no Linear a slice of the joint")
    assert all(path.startswith("double_stream_layers.") for path in mixed), sorted(mixed)
    for pairs in mixed.values():   # stock's view of two rows against a rank's one row
        assert all(not whole.folds and local.folds and local.shape[-2] == 1
                   for whole, local in pairs), pairs
    exact = _bit_exact(stock, 2, text_rows, grid[0] * grid[1], refs, ran, tried=tried, found=found)
    _assert_the_probe_tries_what_the_forward_runs(ran, tried)
    assert exact["caption"] and not exact["double"] and not exact["output"]
    for path in mixed:
        assert any(text.startswith(f"{path}: ") and "for each of 2 batch items" in text
                   for text in found["double"]), (path, found["double"])
    held = Comparisons()
    _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact, found, held)
    assert held.rounded and held.exact
    # Dense rows of the same counts cannot say what the layouts say: on them
    # the probe answers on this made host what it answers on the CPU's own
    # GEMM, which rounds no view apart by itself and may round a row count. The
    # noise refiner runs dense rows on both sides, so the made host leaves its
    # answer alone as well.
    dense = {path: {(Layout.dense(*whole.shape), Layout.dense(*local.shape))
                    for whole, local in pairs} for path, pairs in ran.items()}
    of_dense = _bit_exact(stock, 2, text_rows, grid[0] * grid[1], refs, dense)
    monkeypatch.setattr(torch.nn.functional, "linear", this_cpus)
    assert of_dense == _bit_exact(stock, 2, text_rows, grid[0] * grid[1], refs, dense)
    assert exact["noise"] is _bit_exact(stock, 2, text_rows, grid[0] * grid[1], refs, ran)["noise"]


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("text_rows,grid,refs", [(4, (2, 3), ()), (5, (3, 3), (2,))])
def test_a_gemm_of_one_row_at_a_time_loosens_no_comparison(
    monkeypatch, comfy, text_rows, grid, refs
):
    """The other way round, on any CPU: with every Linear's rows run as GEMMs
    of one row each, no row count and no layout reaches a row's bits. At batch
    2, with the same view handed to each rank by the test, so that views stand
    against stock's folded rows, the probe finds no Linear, and no comparison
    is loosened for a difference that is not there: each one is held to
    stock's bits."""
    monkeypatch.setattr(torch.nn.functional, "linear",
                        a_gemm_of_one_row_at_a_time(torch.nn.functional.linear))
    gemm_log: dict = {}
    expected, outputs, stock_calls, calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, 2, gemm_log=gemm_log,
        rows_back=in_a_view_torch_cannot_fold)
    ran, tried, found = forward_pairs(gemm_log, WORLD), {}, {}
    exact = _bit_exact(stock, 2, text_rows, grid[0] * grid[1], refs, ran, tried=tried, found=found)
    _assert_the_probe_tries_what_the_forward_runs(ran, tried)
    assert any(pair[0].folds and not pair[1].folds for pairs in ran.values() for pair in pairs)
    assert all(exact.values()) and not any(found.values()), found
    held = Comparisons()
    _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact, found, held)
    assert held.exact and not held.rounded


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("text_rows,grid,refs", [(5, (3, 3), ()), (4, (3, 3), (2,))])
def test_ring_and_hybrid_contexts_keep_the_rank_major_path(monkeypatch, comfy, text_rows, grid, refs):
    """Without pure Ulysses the forward names no order, so the joint keys arrive
    rank-major. It names the pad rows, so a padded ring render refuses class K
    by default; under the ring_pad waiver the pad rows are attended."""
    with pytest.raises(UnsupportedModelError) as caught:
        _run(monkeypatch, comfy, text_rows, grid, refs, 1, pure_ulysses=False, ring_world=2)
    assert_ring_pad_refusal(caught.value)
    grant_ring_pad_waiver(monkeypatch)
    _expected, outputs, stock_calls, calls, _stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, 1, pure_ulysses=False, ring_world=2)
    assert torch.equal(outputs[0], outputs[1])
    joint = 1 + 1 + (1 if refs else 0)   # caption, noise, reference, then the first joint call
    assert calls[0][joint][2].shape[2] > stock_calls[joint][2].shape[2]   # a pad row attended


def test_real_comfy_block_selects_seven_instruct_linears(comfy):
    ops, boogu, _attention = comfy

    def block(operations):
        return boogu.BooguDoubleStreamBlock(HIDDEN, HEADS, KV_HEADS, 16, None, 1e-5,
                                            dtype=torch.float32, device="cpu",
                                            operations=operations)

    for family in ("disable_weight_init", "manual_cast", "fp8_ops"):
        real = block(getattr(ops, family))
        processor, feed_forward = real.img_instruct_attn.processor, real.instruct_feed_forward
        selected = boogu_ulysses.instruct_projections(real)
        assert [module for module, _ in selected] == [
            processor.instruct_to_q, processor.instruct_to_k, processor.instruct_to_v,
            processor.instruct_out, feed_forward.linear_1, feed_forward.linear_3,
            feed_forward.linear_2], family
        assert [joint for _, joint in selected] == [False, False, False, True, False, False, False]
    mixed = block(ops.mixed_precision_ops({}, torch.float32))
    assert not isinstance(mixed.img_instruct_attn.processor.instruct_to_q, torch.nn.Linear)
    assert boogu_ulysses.instruct_projections(mixed) == ()


def test_a_host_whose_gemm_keeps_its_bits_held_every_comparison_to_stocks_bits():
    """The loosening is for a host whose GEMM gives a row other bits at a rank's
    layout, and for nothing else. Where the probe measured no such Linear in
    any case that ran before this test (it is the last of the file), every
    comparison those cases made held stock's bits and none was held to
    rounding. Where the probe did measure one, the test skips and says which,
    so a run's summary shows that the host took the loosened comparisons."""
    if _HELD.measured:
        pytest.skip(f"this host's GEMM gives a row other bits at a rank's layout, so "
                    f"{_HELD.rounded} comparisons held to float rounding and {_HELD.exact} to "
                    f"stock's bits; first of {len(_HELD.measured)}: {min(_HELD.measured)}")
    if not _HELD.exact and not _HELD.rounded:
        pytest.skip("no real-ComfyUI case of this file ran before this test")
    assert _HELD.rounded == 0, (
        "comparisons were held to float rounding though the probe measured nothing", _HELD.rounded)
