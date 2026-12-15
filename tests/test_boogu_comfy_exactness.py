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
gives a row the same bits at a rank's row count as at stock's; a precondition
checks it per case and per Linear, at the rows each Linear runs at on a rank,
and where it fails (an x86 BLAS, or oneDNN off) the comparisons behind that
Linear's part still hold the structure and every value within float rounding.
Each case logs the row count of every GEMM both forwards run, holds that log to
every Linear call both forwards make (path and count, from a call counter apart
from the GEMM patch), and holds the precondition to exactly those rows, Linear
by Linear. Boogu takes no guidance input, and
ComfyUI publishes no text mask when every token is real; a partial mask fails
the ``num_tokens`` guard before any shard, so neither is a case here.

ComfyUI imports from ``COMFYUI_DIR`` (default ``~/ComfyUI``); the file skips
where it is not importable. comfy.cli_args parses argv on import, so the
fixture forces ``--cpu``.
"""
from __future__ import annotations

import os
import sys
import threading
from collections import Counter

import pytest
import torch

import test_flux_pad_exclusion as flux_harness
from dgx_monarch.adapters import boogu_ulysses, chroma_text
from dgx_monarch.adapters.base import (
    USP_ATTENTION_OVERRIDE_ATTR,
    InjectionContext,
    UnsupportedModelError,
    make_usp_attention,
)
from dgx_monarch.adapters.boogu import BooguAdapter
from pad_rows_comfy_helpers import assert_ring_pad_refusal, grant_ring_pad_waiver
from test_boogu_ulysses_order import SHAPES
from test_flux_pad_exclusion import _LOCAL, _Harness, _install_stubs, _rank

WORLD = 2
HEADS, KV_HEADS, HIDDEN, FEATURES, CHANNELS = 4, 2, 32, 16, 4


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy():
    """Import real comfy ops, Boogu and attention, then undo it."""
    preserved = {n: m for n, m in sys.modules.items() if _is_comfy_module(n)}
    for name in preserved:
        sys.modules.pop(name, None)
    original_path = list(sys.path)
    comfy_dir = os.path.abspath(os.environ.get("COMFYUI_DIR", os.path.expanduser("~/ComfyUI")))
    if os.path.isdir(comfy_dir) and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    original_argv = sys.argv
    try:
        sys.argv = ["pytest-boogu-exactness", "--cpu"]
        try:
            options = pytest.importorskip(
                "comfy.options", reason="no ComfyUI on sys.path (comfy-canary job covers it)")
            options.enable_args_parsing()
            ops = pytest.importorskip("comfy.ops")
            boogu = pytest.importorskip("comfy.ldm.boogu.model")
            attention = pytest.importorskip("comfy.ldm.modules.attention")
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
    for parameter in model.parameters():
        parameter.requires_grad_(False)   # grad mode is per thread, so no_grad cannot reach the ranks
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
        return harness.attend("xfuser", q, k, v).chunk(harness.world, dim=1)[_rank()]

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


def _counting(linear, seen: list):
    """torch's Linear GEMM, logging each call's weight and row count (batch included)."""
    def counting(input, weight, bias=None):
        seen.append((id(weight), input.numel() // input.shape[-1]))
        return linear(input, weight, bias)
    return counting


def _calling(call, called: Counter, lock: threading.Lock):
    """A Linear module's call, counting each call by the module (both forwards'
    threads included)."""
    def calling(self, *args, **kwargs):
        with lock:
            called[id(self)] += 1
        return call(self, *args, **kwargs)
    return calling


def _attribute(seen: list, gemm_rows: dict, batch: int, models: dict, called: Counter) -> None:
    """File each logged GEMM under its model and Linear path, as rows per batch
    item, and hold the log complete: every call of a Linear module of the case
    is in it, under that Linear's path, as many times as the module was called."""
    linears = [(where, path, module) for where, model in models.items()
               for path, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    owners = {id(module.weight): (where, path) for where, path, module in linears}
    for ident, rows in seen:
        assert ident in owners, "a GEMM ran on a weight no Linear of the case holds"
        assert rows % batch == 0, (owners[ident], rows, batch)
        gemm_rows.setdefault(owners[ident], []).append(rows // batch)
    made = Counter({(where, path): called[id(module)] for where, path, module in linears
                    if called[id(module)]})
    logged = Counter({key: len(rows) for key, rows in gemm_rows.items()})
    assert made == logged, (
        "the GEMM log does not hold every Linear call of the two forwards",
        sorted((made - logged).items(), key=str)[:5], sorted((logged - made).items(), key=str)[:5])


def _run(monkeypatch, comfy, text_rows, grid, refs, batch, *, pure_ulysses=True, prepare=None,
         ring_world=1, gemm_rows=None):
    """Stock's forward, then the two-rank sharded one. ``gemm_rows``, when given, is
    filled with the row count of every Linear GEMM each forward ran, by model
    ("stock" or the rank) and path, in call order, and the log is held to every
    Linear module call both forwards made."""
    sdpa = _sdpa(comfy)
    stock = _model(comfy)
    x, timesteps, context, ref_latents = _inputs(text_rows, grid, refs, batch)
    stock_calls: dict[int, list] = {0: []}
    seen: list = []
    called: Counter = Counter()
    linear, call = torch.nn.functional.linear, torch.nn.Linear.__call__
    if gemm_rows is not None:
        # Every Linear reaches torch's GEMM through this name, comfy's and the
        # full-row helper's calls included, so the log holds the rows each GEMM
        # really ran at, not the rows its caller was handed.
        monkeypatch.setattr(torch.nn.functional, "linear", _counting(linear, seen))
        monkeypatch.setattr(torch.nn.Linear, "__call__", _calling(call, called, threading.Lock()))
    expected = stock.forward(x, timesteps, context, text_rows, ref_latents=ref_latents,
                             transformer_options={"optimized_attention_override":
                                                  _recorder(sdpa, stock_calls)})

    harness = _ComfyHarness(WORLD, sdpa)
    _install_stubs(monkeypatch, harness, ring_world=ring_world)
    monkeypatch.setattr(sys.modules["xfuser.core.long_ctx_attention"],
                        "xFuserLongContextAttention", _WholeAxisUSP)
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
    if gemm_rows is not None:
        monkeypatch.setattr(torch.nn.functional, "linear", linear)
        monkeypatch.setattr(torch.nn.Linear, "__call__", call)
    for error in errors:
        if error is not None:
            raise error
    if gemm_rows is not None:
        _attribute(seen, gemm_rows, batch, {"stock": stock, **dict(enumerate(models))}, called)
    calls = {rank: replicated[rank] + harness.operands[rank] for rank in range(WORLD)}
    return expected, outputs, stock_calls[0], calls, stock


def _shard(rows: int) -> int:
    """A rank's share of one stream: ``shard_seq``'s ceil(rows / WORLD), tail padded."""
    return -(-rows // WORLD)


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
    stock's own row count, so nothing they compute can round with the split.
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


def _path_streams(model, text_rows, image, refs, ran) -> dict[str, dict[str, tuple]]:
    """For each part, each token-row Linear the probe runs, with the part's
    streams it runs that Linear on: those at whose (stock rows, rank rows) pair
    the forward ran that very Linear (``ran``, from the GEMM log). A Linear that
    ran at stock's own row count on every call is not probed at all."""
    found: dict[str, dict[str, tuple]] = {}
    for part, streams in _part_streams(text_rows, image, refs).items():
        found[part] = {}
        for name, _module in _probed_linears(getattr(model, part)):
            pairs = ran.get(_path(part, name), set())
            chosen = tuple(segments for segments in streams if _pair(segments) in pairs)
            if chosen:
                found[part][name] = chosen
    return found


def _gemm_bits_follow_row_count(stage, batch, streams, tried=None) -> bool:
    """Whether this CPU's GEMM gives a row of ``stage`` other bits on a rank than in stock.

    Runs each token-row Linear of the stage on the streams ``streams`` names
    for it, laid out as the forward lays them out: stock's rows whole, and each
    rank's rows as every segment's shard side by side, tail pads included.
    ``tried``, when given, gets each Linear's (stock rows, rank rows) pairs as
    the probe built them. Where a Linear's bits follow the row count (an x86
    BLAS, or oneDNN off), the part departs from stock by float rounding
    whatever the pack does.
    """
    seed = sum(sum(segments) for chosen in streams.values() for segments in chosen)
    generator = torch.Generator().manual_seed(seed)
    rounds = False
    with torch.no_grad():
        for name, module in _probed_linears(stage):
            for segments in streams.get(name, ()):
                shards = [_shard(rows) for rows in segments]
                padded = [torch.randn(batch, shard * WORLD, module.in_features, generator=generator)
                          for shard in shards]
                whole = torch.cat([values[:, :rows] for values, rows
                                   in zip(padded, segments, strict=True)], dim=1)
                local = [torch.cat([values[:, rank * shard:(rank + 1) * shard]
                                    for values, shard in zip(padded, shards, strict=True)], dim=1)
                         for rank in range(WORLD)]
                if tried is not None:
                    tried.setdefault(name, set()).add((whole.shape[1], local[0].shape[1]))
                full = module(whole)
                ranks = [module(rows) for rows in local]
                gathered, start = [], 0
                for rows, shard in zip(segments, shards, strict=True):
                    gathered.append(torch.cat([out[:, start:start + shard] for out in ranks],
                                              dim=1)[:, :rows])
                    start += shard
                rounds |= not torch.equal(full, torch.cat(gathered, dim=1))
    return rounds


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
               probe=_gemm_bits_follow_row_count, tried=None) -> dict[str, bool]:
    """For each kind of call and for the output: whether stock's bits must hold.

    Bit equality is dropped for a comparison only when a Linear of a part
    behind it rounds with the row count on this CPU, at a pair of rows that
    Linear ran at (``ran``, each Linear path's pairs from the GEMM log); then
    the values hold within that rounding and no more. A part that rounds leaves
    every comparison ahead of it exact, a part that runs whole on every rank
    cannot round with the split, and the caption refiner's calls are exact on
    any CPU. ``tried`` collects, by part, the pairs the probe ran each Linear at.
    """
    rounds = {}
    for part, streams in _path_streams(model, text_rows, image, refs, ran).items():
        args = (getattr(model, part), batch, streams)
        rounds[part] = probe(*args) if tried is None else probe(
            *args, tried=tried.setdefault(part, {}))
    return {kind: not any(rounds.get(part, False) for part in parts)
            for kind, parts in _BEHIND.items()}


def _forward_pairs(gemm_rows: dict) -> dict[str, set[tuple[int, int]]]:
    """Each Linear path's (stock rows, rank rows) pairs, i-th call against i-th
    call, where the two differ."""
    stock = {path: rows for (where, path), rows in gemm_rows.items() if where == "stock"}
    pairs: dict[str, set[tuple[int, int]]] = {}
    for rank in range(WORLD):
        ranked = {path: rows for (where, path), rows in gemm_rows.items() if where == rank}
        assert ranked.keys() == stock.keys(), rank
        for path, rows in ranked.items():
            for full, local in zip(stock[path], rows, strict=True):
                if full != local:
                    pairs.setdefault(path, set()).add((full, local))
    return pairs


def _assert_the_probe_tries_what_the_forward_runs(ran, tried):
    """Linear by Linear, the probe ran each one at exactly the (stock rows, rank
    rows) pairs the forward ran it at where the two differ (``ran``): every such
    Linear and pair is probed, and no Linear is probed at a pair it never ran,
    so no comparison loosens for a Linear's rounding at rows it never runs."""
    probed = {_path(part, name): pairs for part, names in tried.items()
              for name, pairs in names.items()}
    missing = {path: sorted(pairs - probed.get(path, set()))
               for path, pairs in sorted(ran.items()) if pairs - probed.get(path, set())}
    extra = {path: sorted(pairs - ran.get(path, set()))
             for path, pairs in sorted(probed.items()) if pairs - ran.get(path, set())}
    assert not missing, (
        "the probe never tries these Linears at the rows the forward ran them at", missing)
    assert not extra, ("the probe tries these Linears at rows they never ran at", extra)


def _same(value, reference, exact: bool) -> bool:
    return torch.equal(value, reference) if exact else torch.allclose(
        value, reference, rtol=1e-4, atol=1e-5)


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
    gemm_rows: dict = {}
    expected, outputs, stock_calls, calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, batch, gemm_rows=gemm_rows)
    ran, tried = _forward_pairs(gemm_rows), {}
    exact = _bit_exact(stock, batch, text_rows, grid[0] * grid[1], refs, ran, tried=tried)
    _assert_the_probe_tries_what_the_forward_runs(ran, tried)
    _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact)


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("text_rows,grid,refs", [(5, (3, 3), (2,)), (3, (1, 2), (1,))])
def test_every_comparison_holds_to_rounding_where_every_part_rounds(
    monkeypatch, comfy, text_rows, grid, refs, batch
):
    """The loosened comparisons a CPU that rounds with the row count takes run
    here on any CPU: every part is taken to round, so all but the caption
    refiner's calls are held to float rounding, and those stay exact."""
    expected, outputs, stock_calls, calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, batch)
    exact = _bit_exact(stock, batch, text_rows, grid[0] * grid[1], refs, {},
                       probe=lambda *_args: True)
    assert [kind for kind, holds in exact.items() if holds] == ["caption"]
    _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact)


def _assert_matches_stock(expected, outputs, stock_calls, calls, stock, refs, exact) -> None:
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
            for name, value, reference in zip("qkv", got, want, strict=True):
                assert value.shape == reference.shape, (rank, index, name)
                assert _same(value, reference, exact[kinds[index]]), (rank, index, name)
        assert outputs[rank].shape == expected.shape
        assert _same(outputs[rank], expected, exact["output"]), rank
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
    """A toy Linear whose bits follow the row count only where the test says so.

    Its product is exact on any CPU at any row count: each output is one input
    times one and every other term a zero, so no BLAS rounds it, and it takes
    torch's matmul rather than ``F.linear``, which a GEMM drift harness wraps.
    Given ``rows``, it gives every row other bits at exactly that row count,
    as an x86 BLAS may at one row count and not at another.
    """

    def __init__(self, rows: int | None = None) -> None:
        super().__init__(4, 4, bias=False)
        with torch.no_grad():
            self.weight.copy_(torch.eye(4).roll(1, dims=0))
        self.rows = rows

    def forward(self, input):
        out = torch.matmul(input, self.weight.t())
        # Exact: float64 gives the same values, so no CPU's GEMM can round them.
        assert torch.equal(out.double(), torch.matmul(input.double(), self.weight.double().t()))
        if input.shape[-2] == self.rows:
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
    image_pair = _pair((image,))
    ran = {"noise_refiner": {image_pair},
           "double_stream_layers.joint": {_pair((text_rows, image))},
           "double_stream_layers.image": {image_pair},
           "single_stream_layers": {_pair((text_rows + image,))}}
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
    gemm_rows: dict = {}
    expected, outputs, _stock_calls, _calls, stock = _run(
        monkeypatch, comfy, text_rows, grid, refs, batch, gemm_rows=gemm_rows,
        prepare=lambda model, rank: _spy_instruct_linears(model, seen[rank]))
    image = grid[0] * grid[1] + sum(refs)
    ran, tried = _forward_pairs(gemm_rows), {}
    exact = _bit_exact(stock, batch, text_rows, grid[0] * grid[1], refs, ran, tried=tried)
    _assert_the_probe_tries_what_the_forward_runs(ran, tried)
    for rank in range(WORLD):
        assert len(seen[rank]) == 7 * 2, rank
        for _index, joint, rows, stride in seen[rank]:
            assert rows == text_rows
            if joint:
                assert stride == ((text_rows + image) * HIDDEN, HIDDEN, 1)
        assert _same(outputs[rank], expected, exact["output"]), rank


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
