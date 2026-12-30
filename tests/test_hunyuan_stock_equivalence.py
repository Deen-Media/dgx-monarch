"""Real ComfyUI HunyuanVideo: the two-rank pure-Ulysses forward produces exactly the stock output.

This builds comfy's own `HunyuanVideo` at toy sizes in float32, once with the
HunyuanImage 2.1 layout (2-D patch, byt5 glyph rows after the text) and once
with the HunyuanVideo 1.5 layout (3-D patch, cond-type embedding, vision and
byt5 rows before the text). Stock runs its own forward once. The adapter's
forward then runs on two rank threads through the real
`base.make_usp_attention` dispatch and full-axis call, with only the
all-to-all, the gather and the kernel stubbed (the harness of
tests/test_flux_pad_exclusion.py).

Both sides attend through one kernel, so the claim is about operands: every
kernel call, the TokenRefiner's included, gets exactly stock's queries, keys
and values in stock's order, each text-stream Linear sees stock's rows in
stock's layout, and the output equals stock with a max abs difference of 0.0.
The claim needs a GEMM that gives a row the same bits at the shard's layout
as at stock's, since the image-stream and single-block Linears still run
on shards; each case logs every observed Linear layout pair, replays differing
pairs on the host it runs on, and loosens only when a replay differs.

Skipped where ComfyUI is not importable, as in the ordinary CI job; the
comfy-canary job runs it against comfy master.
comfy.cli_args parses argv on import, so the fixture forces ``--cpu``.
"""
from __future__ import annotations

import copy
import math
import sys
import threading
from collections import Counter

import pytest
import torch

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from comfy_version_helpers import stock_module
from dgx_monarch.adapters import chroma_text, hunyuan
from dgx_monarch.adapters.base import USP_ATTENTION_OVERRIDE_ATTR, InjectionContext, make_usp_attention
from dgx_monarch.adapters.hunyuan import HunyuanAdapter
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
)
from module_location_helpers import from_checkout
from rank_thread_helpers import take_torch_thread_count
from test_flux_pad_exclusion import _LOCAL, _a_ranks_rows_back, _Harness, _install_stubs, _rank

WORLD = 2
CONTEXT_DIM, HIDDEN, HEADS, VISION_DIM, BYT5_DIM = 12, 32, 2, 8, 1472
TEXT_LINEARS = ("txt_attn.qkv", "txt_attn.proj", "txt_mlp.0", "txt_mlp.2")
# Every comparison against stock that the cases below made with the real probe.
_HELD = Comparisons()


def _comfy_dir() -> str | None:
    path = optional_comfy_dir()
    return str(path) if path is not None else None


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy_hunyuan():
    """Import real comfy on its CPU path, then put sys.modules back as found."""
    configured = comfy_dir_configured()
    comfy_dir = _comfy_dir()
    preserved = {n: m for n, m in sys.modules.items() if _is_comfy_module(n)}
    for name in preserved:
        sys.modules.pop(name, None)
    original_path = list(sys.path)
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    original_argv = sys.argv
    try:
        sys.argv = ["pytest-hunyuan-stock-equivalence", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_dir):
                pytest.skip("no ComfyUI checkout on sys.path")
            import comfy.options as options
            options.enable_args_parsing()
            ops = pytest.importorskip("comfy.ops")
            model = stock_module("comfy.ldm.hunyuan_video.model")
        finally:
            sys.argv = original_argv
        yield ops, model
    finally:
        # Classify first, then pop: a namespace package's path re-resolves
        # through its parent in sys.modules while it is being read.
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or (comfy_dir is not None and from_checkout(module, comfy_dir))]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        sys.path[:] = original_path


_MODELS: dict[tuple[bool, bool, int], torch.nn.Module] = {}


def _build(comfy_hunyuan, *, video: bool, guidance: bool, singles: int = 2):
    """A seeded toy HunyuanVideo; built once per layout and copied per run."""
    key = (video, guidance, singles)
    if key not in _MODELS:
        ops, model_module = comfy_hunyuan
        torch.manual_seed(7 + 2 * video + guidance)
        model = model_module.HunyuanVideo(
            dtype=torch.float32, device="cpu", operations=ops.disable_weight_init,
            in_channels=4, out_channels=4, vec_in_dim=None, context_in_dim=CONTEXT_DIM,
            hidden_size=HIDDEN, mlp_ratio=4.0, num_heads=HEADS, depth=2,
            depth_single_blocks=singles, axes_dim=[4, 6, 6] if video else [8, 8], theta=256,
            patch_size=[1, 1, 1] if video else [1, 1], qkv_bias=True,
            guidance_embed=guidance, byt5=True, meanflow=False,
            use_cond_type_embedding=video, vision_in_dim=VISION_DIM if video else None,
            meanflow_sum=False)
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim >= 2:
                    fan_in = math.prod(parameter.shape[1:])
                    parameter.normal_(0.0, 1.0 / math.sqrt(fan_in))
                else:
                    parameter.normal_(0.0, 0.1)
        # ComfyUI freezes every diffusion model's weights (comfy/model_base.py
        # BaseModel.__init__: self.diffusion_model.requires_grad_(False)); without
        # that freeze torch folds every 3-D Linear input into one GEMM regardless
        # of strides, hiding per-item GEMM behavior from the layout probe.
        model.requires_grad_(False)
        _MODELS[key] = model
    return copy.deepcopy(_MODELS[key])


def _kernel(q, k, v):
    """One attention for both sides, on (B, H, L, D) in one memory layout."""
    return torch.nn.functional.scaled_dot_product_attention(
        q.contiguous(), k.contiguous(), v.contiguous())


class _Recorder(_Harness):
    """Each rank's kernel operands in call order, in stock's (B, H, L, D) layout."""

    def __init__(self, world: int, *, rows_back=None) -> None:
        super().__init__(world, strict=False)
        self.seen: dict[int, list] = {rank: [] for rank in range(world)}
        self.rows_back = rows_back

    def attend(self, entry, q, k, v):
        if entry == "xfuser":
            # xfuser's own Ulysses call gathers the query axis as it does the
            # keys, so its kernel sees the whole sequence too.
            q = torch.cat(self.fabric.exchange(q), dim=1)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        self.seen[_rank()].append((entry, q.clone(), k.clone(), v.clone()))
        out = _kernel(q, k, v).transpose(1, 2)
        if entry == "xfuser":
            out = _a_ranks_rows_back(out, self.world, _rank())
            if self.rows_back is not None:
                out = self.rows_back(out)
        return out


def _stock_attention(sink: list):
    """Comfy's override seam: stock's own call, recorded, through the same kernel."""
    def override(func, q, k, v, heads, mask=None, skip_reshape=False,
                 skip_output_reshape=False, **kwargs):
        assert skip_reshape and mask is None and not skip_output_reshape
        sink.append(("stock", q.clone(), k.clone(), v.clone()))
        out = _kernel(q, k, v)
        return out.transpose(1, 2).reshape(out.shape[0], out.shape[2], -1)
    # The rank calls ride the pack's own hook, so a sharded forward keeps it.
    setattr(override, USP_ATTENTION_OVERRIDE_ATTR, True)
    return override


def _real_strides(value: torch.Tensor) -> tuple[int, ...]:
    """A size-1 axis's stride is never read, so it is left out."""
    return tuple(step for step, size in zip(value.stride(), value.shape, strict=True) if size != 1)


def _spy_text_linears(model, sink: list) -> list[torch.nn.Module]:
    """Record (block, name, shape, strides) for each text Linear call."""
    wrapped: list[torch.nn.Module] = []
    for index, block in enumerate(model.double_blocks):
        for name in TEXT_LINEARS:
            module = block.get_submodule(name)

            def spy(value, module=module, index=index, name=name):
                sink.append((index, name, tuple(value.shape), _real_strides(value)))
                return type(module).forward(module, value)
            module.forward = spy
            wrapped.append(module)
    return wrapped


def _sharded_rows(case) -> dict[str, int]:
    """The rows each block kind's sharded Linears cover in this case."""
    text = case["qwen"] + case["byt5"] + case.get("clip", 0)
    image = math.prod(case["grid"]) + (math.prod(case["ref"]) if case.get("ref") else 0)
    return {"double_blocks": image, "single_blocks": text + image}


class _GemmLog:
    """Layout of every Linear GEMM run by stock and each rank, in call order."""

    def __init__(self, monkeypatch, stock) -> None:
        self.models: dict = {"stock": stock}
        self._monkeypatch = monkeypatch
        self._seen: list = []
        self._called: Counter = Counter()
        self._originals = torch.nn.functional.linear, torch.nn.Linear.__call__
        monkeypatch.setattr(torch.nn.functional, "linear", counting(self._originals[0], self._seen))
        monkeypatch.setattr(torch.nn.Linear, "__call__",
                            calling(self._originals[1], self._called, threading.Lock()))

    def pairs(self, batch: int) -> dict[str, set[tuple[Layout, Layout]]]:
        self._monkeypatch.setattr(torch.nn.functional, "linear", self._originals[0])
        self._monkeypatch.setattr(torch.nn.Linear, "__call__", self._originals[1])
        assert len(self.models) == 1 + WORLD, "the sharded forward was not given this log"
        return forward_pairs(attributed(self._seen, batch, self.models, self._called), WORLD)


def _probe_pairs(model, pairs: dict[str, set[tuple[Layout, Layout]]], case, batch: int) -> list[str]:
    """Replay every observed (stock, rank) Linear layout pair and report any that round apart."""
    generator = torch.Generator().manual_seed(3)
    rows = _sharded_rows(case)
    probed: dict[str, set[tuple[Layout, Layout]]] = {}
    found: list[str] = []
    with torch.no_grad():
        for path, path_pairs in sorted(pairs.items()):
            module = model.get_submodule(path)
            tried: set[tuple[Layout, Layout]] = set()
            for pair in sorted(path_pairs):
                stock_layout, rank_layout = pair
                if stock_layout.rows == rank_layout.rows:
                    segments = None
                elif path.startswith("double_blocks."):
                    segments = (rows["double_blocks"],)
                elif path.startswith("single_blocks."):
                    segments = (rows["single_blocks"],)
                else:
                    raise AssertionError(f"unexpected differing Linear layout at {path}: {pair}")
                if bits_differ(module, pair, segments, batch, WORLD, generator, tried=tried):
                    found.append(differing(path, pair))
            probed[path] = tried
    assert_the_probe_tried_what_the_forward_ran(pairs, probed)
    return found


def _inputs(case, batch):
    generator = torch.Generator().manual_seed(11 + batch)
    video = case.get("video", False)
    x = torch.randn(batch, 4, *case["grid"], generator=generator)
    context = torch.randn(batch, case["qwen"], CONTEXT_DIM, generator=generator)
    kwargs = {"txt_byt5": (torch.randn(batch, case["byt5"], BYT5_DIM, generator=generator)
                           if case["byt5"] else None)}
    if case.get("guidance"):
        kwargs["guidance"] = torch.full((batch,), 3.5)
    if case.get("clip"):
        kwargs["clip_fea"] = torch.randn(batch, case["clip"], VISION_DIM, generator=generator)
    if case.get("ref"):
        kwargs["ref_latent"] = torch.randn(batch, 4, *case["ref"], generator=generator)
    timesteps = torch.rand(batch, generator=generator)
    assert video == (len(case["grid"]) == 3)
    return x, timesteps, context, kwargs


def _stock(model, x, timesteps, context, kwargs):
    calls, linears = [], []
    wrapped = _spy_text_linears(model, linears)
    try:
        with torch.no_grad():
            out = model._forward(x, timesteps, context, transformer_options={
                "optimized_attention_override": _stock_attention(calls)}, **kwargs)
    finally:
        for module in wrapped:
            del module.forward
    return out, calls, linears


def _sharded(monkeypatch, models, x, timesteps, context, kwargs, *, gemm=None, rows_back=None):
    monkeypatch.setattr(hunyuan, "sp_rank", _rank)
    monkeypatch.setattr(chroma_text, "sp_rank", _rank)
    monkeypatch.setattr(chroma_text, "sp_world", lambda: WORLD)
    harness = _Recorder(WORLD, rows_back=rows_back)
    _install_stubs(monkeypatch, harness)
    if rows_back is not None:
        hand_back(monkeypatch, sys.modules, rows_back)
    attention = make_usp_attention("TORCH_FLASH")
    linears: dict[int, list] = {rank: [] for rank in range(WORLD)}
    if gemm is not None:
        gemm.models.update(enumerate(models))
    for rank, model in enumerate(models):
        _spy_text_linears(model, linears[rank])
        HunyuanAdapter().inject_usp(model, InjectionContext(
            topology_sp=WORLD, usp_attention=attention, pure_ulysses=True))
    outputs: list = [None] * WORLD
    errors: list = [None] * WORLD

    def body(rank):
        take_torch_thread_count()
        try:
            _LOCAL.rank = rank
            with torch.no_grad():
                outputs[rank] = models[rank]._forward(x, timesteps, context, transformer_options={
                    "optimized_attention_override": _stock_attention(harness.seen[rank])},
                    **kwargs)
        except BaseException as exc:  # re-raised in the test body
            errors[rank] = exc
            harness.fabric.barrier.abort()

    threads = [threading.Thread(target=body, args=(rank,)) for rank in range(WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    for error in errors:
        if error is not None:
            raise error
    return outputs, harness.seen, linears


# Rows per stream: text is vision + byt5 + Qwen rows, image is reference plus
# latent rows, and the joint stream of the single loop is their sum.
CASES = {
    "image-even-text-even-image": {"qwen": 6, "byt5": 4, "grid": (4, 4)},      # 10, 16, 26
    "image-odd-text": {"qwen": 5, "byt5": 4, "grid": (4, 4)},                  # 9, 16, 25
    "image-odd-image": {"qwen": 6, "byt5": 4, "grid": (3, 3)},                 # 10, 9, 19
    "image-odd-text-odd-image": {"qwen": 5, "byt5": 4, "grid": (3, 5)},        # 9, 15, 24
    "image-no-glyphs": {"qwen": 7, "byt5": 0, "grid": (4, 4)},                 # 7, 16, 23
    "image-guidance": {"qwen": 5, "byt5": 4, "grid": (3, 3), "guidance": True},  # 9, 9, 18
    "video-vision-odd-text": {"qwen": 5, "byt5": 3, "grid": (2, 3, 3), "clip": 3,
                              "guidance": True, "video": True},                # 11, 18, 29
    "video-vision-even": {"qwen": 6, "byt5": 4, "grid": (2, 2, 3), "clip": 2,
                          "video": True},                                      # 12, 12, 24
    # The released 720p t2v checkpoint has double blocks only (its header,
    # read 2026-10-06), so the joined stream runs no block before the gather.
    "video-no-single-blocks": {"qwen": 5, "byt5": 4, "grid": (2, 3, 3), "video": True,
                               "singles": 0},                                  # 9, 18, 27
}
# Stock's own forward writes into an einops repeat view for a reference latent
# (model.py `ref_latent_ids[..., 0] = -1`) and raises at batch 2, so the
# reference case runs at batch 1 only.
REFERENCE_CASE = {"qwen": 5, "byt5": 3, "grid": (1, 3, 3), "ref": (1, 2, 2),
                  "video": True}                                               # 8, 13, 21


def _assert_stock(monkeypatch, comfy_hunyuan, case, batch, *, held=None, rows_back=None):
    video = case.get("video", False)
    stock_model = _build(comfy_hunyuan, video=video, guidance=bool(case.get("guidance")),
                         singles=case.get("singles", 2))
    models = [copy.deepcopy(stock_model) for _ in range(WORLD)]
    x, timesteps, context, kwargs = _inputs(case, batch)
    gemm = _GemmLog(monkeypatch, stock_model)
    stock, stock_calls, stock_linears = _stock(stock_model, x, timesteps, context, kwargs)
    outputs, seen, linears = _sharded(monkeypatch, models, x, timesteps, context, kwargs,
                                      gemm=gemm, rows_back=rows_back)
    pairs = gemm.pairs(batch)
    found = _probe_pairs(stock_model, pairs, case, batch)
    tracker = _HELD if held is None else held
    tracker.measured.update(found)
    exact = not found
    why = "; ".join(found)

    labels = ([f"token refiner {i}" for i in range(2)]
              + [f"double {i}" for i in range(len(stock_model.double_blocks))]
              + [f"single {i}" for i in range(len(stock_model.single_blocks))])
    assert len(stock_calls) == len(labels)
    for rank in range(WORLD):
        assert len(seen[rank]) == len(labels), rank
        for label, (_s, *stock_qkv), (entry, *rank_qkv) in zip(
                labels, stock_calls, seen[rank], strict=True):
            for name, ours, theirs in zip("qkv", rank_qkv, stock_qkv, strict=True):
                assert tracker.same(ours, theirs, exact), (
                    f"rank {rank} {label}: the kernel's {name} ({entry} path, "
                    f"shape {tuple(ours.shape)}) differs from stock's {tuple(theirs.shape)}"
                    + (f" (loosened by {why})" if why else ""))
        assert linears[rank] == stock_linears, f"rank {rank}: a text Linear saw other rows"
        assert outputs[rank].shape == stock.shape
        assert torch.equal(outputs[rank], outputs[0])
        assert tracker.same(outputs[rank], stock, exact), (
            f"rank {rank} output differs from stock" + (f" (loosened by {why})" if why else ""))
    return pairs, found


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("name", list(CASES))
def test_two_rank_forward_matches_stock_bit_for_bit(monkeypatch, comfy_hunyuan, name, batch):
    _assert_stock(monkeypatch, comfy_hunyuan, CASES[name], batch)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("name,grid", [
    ("image-odd-text", (3, 5)), ("image-odd-text", (30, 30)), ("image-odd-text", (33, 33)),
    ("image-odd-text", (46, 46)), ("video-vision-odd-text", (3, 19, 19))])
def test_every_norm_on_a_rank_launches_at_one_gpus_rows(monkeypatch, comfy_hunyuan, name, grid, batch):
    """comfy-kitchen's fused AdaLN may pick its kernel by a call's rows, batch times rows,
    so a rank's half of a stream must launch as many rows as one GPU's call. Up to 0.2.41
    the limit was 1024 rows; from 0.2.42 on a GB10 takes one kernel at widths of 512 or
    more. The sizes put one GPU and a rank on the same side of 1024 and on both sides."""
    from comfy.ldm.flux import layers

    stock_norm = layers.modulated_norm
    launches: dict[object, list[int]] = {}

    def record(x, norm, scale, shift, modulation_dims=None):
        rank = getattr(_LOCAL, "rank", "one GPU")
        launches.setdefault(rank, []).append(math.prod(x.shape[:-1]))
        return stock_norm(x, norm, scale, shift, modulation_dims)

    monkeypatch.setattr(layers, "modulated_norm", record)
    case = {**CASES[name], "grid": grid}
    video = case.get("video", False)
    model = _build(comfy_hunyuan, video=video, guidance=bool(case.get("guidance")))
    x, timesteps, context, kwargs = _inputs(case, batch)
    _stock(model, x, timesteps, context, kwargs)
    (one_gpu,) = launches.values()
    rows = _sharded_rows(case)
    image, joint = batch * rows["double_blocks"], batch * rows["single_blocks"]
    assert Counter(one_gpu)[joint] == 2 and Counter(one_gpu)[image] >= 4
    launches.clear()
    _sharded(monkeypatch, [copy.deepcopy(model) for _ in range(WORLD)], x, timesteps, context, kwargs)
    assert launches == dict.fromkeys(range(WORLD), one_gpu)


def test_reference_latent_rows_match_stock_bit_for_bit(monkeypatch, comfy_hunyuan):
    _assert_stock(monkeypatch, comfy_hunyuan, REFERENCE_CASE, 1)


def test_observed_layout_probe_catches_equal_row_unequal_stride_and_view_drift(
    monkeypatch, comfy_hunyuan
):
    """Equal row counts with unequal strides are distinct layout pairs in the log
    and probe, a real 1-row-per-rank slice and a row-count-rounding host both
    loosen comparisons, and a one-row-at-a-time host loosens zero comparisons."""
    case = CASES["image-odd-text"]
    stock_model = _build(comfy_hunyuan, video=False, guidance=False, singles=2)
    linear = torch.nn.functional.linear
    # Equal row count (9 text rows) with unequal stride on a rank: stock dense, rank sliced.
    target = stock_model.double_blocks[0].txt_attn.qkv
    pair = (Layout.dense(2, 9, target.in_features), Layout.sliced(2, 9, target.in_features))
    assert pair[0].rows == pair[1].rows and pair[0] != pair[1]
    monkeypatch.setattr(torch.nn.functional, "linear", a_gemm_per_batch_item_rounds_apart(linear))
    found_equal_rows = _probe_pairs(stock_model, {"double_blocks.0.txt_attn.qkv": {pair}}, case, 2)
    assert len(found_equal_rows) == 1 and "double_blocks.0.txt_attn.qkv" in found_equal_rows[0]

    # Real 1-row-per-rank double-block slice: stock's 2-row slice does not fold, rank's 1-row slice folds.
    one_row_case = {"qwen": 5, "byt5": 4, "grid": (1, 2)}
    held_view = Comparisons()
    _pairs_v, found_view = _assert_stock(monkeypatch, comfy_hunyuan, one_row_case, 2, held=held_view)
    assert any("double_blocks." in item and "img_attn.proj" in item for item in found_view), found_view
    assert held_view.rounded > 0 and held_view.exact == 0

    # A host whose BLAS rounds a rank's sharded row count apart loosens comparisons cleanly:
    monkeypatch.setattr(torch.nn.functional, "linear",
                        a_gemm_of_these_rows_rounds_apart(linear, {2 * 8}))
    held_rows = Comparisons()
    _pairs_r, found_rows = _assert_stock(monkeypatch, comfy_hunyuan, case, 2, held=held_rows)
    assert found_rows and held_rows.rounded > 0 and held_rows.exact == 0

    # A host that runs one row at a time keeps every row's bits and loosens nothing:
    monkeypatch.setattr(torch.nn.functional, "linear", a_gemm_of_one_row_at_a_time(linear))
    held_exact = Comparisons()
    _pairs2, found_exact = _assert_stock(monkeypatch, comfy_hunyuan, case, 2, held=held_exact)
    assert not found_exact and held_exact.exact > 0 and held_exact.rounded == 0


def test_a_host_whose_gemm_keeps_its_bits_held_every_comparison_to_stocks_bits():
    """A comparison may hold float rounding only where the probe measured a Linear
    whose bits follow the layout. Where it measured none, no case above this test
    may have been loosened; where it measured one, the test skips and says so,
    since it can then tell nothing."""
    if _HELD.measured:
        pytest.skip(f"this host's GEMM gives a row other bits at a rank's layout, so "
                    f"{_HELD.rounded} comparisons held to float rounding and {_HELD.exact} to "
                    f"stock's bits; first of {len(_HELD.measured)}: {min(_HELD.measured)}")
    if not _HELD.exact and not _HELD.rounded:
        pytest.skip("no real-ComfyUI comparison ran in this session")
    assert _HELD.rounded == 0, "loosened though the probe measured nothing"


def test_real_comfy_block_selects_its_four_text_linears(comfy_hunyuan):
    ops, _model = comfy_hunyuan
    from comfy.ldm.flux.layers import DoubleStreamBlock

    def block(operations):
        return DoubleStreamBlock(16, 2, mlp_ratio=4.0, qkv_bias=True, dtype=torch.float32,
                                 device="cpu", operations=operations)

    for family in ("disable_weight_init", "manual_cast", "fp8_ops"):
        real = block(getattr(ops, family))
        selected = hunyuan._text_modules(real)
        assert [module for module, _ in selected] == [
            real.get_submodule(name) for name in TEXT_LINEARS], family
        assert [joint for _, joint in selected] == [False, True, False, False]
    mixed = block(ops.mixed_precision_ops({}, torch.float32))
    assert not isinstance(mixed.txt_attn.qkv, torch.nn.Linear)
    assert hunyuan._text_modules(mixed) == ()
