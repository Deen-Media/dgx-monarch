"""LTX under pure Ulysses hands its row-count-keyed kernels stock's row counts (real Comfy, CPU).

This builds comfy's own ``LTXAVModel`` at toy sizes in float32, with the per-head gates and the
cross-attention AdaLN LTX 2.3 ships, and comfy's own ``LTXVModel`` with and without the
cross-attention AdaLN (LTXV has no gates; its route wraps ``apply_cross_attention_adaln`` in the
block forward itself). Each runs stock ``_process_transformer_blocks`` once, then the adapter's
bound one on two rank threads through the real ``base.make_usp_attention`` dispatch.
Only the all-to-all, the sequence gather and the kernel are stubbed (the harness of
tests/test_flux_pad_exclusion.py). The claims:

* every gate projection call on a rank receives its stream's stock row count, the rank's rows
  first and equal to stock's gate input for those rows, then zero rows;
* every fused AdaLN call on a rank launches over its stream's stock row count;
* each rank's self-attentions reach comfy's paired rope helper as often as stock's do;
* under a per-frame noise mask each rank computes its video modulation from stock's own frame
  rows, one a frame, and never holds one row a token of the whole clip;
* each rank's gathered output equals stock's, and the two ranks' outputs equal each other.

"Equal" follows tests/test_flux3_comfy_exactness.py: bit equality on this rig's aarch64 CPU,
float32 rounding (allclose 2e-5) on x86, whose BLAS may pick another kernel for a halved row
count. Rank against rank is always exact, since both ranks hold the same gathered rows, and so
are the row counts, the call counts and the zero fill rows. On the rig's CPU the GEMM and
comfy-kitchen's eager kernels give a row the same bits at any row count, so the output claim
would hold here without the route too; it pins that the route changes nothing a CPU can see.
Whether cuBLAS and comfy-kitchen's CUDA kernels keep a row's bits at a rank's row count is the
hardware question the route exists for (docs/VALIDATION.md, LTX 2.3 T2V). Skips where ComfyUI
is not importable.
"""
from __future__ import annotations

import copy
import platform
import sys
import threading

import pytest
import torch

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from comfy_version_helpers import stock_module
from dgx_monarch.adapters import base, ltx_parity
from dgx_monarch.adapters.base import InjectionContext
from dgx_monarch.adapters.ltx import LTXAdapter
from module_location_helpers import from_checkout
from rank_thread_helpers import take_torch_thread_count
from test_flux_pad_exclusion import _LOCAL, _Harness, _install_stubs

WORLD = 2
V_HEADS, A_HEADS, HEAD_DIM = 4, 2, 8
V_DIM, A_DIM = V_HEADS * HEAD_DIM, A_HEADS * HEAD_DIM
CONTEXT_ROWS, BLOCKS = 5, 2
_EXACT_GEMM = platform.machine() == "aarch64"
# (video rows, audio rows, batch, per-token video timestep): even and odd video streams, a
# batch of two, a per-token timestep (its modulation shards with the rows), and audio padded
# on one side at a time. With both streams padded at once (13 video, 7 audio rows) the
# gathered video reads 3.7e-9 from stock on this CPU harness with or without the route, in
# the audio-video cross attention that drops pad rows on both sides; that predates the
# route and is outside what this file claims.
CASES = [(12, 0, 1, False), (13, 0, 1, False), (12, 0, 2, True), (13, 6, 1, False),
         (12, 7, 2, True)]
# (video rows, audio rows, batch, rows a frame) under a per-frame noise mask, as image to
# video and a guide set it: the split on a frame border, inside a frame, and inside a frame
# with a padded video stream.
FRAME_CASES = [(48, 0, 1, 12), (48, 6, 2, 16), (51, 6, 1, 17), (45, 0, 1, 9)]
# LTXV: (video rows, batch, per-token timestep, cross-attention AdaLN). At batch 2 a rank's shard
# and a padded attention's output are strided views; the odd batch-2 cases pin that the plain text
# cross attention and the ungated to_out get them contiguous, as stock's linears do.
LTXV_CASES = [(12, 1, False, True), (13, 1, False, True), (12, 2, True, True),
              (13, 2, False, True), (12, 1, False, False), (13, 2, True, False)]


def _same(candidate: torch.Tensor, reference: torch.Tensor) -> bool:
    """Equal bits where the GEMMs are known to agree per row, else float32 rounding."""
    if candidate.shape != reference.shape:
        return False
    if _EXACT_GEMM:
        return torch.equal(candidate, reference)
    return torch.equal(candidate, reference) or torch.allclose(
        candidate, reference, rtol=2e-5, atol=2e-5)


def _gap(candidate: torch.Tensor, reference: torch.Tensor) -> str:
    """The shapes and, where they match, the max abs difference, for an assertion message."""
    if candidate.shape != reference.shape:
        return f"shape {tuple(candidate.shape)} against stock's {tuple(reference.shape)}"
    return (f"shape {tuple(candidate.shape)}, max abs difference "
            f"{float((candidate - reference).abs().max()):.3g}")


def _comfy_dir() -> str | None:
    path = optional_comfy_dir()
    return str(path) if path is not None else None


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy_ltx():
    """Import real comfy on its CPU path, then put sys.modules back as found."""
    configured = comfy_dir_configured()
    comfy_dir = _comfy_dir()
    preserved = {n: m for n, m in sys.modules.items() if _is_comfy_module(n)}
    for name in preserved:
        sys.modules.pop(name, None)
    original_path, original_argv = list(sys.path), sys.argv
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        sys.argv = ["pytest-ltx-comfy-exactness", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_dir):
                pytest.skip("no ComfyUI on sys.path (comfy-canary job covers it)")
            import comfy.options as options
            options.enable_args_parsing()
            ops = pytest.importorskip("comfy.ops")
            model_module = stock_module("comfy.ldm.lightricks.model")
            av_module = stock_module("comfy.ldm.lightricks.av_model")
            quant_ops = stock_module("comfy.quant_ops")
        finally:
            sys.argv = original_argv
        yield ops, model_module, av_module, quant_ops
    finally:
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or (comfy_dir is not None and from_checkout(module, comfy_dir))]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        sys.path[:] = original_path


def _kernel(ops, q, k, v):
    """The one attention every side runs: comfy's CPU SDPA on (B, H, L, D)."""
    return ops.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())


class _Attention:
    """Stands in for native attention on stock's calls and the stock text cross attention."""

    def __init__(self, ops) -> None:
        self.ops = ops

    def __call__(self, _func, q, k, v, heads, mask=None, **kwargs):
        assert mask is None
        batch, rows, inner = q.shape
        q, k, v = (t.reshape(batch, -1, heads, inner // heads).transpose(1, 2) for t in (q, k, v))
        return _kernel(self.ops, q, k, v).transpose(1, 2).reshape(batch, rows, inner)


setattr(_Attention, base.USP_ATTENTION_OVERRIDE_ATTR, True)  # the rank calls ride our hook


class _KernelHarness(_Harness):
    """The flux harness with the real kernel in place of the tag-sorting one."""

    def __init__(self, world: int, ops) -> None:
        super().__init__(world, strict=False)
        self.ops = ops

    def attend(self, entry, q, k, v):  # (B, L, H, D) over the whole axis
        return _kernel(self.ops, *(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2)


def _toy(comfy_ltx):
    ops, _model_module, av_module, _quant_ops = comfy_ltx
    torch.manual_seed(2311)
    model = av_module.LTXAVModel(
        in_channels=8, audio_in_channels=8, cross_attention_dim=V_DIM,
        audio_cross_attention_dim=A_DIM, attention_head_dim=HEAD_DIM,
        audio_attention_head_dim=HEAD_DIM, num_attention_heads=V_HEADS,
        audio_num_attention_heads=A_HEADS, caption_channels=16, num_layers=BLOCKS,
        apply_gated_attention=True, cross_attention_adaln=True,
        # The text connectors run before the block loop and nothing here calls them;
        # at their production defaults (30 heads of 128, two layers) they hold 709M
        # float32 parameters, 2.8 GB a copy and three copies a case.
        connector_attention_head_dim=HEAD_DIM, connector_num_attention_heads=1,
        connector_num_layers=1,
        dtype=torch.float32, device="cpu", operations=ops.disable_weight_init)
    # comfy builds parameters with torch.empty; a checkpoint load fills them, and
    # ComfyUI freezes diffusion weights (comfy/model_base.py BaseModel.__init__:
    # requires_grad_(False)) so torch does not fold every 3-D Linear input into one GEMM.
    with torch.no_grad():
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, mean=0.0, std=0.05)
    model.requires_grad_(False)
    return model


def _rotation(generator, batch, rows, heads):
    angles = torch.rand(batch, rows, heads, HEAD_DIM // 2, generator=generator) * 6.2831853
    cos, sin = angles.cos(), angles.sin()
    matrix = torch.stack((cos, -sin, sin, cos), dim=-1)
    return (matrix.reshape(batch, rows, heads, HEAD_DIM // 2, 2, 2), True)


def _inputs(av_module, v_rows, a_rows, batch, per_token, frame_rows=None):
    """The block loop's arguments, built fresh each call: stock updates the streams in place.

    ``frame_rows`` gives the three video modulations one row a latent frame of that many tokens."""
    g = torch.Generator().manual_seed(v_rows * 1000 + a_rows * 10 + batch)
    vx = torch.randn(batch, v_rows, V_DIM, generator=g)
    ax = torch.randn(batch, a_rows, A_DIM, generator=g)
    context = [torch.randn(batch, CONTEXT_ROWS, V_DIM, generator=g),
               torch.randn(batch, CONTEXT_ROWS, A_DIM, generator=g)]
    compressed = av_module.CompressedTimestep

    def emb(rows, width):
        return torch.randn(batch, rows, width, generator=g) * 0.1

    def video(params):
        if frame_rows is not None:
            return compressed(emb(v_rows // frame_rows, params * V_DIM), frame_rows, per_frame=True)
        return compressed(emb(1, params * V_DIM), 4)

    video_ts = compressed(emb(v_rows, 9 * V_DIM), None) if per_token else video(9)
    # comfy builds the audio and cross-modal timesteps even with no audio latent
    # (LTXAV.process_timestep always passes a_timestep), one broadcast row each.
    audio_ts = emb(1, 9 * A_DIM)
    cross = [emb(1, 4 * A_DIM), video(4), video(1), emb(1, A_DIM)]
    timestep = [video_ts, audio_ts, cross, emb(1, 2 * V_DIM), emb(1, 2 * A_DIM)]
    pe = [(_rotation(g, batch, v_rows, V_HEADS), _rotation(g, batch, v_rows, A_HEADS)),
          (_rotation(g, batch, a_rows, A_HEADS), _rotation(g, batch, a_rows, A_HEADS))]
    return [vx, ax], context, timestep, pe


class _Spies:
    """Gate inputs, fused-AdaLN row counts and paired-rope calls, by rank (None for stock)."""

    def __init__(self, monkeypatch, comfy_ltx, models) -> None:
        ops, model_module, _av, quant_ops = comfy_ltx
        self.lock = threading.Lock()
        self.gates: dict = {}
        self.adaln: dict = {}
        self.paired: dict = {}
        gate_stream = {}
        for model in models:
            for block in model.transformer_blocks:
                for name, stream in ltx_parity.GATE_STREAMS:
                    gate = getattr(getattr(block, name, None), "to_gate_logits", None)
                    if gate is not None:
                        gate_stream[id(gate)] = (stream, name)
        linear_forward = ops.disable_weight_init.Linear.forward
        spies = self

        def linear(self, x, *args, **kwargs):
            key = gate_stream.get(id(self))
            if key is not None:
                spies._add(spies.gates, (key, x.clone()))
            return linear_forward(self, x, *args, **kwargs)

        rms_adaln = quant_ops.ck.rms_adaln

        def adaln(x, scale, shift, *args, **kwargs):
            spies._add(spies.adaln, tuple(x.shape[:-1]))
            return rms_adaln(x, scale, shift, *args, **kwargs)

        paired = model_module.apply_rotary_emb_qk

        def rope(q, k, pe):
            spies._add(spies.paired, tuple(q.shape))
            return paired(q, k, pe)

        # Patched before inject, so the bound gate captures the spy as stock's forward.
        monkeypatch.setattr(ops.disable_weight_init.Linear, "forward", linear)
        monkeypatch.setattr(quant_ops.ck, "rms_adaln", adaln)
        monkeypatch.setattr(model_module, "apply_rotary_emb_qk", rope)

    def _add(self, store, item):
        with self.lock:
            store.setdefault(getattr(_LOCAL, "rank", None), []).append(item)


def _compare(monkeypatch, comfy_ltx, model, make_call):
    """Stock's block loop on ``model``, then the bound one on a copy per rank thread.

    ``make_call()`` returns the loop's arguments and keywords, built fresh each call,
    since stock updates the streams in place.
    """
    ops = comfy_ltx[0]
    ranks = [copy.deepcopy(model) for _ in range(WORLD)]
    spies = _Spies(monkeypatch, comfy_ltx, [model, *ranks])
    # Stock runs on this thread as rank None; undone at teardown, so a later file in the
    # same process still reads rank 0 on its main thread.
    monkeypatch.setattr(_LOCAL, "rank", None, raising=False)
    with torch.no_grad():
        args, kwargs = make_call()
        stock = type(model)._process_transformer_blocks(
            model, *args, transformer_options={"optimized_attention_override": _Attention(ops)},
            self_attention_mask=None, **kwargs)

    _install_stubs(monkeypatch, _KernelHarness(WORLD, ops))
    kernel = base.make_usp_attention("TORCH_FLASH")
    for replica in ranks:
        LTXAdapter().inject_usp(replica, InjectionContext(
            topology_sp=WORLD, usp_attention=kernel, pure_ulysses=True))
    outputs: list = [None] * WORLD
    errors: list = [None] * WORLD

    def body(rank):
        take_torch_thread_count()
        try:
            _LOCAL.rank = rank
            with torch.no_grad():
                args, kwargs = make_call()
                outputs[rank] = ranks[rank]._process_transformer_blocks(
                    *args, transformer_options={"optimized_attention_override": _Attention(ops)},
                    **kwargs)
        except BaseException as exc:  # surfaced below with its rank
            errors[rank] = exc

    threads = [threading.Thread(target=body, args=(rank,)) for rank in range(WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    for rank, exc in enumerate(errors):
        if exc is not None:
            raise AssertionError(f"rank {rank} failed") from exc
    return stock, outputs, spies


def _run(monkeypatch, comfy_ltx, case):
    av_module = comfy_ltx[2]

    def make_call():
        x, context, timestep, pe = _inputs(av_module, *case)
        return (x, context, None, timestep, pe), {}

    return _compare(monkeypatch, comfy_ltx, _toy(comfy_ltx), make_call)


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"v{c[0]}-a{c[1]}-b{c[2]}-{'tok' if c[3] else 'bc'}")
def test_each_rank_launches_stock_row_counts_and_returns_stock_bits(monkeypatch, comfy_ltx, case):
    v_rows, a_rows, batch, _per_token = case
    stock, outputs, spies = _run(monkeypatch, comfy_ltx, case)
    stock_rows = {ltx_parity.VIDEO: v_rows, ltx_parity.AUDIO: a_rows}

    for rank, out in enumerate(outputs):
        assert _same(out[0], stock[0]), f"rank {rank} video differs from stock: {_gap(out[0], stock[0])}"
        assert torch.equal(out[0], outputs[0][0]), f"rank {rank} video differs from rank 0"
        if a_rows:
            assert _same(out[1], stock[1]), (
                f"rank {rank} audio differs from stock: {_gap(out[1], stock[1])}")
            assert torch.equal(out[1], outputs[0][1]), f"rank {rank} audio differs from rank 0"

    stock_gates = spies.gates.get(None, [])
    assert stock_gates, "stock ran no gate"
    for rank in range(WORLD):
        gates = spies.gates.get(rank, [])
        assert [key for key, _ in gates] == [key for key, _ in stock_gates]
        for ((stream, name), call), (_key, stock_call) in zip(gates, stock_gates, strict=True):
            rows = stock_rows[stream]
            local = -(-rows // WORLD)
            start = rank * local
            real = max(0, min(local, rows - start))
            assert call.shape == stock_call.shape == (batch, rows, call.shape[-1]), name
            # FLUX.3's at_stock_rows: the rank's rows first, pad rows included, then zero rows.
            mine, theirs = call[:, :real], stock_call[:, start:start + real]
            assert _same(mine, theirs), f"{name}: {_gap(mine, theirs)}"
            assert not call[:, local:].any(), f"{name}: the fill rows are not zero"

    for rank in range(WORLD):
        assert sorted(spies.adaln.get(rank, [])) == sorted(spies.adaln[None])
        assert all(shape[-1] in (v_rows, a_rows) for shape in spies.adaln[rank])

    expected_pairs = BLOCKS * (2 if a_rows else 1)
    assert len(spies.paired[None]) == expected_pairs
    for rank in range(WORLD):
        assert len(spies.paired.get(rank, [])) == expected_pairs, f"rank {rank} rope"


@pytest.mark.parametrize("case", FRAME_CASES, ids=lambda c: f"v{c[0]}-a{c[1]}-b{c[2]}-f{c[3]}")
def test_a_rank_modulates_from_stocks_frame_rows_and_returns_stock_bits(
        monkeypatch, comfy_ltx, case):
    """Every video modulation a block computes on a rank reads a tensor as large as stock's,
    one row a frame. One row a token of the whole clip, or of the rank's half, is what the
    loader's activation price does not hold."""
    v_rows, a_rows, batch, frame_rows = case
    av_module = comfy_ltx[2]
    held: dict = {}
    lock = threading.Lock()
    stock_expand = av_module.CompressedTimestep.expand_for_computation

    def expand_for_computation(self, table, *args, **kwargs):
        values = stock_expand(self, table, *args, **kwargs)
        with lock:
            held.setdefault(getattr(_LOCAL, "rank", None), []).append(
                (self.feature_dim, self.data.untyped_storage().nbytes()))
        return values

    monkeypatch.setattr(av_module.CompressedTimestep, "expand_for_computation",
                        expand_for_computation)

    def make_call():
        x, context, timestep, pe = _inputs(av_module, v_rows, a_rows, batch, False, frame_rows)
        return (x, context, None, timestep, pe), {}

    stock, outputs, _spies = _compare(monkeypatch, comfy_ltx, _toy(comfy_ltx), make_call)

    frames = v_rows // frame_rows
    assert held[None]
    assert {size for _width, size in held[None]} == {
        batch * frames * width * 4 for width, _size in held[None]}
    for rank, out in enumerate(outputs):
        assert held[rank] == held[None], f"rank {rank} holds more than stock's frame rows"
        assert _same(out[0], stock[0]), f"rank {rank} video differs from stock: {_gap(out[0], stock[0])}"
        assert torch.equal(out[0], outputs[0][0]), f"rank {rank} video differs from rank 0"
        if a_rows:
            assert _same(out[1], stock[1]), (
                f"rank {rank} audio differs from stock: {_gap(out[1], stock[1])}")
            assert torch.equal(out[1], outputs[0][1]), f"rank {rank} audio differs from rank 0"


def _timestep_widths(model, kind, mask, rows, batch=1):
    """Hidden widths a video row that stock's timestep rows take under ``mask``, the tensor
    ``KSampler`` hands the model, and whether stock reads the mask as uneven in some frame."""
    sigma = torch.full((batch,), 0.7)
    frames, height, width = mask.shape[2:]
    latent = torch.zeros(batch, 8, frames, height, width)
    video = model.patchifier.patchify((mask * sigma.view(-1, 1, 1, 1, 1))[:, :1])[0]
    with torch.no_grad():
        if kind == "av":
            audio = torch.zeros(batch, 8, 1, 1)      # one row of the toy's eight audio channels
            _x, _coords, extra = model._process_input([latent, audio], None, mask)
            streams, (head, _), _ = model._prepare_timestep(video, batch, torch.float32, a_timestep=sigma, **extra)
            held = [streams[0].data, streams[2][1].data, streams[2][2].data, head.data]
        else:
            extra = {}
            held = model._prepare_timestep(video, batch, torch.float32)[:2]
    storages = {tensor.untyped_storage()._cdata: tensor.untyped_storage().nbytes() for tensor in held}
    return sum(storages.values()) / (batch * rows * V_DIM * 4), extra.get("has_spatial_mask")


@pytest.mark.parametrize("name,uneven", [
    ("painted", True), ("one painted frame", True), ("spread guide", True),
    ("start image", False), ("solid", False), ("solid frames", False)])
def test_the_mask_price_is_what_stock_holds(monkeypatch, comfy_ltx, name, uneven):
    """The loader charges a noise mask that differs inside a frame the 15 hidden rows a video
    token that stock holds (``ltx25_calibration.LTX_MASK_ROW_BYTES``), and an even one the 5
    that stock makes before it keeps one a frame (``LTX_EVEN_MASK_ROW_BYTES``). ComfyUI's own
    mask resize and timestep code, at a grid no size of the mask divides."""
    from comfy.utils import reshape_mask

    from dgx_monarch import ltx25_calibration

    frames, height, width = 4, 5, 7
    rows = frames * height * width
    mask = {"painted": torch.ones(1, 64, 96), "one painted frame": torch.ones(frames, 64, 96),
            "solid": torch.full((1, 64, 96), 0.3),
            "solid frames": torch.cat([torch.zeros(9, 64, 96), torch.ones(16, 64, 96)])}.get(name)
    if name == "painted":
        mask[:, :32] = 0
    if name == "one painted frame":
        mask[2, :, :50] = 0
    if mask is None:
        mask = torch.ones(1, 1, frames, height, width)
        mask[:, :, 0] = 0
        if name == "spread guide":      # LTXVAddGuide.dilate_latent's mask, on the last frame
            mask[:, :, -1] = -1.0
            mask[:, :, -1, ::2, ::2] = 0.0
    else:
        mask = reshape_mask(mask.reshape(-1, 1, 64, 96), (1, 8, frames, height, width))[:, :1]
    # Every tensor stock makes one row a token, as it reaches the class that cuts it to frames.
    compressed, made = comfy_ltx[2].CompressedTimestep, []
    stock_init = compressed.__init__

    def init(self, tensor, *args, **kwargs):
        if tensor.shape[1] == rows:
            made.append(tensor)
        stock_init(self, tensor, *args, **kwargs)

    monkeypatch.setattr(compressed, "__init__", init)
    held, read_uneven = _timestep_widths(_toy(comfy_ltx), "av", mask, rows)
    assert read_uneven is uneven
    hidden = ltx25_calibration.LTX_VIDEO_DIM * 2
    priced = ltx25_calibration.LTX_MASK_ROW_BYTES / hidden
    assert held == (priced if uneven else priced / (height * width))
    assert sum(tensor.shape[-1] for tensor in made) / V_DIM == (
        priced if uneven else ltx25_calibration.LTX_EVEN_MASK_ROW_BYTES / hidden)
    # The video-only model has no per-frame form, and its rows are narrower.
    for cross_adaln, widths in ((False, 7), (True, 10)):
        held, _ = _timestep_widths(_toy_ltxv(comfy_ltx, cross_adaln), "v", mask, rows)
        assert held == widths <= priced


_PAIR_TOY = {
    "image_model": "ltxav", "in_channels": 128, "audio_in_channels": 128, "cross_attention_dim": 64,
    "audio_cross_attention_dim": 32, "attention_head_dim": 16, "audio_attention_head_dim": 16,
    "num_attention_heads": 4, "audio_num_attention_heads": 2, "caption_channels": 16, "num_layers": 1,
    "caption_proj_before_connector": True, "caption_projection_first_linear": False,
    "apply_gated_attention": True, "cross_attention_adaln": True, "connector_attention_head_dim": 16,
    "connector_num_attention_heads": 4, "audio_connector_num_attention_heads": 2, "connector_num_layers": 1}


def _clips_a_call(sides, latent, *, cfg, sampler="euler", mask=None, free=1 << 40):
    """The clips in each model call of one step of ComfyUI's own CFG guider on its LTX 2.3 class."""
    import comfy.model_base
    import comfy.model_patcher
    import comfy.samplers
    import comfy.supported_models

    from pad_rows_comfy_helpers import fill_parameters

    config = comfy.supported_models.LTXAV(dict(_PAIR_TOY))
    config.set_inference_dtype(torch.float32, None)
    model = comfy.model_base.LTXAV(config, device="cpu")
    fill_parameters(model.diffusion_model, 5, std=0.05)
    patcher = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    patcher.get_free_memory = lambda *_args, **_kwargs: free
    seen: list[int] = []
    model.diffusion_model.transformer_blocks[0].register_forward_pre_hook(
        lambda _module, args, kwargs: seen.append(int((args[0] if args else kwargs["x"])[0].shape[0])),
        with_kwargs=True)
    guider = comfy.samplers.CFGGuider(patcher)
    guider.set_conds(*sides)
    guider.set_cfg(cfg)
    with torch.no_grad():
        guider.sample(torch.randn_like(latent), latent, comfy.samplers.sampler_object(sampler),
                      torch.tensor([1.0, 0.0]), denoise_mask=mask, seed=1)
    return seen


def _text(rows, seed):
    generator = torch.Generator().manual_seed(seed)
    return [[torch.randn(1, rows, 96, generator=generator), {"unprocessed_ltxav_embeds": True}]]


class _VideoVAE:
    """What the guide nodes ask of the LTX video VAE."""

    downscale_index_formula = (8, 32, 32)

    def encode(self, pixels):
        return torch.zeros(1, 128, 1, pixels.shape[1] // 32, pixels.shape[2] // 32)


@pytest.mark.parametrize("frames", [1, 8, 9, 17, 25])
def test_a_guide_clip_is_cropped_to_the_frames_the_loader_prices(comfy_ltx, frames):
    """ComfyUI's Add Guide encodes the first 8n + 1 frames; ``latent_frames`` counts them as n + 1."""
    from comfy_extras import nodes_lt

    from dgx_monarch.ltx25_activation import latent_frames

    encoded = []

    class Counting(_VideoVAE):
        def encode(self, pixels):
            encoded.append(pixels.shape[0])
            return super().encode(pixels)

    nodes_lt.LTXVAddGuide.encode(Counting(), 6, 4, torch.zeros(frames, 128, 192, 3), (8, 32, 32))
    assert encoded == [8 * (latent_frames(frames) - 1) + 1]


@pytest.mark.parametrize("negative", ["short", "zeroed"])
@pytest.mark.parametrize("nodes", ["none", "frame rate", "guide", "cropped guide", "painted mask"])
def test_the_pair_the_loader_prices_is_one_call_of_two_clips(comfy_ltx, nodes, negative):
    """``ltx25_cfg_pair`` counts two clips for a video-only latent after these nodes. ComfyUI's
    own nodes write the conditionings, and texts of 700 and 12 rows both reach the model as 1024."""
    import nodes as core
    from comfy_extras import nodes_lt

    prompt = _text(700, 1)
    other = _text(12, 2) if negative == "short" else core.ConditioningZeroOut().zero_out(prompt)[0]
    latent = {"samples": torch.zeros(1, 128, 3, 4, 6)}
    mask = None
    if nodes != "none":
        prompt, other = nodes_lt.LTXVConditioning.execute(prompt, other, 24.0).result
    if "guide" in nodes:
        prompt, other, latent = nodes_lt.LTXVAddGuide.execute(
            prompt, other, _VideoVAE(), latent, torch.zeros(1, 128, 192, 3), 0, 1.0,
            attention_mask=torch.ones(1, 128, 192)).result
        assert latent["samples"].shape[2] == 4
        mask = latent["noise_mask"]
    if nodes == "cropped guide":
        prompt, other, latent = nodes_lt.LTXVCropGuides.execute(prompt, other, latent).result
        assert latent["samples"].shape[2] == 3
        mask = None
    if nodes == "painted mask":
        mask = torch.ones(1, 1, 3, 4, 6)
        mask[..., :2, :] = 0

    def call(**options):
        return _clips_a_call((prompt, other), latent["samples"], mask=mask, **options)

    assert call(cfg=3.0) == [2]
    assert call(cfg=1.0) == [1]
    assert call(cfg=1.0, sampler="euler_cfg_pp") == [2]


def test_a_text_past_1024_rows_does_not_join_the_negative(comfy_ltx):
    """Why the price asks for a text that surely stays within 1024 rows."""
    latent = torch.zeros(1, 128, 3, 4, 6)
    assert _clips_a_call((_text(1024, 1), _text(12, 2)), latent, cfg=3.0) == [2]
    assert _clips_a_call((_text(1025, 1), _text(12, 2)), latent, cfg=3.0) == [1, 1]


@pytest.mark.parametrize("flash", [True, False])
@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_where_one_clip_fits_comfyui_joins_the_pair(comfy_ltx, monkeypatch, degree, flash):
    """ComfyUI joins the pair where 1.5 times its estimate is free. On LTX 2.3 that is less than
    one clip alone costs a rank, so no pair that ComfyUI would split is priced as two clips.
    LTXV's own estimate is far more, and its price stays at one clip."""
    import comfy.model_base
    import comfy.model_management
    import comfy.supported_models

    from dgx_monarch import ltx25_activation

    monkeypatch.setattr(comfy.model_management, "xformers_enabled", lambda: False)
    monkeypatch.setattr(comfy.model_management, "pytorch_attention_flash_attention", lambda: flash)

    def asked(config, name, frames, height, width):
        config.set_inference_dtype(torch.bfloat16, None)
        model = getattr(comfy.model_base, name).__new__(getattr(comfy.model_base, name))
        torch.nn.Module.__init__(model)
        model.model_config, model.manual_cast_dtype = config, None
        model.memory_usage_factor, model.memory_usage_factor_conds = config.memory_usage_factor, ()
        model.memory_usage_shape_process = {}
        model.get_dtype_inference = lambda: torch.bfloat16
        return 1.5 * model.memory_required([2, 128, frames, height, width], cond_shapes={})

    for frames, height, width in ((16, 17, 30), (16, 22, 40), (46, 68, 120)):
        rows = frames * height * width
        clip = ltx25_activation.activation_bytes(ltx25_activation.LTXRows(video=rows, resolved=True), degree)
        clip -= ltx25_activation.floor_bytes(degree)
        assert asked(comfy.supported_models.LTXAV({"image_model": "ltxav"}), "LTXAV", frames, height, width) < clip
        assert asked(comfy.supported_models.LTXV({"image_model": "ltxv"}), "LTXV", frames, height, width) > clip


@pytest.mark.parametrize("rank", range(WORLD))
def test_a_rank_of_a_padded_clip_copies_less_than_the_mask_price_says(monkeypatch, comfy_ltx, rank):
    """An even clip's rows are a view of stock's tensor and cost nothing more; a padded one's
    are the rank's own, in 14 widths. ``ltx25_calibration.LTX_MASK_PAD_ROW_BYTES`` charges more
    than those, for what two DGX Sparks took."""
    from dgx_monarch import ltx25_calibration
    from dgx_monarch.adapters import ltx

    _install_stubs(monkeypatch, _KernelHarness(WORLD, comfy_ltx[0]))
    monkeypatch.setattr(_LOCAL, "rank", rank, raising=False)
    for rows, copied in ((12, False), (13, True)):
        _x, _context, (video, _audio, cross, *_), _pe = _inputs(comfy_ltx[2], rows, 0, 1, True)
        cross = [comfy_ltx[2].CompressedTimestep(torch.zeros(1, rows, part.feature_dim), None) for part in cross[1:3]]
        own = 0
        for stream in (video, *cross):
            shard = ltx._shard_timestep(stream).data
            assert shard.shape[1] == (rows + 1) // WORLD
            if shard.untyped_storage()._cdata != stream.data.untyped_storage()._cdata:
                own += shard.untyped_storage().nbytes()
        widths = own / ((rows + 1) // WORLD * V_DIM * 4)
        assert widths == (14 if copied else 0)
        assert widths < ltx25_calibration.LTX_MASK_PAD_ROW_BYTES / (ltx25_calibration.LTX_VIDEO_DIM * 2)


def test_outside_the_block_loop_every_bound_call_is_stocks(monkeypatch, comfy_ltx):
    """A bound block run with no shard geometry is stock's code on stock's rows: the same
    GEMM shapes, so its bits equal stock's on every machine."""
    ops, _model_module, av_module, _quant_ops = comfy_ltx
    model = _toy(comfy_ltx)
    replica = copy.deepcopy(model)
    ltx_parity.bind_stock_row_parity(replica, ltx_parity.StockRows())
    options = {"optimized_attention_override": _Attention(ops)}
    with torch.no_grad():
        outs = []
        for subject in (model, replica):
            x, context, timestep, pe = _inputs(av_module, 12, 6, 1, False)
            outs.append(type(subject)._process_transformer_blocks(
                subject, x, context, None, timestep, pe, transformer_options=options))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def test_every_ltxav_gate_is_bound_and_named_with_its_stream(comfy_ltx):
    model = _toy(comfy_ltx)
    gates = ltx_parity.bind_stock_row_parity(model, ltx_parity.StockRows())
    assert gates == BLOCKS * len(ltx_parity.GATE_STREAMS)
    for block in model.transformer_blocks:
        for name, _stream in ltx_parity.GATE_STREAMS:
            assert "forward" in vars(getattr(block, name).to_gate_logits)
        assert "forward" in vars(block) and ltx_parity.TEXT_CROSS_METHOD in vars(block)


def _toy_ltxv(comfy_ltx, cross_adaln):
    ops, model_module = comfy_ltx[0], comfy_ltx[1]
    torch.manual_seed(2312)
    model = model_module.LTXVModel(
        in_channels=8, cross_attention_dim=V_DIM, attention_head_dim=HEAD_DIM,
        num_attention_heads=V_HEADS, caption_channels=16, num_layers=BLOCKS,
        cross_attention_adaln=cross_adaln, dtype=torch.float32, device="cpu",
        operations=ops.disable_weight_init)
    with torch.no_grad():
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, mean=0.0, std=0.05)
    model.requires_grad_(False)
    return model


def _ltxv_call(v_rows, batch, per_token, cross_adaln):
    """LTXV's block loop arguments: one stream, one timestep tensor, the prompt timestep apart."""
    g = torch.Generator().manual_seed(v_rows * 100 + batch * 10 + per_token + 2 * cross_adaln)
    x = torch.randn(batch, v_rows, V_DIM, generator=g)
    context = torch.randn(batch, CONTEXT_ROWS, V_DIM, generator=g)
    params = 9 if cross_adaln else 6
    timestep = torch.randn(batch, v_rows if per_token else 1, params * V_DIM, generator=g) * 0.1
    pe = _rotation(g, batch, v_rows, V_HEADS)
    kwargs = {}
    if cross_adaln:
        kwargs["prompt_timestep"] = torch.randn(batch, 1, 2 * V_DIM, generator=g) * 0.1
    return (x, context, None, timestep, pe), kwargs


@pytest.mark.parametrize("case", LTXV_CASES,
                         ids=lambda c: f"v{c[0]}-b{c[1]}-{'tok' if c[2] else 'bc'}-{'xadaln' if c[3] else 'plain'}")
def test_ltxv_launches_every_fused_adaln_at_stock_rows_and_returns_stock_bits(
        monkeypatch, comfy_ltx, case):
    """LTXV's route wraps ``apply_cross_attention_adaln`` in the block forward itself."""
    v_rows, _batch, _per_token, cross_adaln = case
    stock, outputs, spies = _compare(monkeypatch, comfy_ltx, _toy_ltxv(comfy_ltx, cross_adaln),
                                     lambda: _ltxv_call(*case))
    for rank, out in enumerate(outputs):
        assert _same(out, stock), f"rank {rank} differs from stock: {_gap(out, stock)}"
        assert torch.equal(out, outputs[0]), f"rank {rank} differs from rank 0"
    assert not spies.gates, "an LTXV block ran a gate projection"
    # The self-attention norm in every block, and the text cross attention's with its AdaLN.
    expected_norms = BLOCKS * (2 if cross_adaln else 1)
    assert len(spies.adaln[None]) == expected_norms
    for rank in range(WORLD):
        assert sorted(spies.adaln.get(rank, [])) == sorted(spies.adaln[None]), f"rank {rank}"
        assert all(shape[-1] == v_rows for shape in spies.adaln[rank])
        assert len(spies.paired.get(rank, [])) == len(spies.paired[None]) == BLOCKS, f"rank {rank} rope"


@pytest.mark.parametrize("exact", [True, False], ids=["aarch64", "x86"])
def test_the_comparison_admits_float32_rounding_off_aarch64_and_refuses_a_real_error(
        monkeypatch, exact):
    """The helper on both branches, whatever this machine is: on x86 a rounding-sized gap
    passes and a 1e-3 error fails, and on aarch64 any gap fails."""
    monkeypatch.setattr(sys.modules[__name__], "_EXACT_GEMM", exact)
    reference = torch.linspace(-1.0, 1.0, 64).reshape(2, 32)
    rounded = reference + 1e-7
    assert _same(reference.clone(), reference)
    assert _same(rounded, reference) is (not exact)
    assert not _same(reference + 1e-3, reference)
    assert not _same(reference[:1], reference)
    assert "max abs difference 0.001" in _gap(reference + 1e-3, reference)
