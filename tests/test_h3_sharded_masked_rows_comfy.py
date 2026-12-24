"""MiniMax H3's sharded forward against stock at one to four ranks, with and without latent masks (real ComfyUI, CPU).

Stock runs a latent-masked row at its own time: a row with mask value m runs
at ``1 - m * sigma``, clamped at the condition time for a kept row, so the
modulation of a masked stream is either one moved segment time or one row per
packed row (``MiniMaxH3Model._forward``; the same text in ComfyUI 0.45.0,
v0.49.1 and master). ComfyUI's sequential window sampling holds the frames it carries from
one window into the next with such a mask. The pack's helpers
(adapters/minimax_h3_packing.py: ``masked_row_times``, ``h3_modulation_plan``,
``per_row_flags``, ``local_mod_segments``) must give stock's times, rows and
head rows, which the first tests read out of stock's own forward.

The rest drive the bound forward on rank threads with the harness of
tests/test_flux_pad_exclusion.py (as tests/test_flux3_comfy_exactness.py
does): only the all-to-all, the sequence gather and the attention kernel are
stubbed, and the stub kernel is stock's own ``optimized_attention`` on the
full rows, so the arithmetic is stock's. Each rank's output must equal
stock's, the outer forward's and the inner ``_forward``'s alike (the outer
forward multiplies by the mask, which would hide the rows a zero mask keeps),
for each of six masks: a user's soft spatial mask, the frames and audio a
sequential window carries, both together, all ones, all zeros, and a mask on
the audio rows alone. The layouts cover a sequence that splits evenly, one
that pads, an odd latent grid that stock pads to the patch size, and an
unpadded ring of two; three masks also run at three and four Ulysses ranks
and at a ring degree of two over four ranks.

One rank runs every GEMM on stock's own rows, so it must give stock's bits on
any CPU. Two or more ranks run each Linear on a share of the rows: ``_same``
compares by bits on aarch64 and within float32 rounding elsewhere
(tests/test_flux3_comfy_exactness.py), so the comfy canary's x86 runner checks
those cells within that tolerance, not by bits. Bit identity at two to four
ranks is shown on aarch64 on CPU, and on GB10 it is a hardware leg.
"""
from __future__ import annotations

import copy
import inspect
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from comfy_version_helpers import H3_RELEASE, skip_or_fail
from dgx_monarch.adapters import base
from dgx_monarch.adapters import minimax_h3 as adapter_module
from dgx_monarch.adapters.base import InjectionContext, UnsupportedModelError
from dgx_monarch.adapters.minimax_h3 import MiniMaxH3Adapter
from dgx_monarch.adapters.minimax_h3_packing import (
    h3_modulation_plan,
    local_mod_segments,
    masked_row_times,
    pad_row_index,
    per_row_flags,
)
from dgx_monarch.refusal import RefusalClass, parse_refusal_tag
from module_location_helpers import from_checkout
from rank_thread_helpers import take_torch_thread_count
from test_flux3_comfy_exactness import _same
from test_flux_pad_exclusion import _LOCAL, _a_ranks_rows_back, _Harness, _install_stubs, _rank

TEXT_DIM = 40
# (text rows, latent frames, latent (height, width), audio frames): packed rows 20, 21 and 29.
LAYOUTS = {"even": (6, 2, (4, 4), 3), "padded": (5, 2, (4, 4), 4), "odd-grid": (5, 2, (5, 5), 3)}
MASKS = ("user", "carry", "carry-and-user", "all-ones", "all-zeros", "audio")


@pytest.fixture(autouse=True)
def one_blas_thread():
    """Hold one CPU thread on both sides so x86_64 BLAS reductions compare forwards, not thread schedules."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy", "nodes", "node_helpers") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy():
    """Import real ComfyUI, then leave sys.modules as found."""
    configured = comfy_dir_configured()
    comfy_path = optional_comfy_dir()
    comfy_dir = str(comfy_path) if comfy_path is not None else None
    preserved = {n: m for n, m in sys.modules.items() if _is_comfy_module(n)}
    for name in preserved:
        sys.modules.pop(name, None)
    path_before = list(sys.path)
    argv_before = sys.argv
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        sys.argv = ["pytest-h3-masked-rows", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_path):
                pytest.skip("no ComfyUI on sys.path (comfy-canary job covers it)")
            import comfy.options as options
            options.enable_args_parsing()
            try:
                import comfy.ldm.minimax.model as h3
            except ModuleNotFoundError as exc:
                if exc.name in {"comfy.ldm", "comfy.ldm.minimax", "comfy.ldm.minimax.model"}:
                    skip_or_fail(options, f"MiniMax H3 ({exc.name})", since=H3_RELEASE)
                raise
            import comfy.ldm.modules.attention as attention
            import comfy.ops
        finally:
            sys.argv = argv_before
        yield SimpleNamespace(h3=h3, ops=comfy.ops, attention=attention)
    finally:
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or (comfy_dir is not None and from_checkout(module, comfy_dir))]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        sys.path[:] = path_before


def _tiny(comfy, pdd_steps=1, heads=2):
    """A two-block MiniMax H3 DiT, two heads so two ranks split them (or ``heads`` of 24)."""
    torch.manual_seed(0)
    model = comfy.h3.MiniMaxH3Model(
        hidden_size=24 * heads, num_layers=2, token_refiner_num_layers=1, num_attention_heads=heads,
        attention_head_dim=24, ffn_hidden_size=64, text_dim=TEXT_DIM, time_embed_dim=16,
        rope_inv_freq_len=4, adaln_curve_grid=33, pdd_steps=pdd_steps, dtype=torch.float32,
        operations=comfy.ops.disable_weight_init)
    with torch.no_grad():
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if name.endswith("inv_freq"):
                tensor.copy_(1.0 / (10000 ** (torch.arange(tensor.numel()) / tensor.numel())))
            elif "norm" in name and name.endswith("weight"):
                tensor.copy_(1.0 + 0.1 * torch.randn_like(tensor))
            else:
                tensor.copy_(0.2 * torch.randn_like(tensor))
    return model.requires_grad_(False)


def _inputs(comfy, layout="padded", sigma=0.6):
    text, frames, lat, audio_t = LAYOUTS[layout]
    generator = torch.Generator().manual_seed(3)
    video = torch.randn(1, 24, frames, *lat, generator=generator)
    audio = torch.randn(1, 32, 2, audio_t, generator=generator)
    context = torch.randn(1, text, TEXT_DIM, generator=generator)
    timestep = torch.tensor([sigma * 1000.0])
    padded = tuple(-(-side // 2) * 2 for side in lat)
    payload = {"seed": 7, "audio_scale": 4.0,
               "layout": comfy.h3.PackedLayout(text, frames, *padded, audio_t)}
    options = {"minimax_h3_sigma_shift_video": 12.0, "minimax_h3_sigma_shift_audio": 3.0,
               "sample_sigmas": torch.tensor([1.0, sigma, 0.0]), "sigmas": timestep / 1000.0}
    return SimpleNamespace(x=[video, audio], timestep=timestep, context=context,
                           options=options, payload=payload)


def _masks(kind, inputs):
    """The latent masks stock's samplers send: video [1, 1, T, H, W], audio [1, 1, 2, T]."""
    video, audio = inputs.x
    frames, height, width = video.shape[2:]
    generator = torch.Generator().manual_seed(11)
    # A soft spatial mask with kept, partial and fully generated patches.
    user = torch.rand(1, 1, frames, height, width, generator=generator)
    user[..., : height // 2, :] = 1.0
    user[..., -1:, -1:] = 0.0
    carry = torch.ones(1, 1, frames, height, width)
    carry[:, :, 0] = 0.0                       # the carried first frame is held
    audio_carry = torch.ones(1, 1, 2, audio.shape[-1])
    audio_carry[..., 0] = 0.0                  # and the audio overlap with it
    return {
        "user": {"denoise_mask": user},
        "carry": {"denoise_mask": carry, "audio_denoise_mask": audio_carry},
        "carry-and-user": {"denoise_mask": carry * user, "audio_denoise_mask": audio_carry},
        "all-ones": {"denoise_mask": torch.ones(1, 1, frames, height, width),
                     "audio_denoise_mask": torch.ones(1, 1, 2, audio.shape[-1])},
        "all-zeros": {"denoise_mask": torch.zeros(1, 1, frames, height, width),
                      "audio_denoise_mask": torch.zeros(1, 1, 2, audio.shape[-1])},
        "audio": {"audio_denoise_mask": torch.linspace(0.0, 1.0, 2 * audio.shape[-1]).reshape(
            1, 1, 2, audio.shape[-1])},
    }[kind]


def _video_levels(comfy, kind, inputs, masks):
    """How many distinct times stock gives the video rows: 0 when it sees no mask."""
    mask = masks.get("denoise_mask")
    if mask is None:
        return 0
    layout = inputs.payload["layout"]
    values = comfy.h3.mask_row_values(mask[0, 0].to(torch.float32), *layout.signature[1:4])
    return 0 if values is None else int(values.unique().numel())


class _KernelHarness(_Harness):
    """Runs stock's attention kernel on the full rows stock would hand it."""

    def __init__(self, world, kernel):
        super().__init__(world, strict=False)
        self.kernel = kernel
        self.seen: dict[int, list] = {rank: [] for rank in range(world)}

    def attend(self, entry, q, k, v):
        local = q.shape[1]
        self.seen[_rank()].append((entry, local, k.shape[1]))
        if entry == "xfuser":
            q = torch.cat(self.fabric.exchange(q), dim=1)
        heads = q.shape[2]
        out = self.kernel(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), heads,
                          skip_reshape=True, skip_output_reshape=True).transpose(1, 2)
        rank = _rank()
        return _a_ranks_rows_back(out, self.world, rank) if entry == "xfuser" else out


def _call(model, inputs, inner, masks):
    method = model._forward if inner else model.forward
    with torch.inference_mode():
        return method(inputs.x, inputs.timestep, inputs.context, dict(inputs.options),
                      minimax_payload=dict(inputs.payload), **masks)


def _sharded(comfy, monkeypatch, model, inputs, world, *, ring=1, inner=False, masks=None):
    """The bound forward on ``world`` rank threads; every rank's output and what attention saw."""
    harness = _KernelHarness(world, comfy.attention.optimized_attention)
    _install_stubs(monkeypatch, harness, ring_world=ring)
    monkeypatch.setattr(adapter_module, "sp_world", lambda: world)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    models = [copy.deepcopy(model) for _ in range(world)]
    for rank_model in models:
        MiniMaxH3Adapter().inject_usp(rank_model, InjectionContext(
            topology_sp=world, usp_attention=dispatch, pure_ulysses=ring == 1))
    outputs: list = [None] * world
    errors: list = [None] * world

    def body(rank):
        take_torch_thread_count()
        try:
            _LOCAL.rank = rank
            outputs[rank] = _call(models[rank], inputs, inner, masks or {})
        except BaseException as exc:  # re-raised in the test body
            errors[rank] = exc
            harness.fabric.barrier.abort()

    threads = [threading.Thread(target=body, args=(rank,)) for rank in range(world)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads), "a rank thread hung"
    raised = [error for error in errors if error is not None]
    # A rank's own error first: its peers then meet a broken barrier.
    for error in raised:
        if not isinstance(error, threading.BrokenBarrierError):
            raise error
    for error in raised:
        raise error
    assert all("_forward" in vars(rank_model) for rank_model in models)
    return outputs, harness


def _assert_stock_bits(outputs, stock):
    """Every rank gives stock's output: bits at one rank, ``_same`` at two."""
    compare = torch.equal if len(outputs) == 1 else _same
    for rank_out in outputs:
        assert compare(rank_out[0], stock[0]), "video differs from stock"
        assert compare(rank_out[1], stock[1]), "audio differs from stock"
        assert torch.equal(outputs[0][0], rank_out[0]) and torch.equal(outputs[0][1], rank_out[1])
    assert stock[0].abs().sum() > 0 or stock[1].abs().sum() > 0


def _stock_plan(comfy, monkeypatch, model, inputs, masks):
    """What stock's own forward builds: unique times, block segments and head segments."""
    seen = {}
    real_embed, real_blocks = comfy.h3.MiniMaxH3Model._time_embedding, comfy.h3.MiniMaxH3Model._run_blocks
    real_head = type(model.final_layer).forward

    def time_embedding(self, unique_t, *args, **kwargs):
        seen["unique_t"] = list(unique_t)
        return real_embed(self, unique_t, *args, **kwargs)

    def run_blocks(self, h, t_emb, mod_segments, *args, **kwargs):
        seen["segments"] = list(mod_segments)
        return real_blocks(self, h, t_emb, mod_segments, *args, **kwargs)

    def head(self, x, t_emb, video_seg, audio_seg, *args):
        seen["head"] = (video_seg[2], audio_seg[2])
        return real_head(self, x, t_emb, video_seg, audio_seg, *args)

    monkeypatch.setattr(comfy.h3.MiniMaxH3Model, "_time_embedding", time_embedding)
    monkeypatch.setattr(comfy.h3.MiniMaxH3Model, "_run_blocks", run_blocks)
    monkeypatch.setattr(type(model.final_layer), "forward", head)
    try:
        _call(model, inputs, True, masks)
    finally:
        monkeypatch.setattr(comfy.h3.MiniMaxH3Model, "_time_embedding", real_embed)
        monkeypatch.setattr(comfy.h3.MiniMaxH3Model, "_run_blocks", real_blocks)
        monkeypatch.setattr(type(model.final_layer), "forward", real_head)
    rows = torch.zeros(inputs.payload["layout"].seq_len, dtype=torch.long)
    for start, stop, row in seen["segments"]:
        rows[start:stop] = row
    return seen["unique_t"], rows, seen["head"]


def _pack_plan(comfy, inputs, masks):
    layout = inputs.payload["layout"]
    sigma_v = (inputs.timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
    t_v = float(1.0 - sigma_v)
    t_a = float(1.0 - comfy.h3.time_shift_sigma(sigma_v, 12.0, 3.0))
    masked = masked_row_times(
        masks.get("denoise_mask"), masks.get("audio_denoise_mask"), comfy.h3.mask_row_values,
        layout.signature[1:4], sigma_v, t_v, t_a,
        (comfy.h3.VISUAL_COND_TIMESTEP, comfy.h3.AUDIO_COND_TIMESTEP))
    unique_t, rows, video_row, audio_row = h3_modulation_plan(
        layout, inputs.payload, t_v, t_a, comfy.h3.VISUAL_COND_TIMESTEP,
        comfy.h3.AUDIO_COND_TIMESTEP, masked=masked)
    return masked, unique_t, rows, (video_row, audio_row)


def _same_row(ours, stock):
    if isinstance(stock, torch.Tensor):
        return isinstance(ours, torch.Tensor) and torch.equal(ours, stock)
    return not isinstance(ours, torch.Tensor) and ours == stock


@pytest.mark.parametrize("sigma", [1.0, 0.6, 0.1])
@pytest.mark.parametrize("kind", MASKS)
def test_the_plan_gives_stocks_times_rows_and_head_rows(comfy, monkeypatch, kind, sigma):
    inputs = _inputs(comfy, "odd-grid", sigma)
    masks = _masks(kind, inputs)
    stock_t, stock_rows, stock_head = _stock_plan(comfy, monkeypatch, _tiny(comfy), inputs, masks)
    masked, unique_t, rows, head = _pack_plan(comfy, inputs, masks)
    assert unique_t == stock_t
    assert torch.equal(rows, stock_rows)
    assert _same_row(head[0], stock_head[0]) and _same_row(head[1], stock_head[1])
    # Each kind is the case it claims, as stock itself reads the mask.
    levels = _video_levels(comfy, kind, inputs, masks)
    expected = {"user": "several", "carry": "several", "carry-and-user": "several",
                "all-ones": 0, "all-zeros": 1, "audio": 0}[kind]
    assert levels > 1 if expected == "several" else levels == expected
    assert (masked is None) == (kind == "all-ones")


@pytest.mark.parametrize("level", [0.9995, 0.999, 255 / 256])
def test_video_patch_generation_threshold(comfy, level):
    """Both forwards use this helper. Check its boundary without either forward."""
    mask = torch.full((1, 2, 4), level)
    mask[0, 0, 0] = 0
    mask[..., 2:] = 1
    values = comfy.h3.mask_row_values(mask, 1, 2, 4)
    if level >= 0.999:
        assert values is None
    else:
        assert torch.equal(values, torch.tensor([255 / 256, 1.0]))


def test_the_shared_output_head_modulates_each_row_independently(comfy):
    head = _tiny(comfy).final_layer
    head.norm = torch.nn.Identity()
    x = torch.tensor([[9., 9.], [1., 2.], [4., 5.]])
    shift = torch.tensor([[3., 4.], [5., 6.]])
    scale = torch.tensor([[1., 2.], [3., 4.]])
    actual = head._modulate(x, shift, scale, (1, 3, torch.tensor([1, 0])))
    assert torch.equal(actual, torch.tensor([[9., 16.], [11., 19.]]))


@pytest.mark.parametrize("case", [
    "near-zero", "audio-above", "audio-below", "flat-video", "keyframe", "augmentation",
])
def test_mask_boundaries_match_stock_in_the_plan_and_forward(comfy, monkeypatch, case):
    inputs = _inputs(comfy, "padded", sigma=0.0009 if case == "near-zero" else 0.6)
    masks = _masks("carry", inputs)
    if case in ("audio-above", "audio-below"):
        level = 0.9995 if case == "audio-above" else 255 / 256
        masks = {"audio_denoise_mask": torch.full_like(masks["audio_denoise_mask"], level)}
    elif case == "flat-video":
        masks = {"denoise_mask": torch.full_like(masks["denoise_mask"], 0.5)}
    elif case == "keyframe":
        # The same row count lets a mistaken substitution produce plausible values.
        guide = inputs.x[0].flip(2)
        guides = [{"resolved_frame_index": 0, "latent": guide}]
        layout = comfy.h3.PackedLayout(*inputs.payload["layout"].signature, keyframes=guides)
        inputs.payload.update(layout=layout, keyframes=guides, cond_video_latents=[guide])
    elif case == "augmentation":
        inputs.payload.update(visual_cond_noise_aug=0.65, audio_cond_noise_aug=0.85)

    model = _tiny(comfy)
    stock_t, stock_rows, stock_head = _stock_plan(comfy, monkeypatch, model, inputs, masks)
    masked, times, rows, head = _pack_plan(comfy, inputs, masks)
    assert times == stock_t
    assert torch.equal(rows, stock_rows)
    assert _same_row(head[0], stock_head[0]) and _same_row(head[1], stock_head[1])
    if case.startswith("audio-"):
        assert (masked is None) == (case == "audio-above")
    for inner in (True, False):
        stock = _call(model, inputs, inner, masks)
        outputs, _ = _sharded(comfy, monkeypatch, model, inputs, 2, inner=inner, masks=masks)
        _assert_stock_bits(outputs, stock)


@pytest.mark.parametrize("layout", ["padded", "odd-grid"])
def test_a_masked_padded_ring_refuses_before_any_block(comfy, monkeypatch, layout):
    def unexpected_block(*args, **kwargs):
        pytest.fail("a padded ring reached a block without a waiver")

    model = _tiny(comfy)
    inputs = _inputs(comfy, layout)
    monkeypatch.setattr(adapter_module.accuracy_waiver, "waived", lambda guard: False)
    monkeypatch.setattr(comfy.h3.DiTBlock, "forward", unexpected_block)
    with pytest.raises(UnsupportedModelError, match="1 divisibility pad row") as caught:
        _sharded(comfy, monkeypatch, model, inputs, 2, ring=2, masks=_masks("carry", inputs))
    tag = parse_refusal_tag(str(caught.value))
    assert tag.refusal_class is RefusalClass.KNOWN_WRONG
    assert tag.guard == "ring_pad:minimax_h3" and tag.waivable


@pytest.mark.parametrize("kind", ["user", "carry", "audio"])
def test_each_ranks_segments_cover_its_rows_in_stocks_forms(comfy, kind):
    inputs = _inputs(comfy, "padded")
    masks = _masks(kind, inputs)
    masked, _unique_t, rows, _head = _pack_plan(comfy, inputs, masks)
    layout = inputs.payload["layout"]
    padded_len = -(-layout.seq_len // 2) * 2
    rows = pad_row_index(rows, padded_len)
    flags = pad_row_index(per_row_flags(layout, masked), padded_len)
    per_row_kinds = {"video"} if masked.video_rows is not None else set()
    per_row_kinds |= {"audio"} if masked.audio_rows is not None else set()
    assert per_row_kinds, "this case must give a stream one time per row"
    expected = torch.zeros(padded_len, dtype=torch.long)
    for start, stop, segment_kind in layout.segments:
        if segment_kind in per_row_kinds:   # each stream its own mark
            expected[start:stop] = 1 if segment_kind == "video" else 2
    # Pads repeat the last real row, the target video's.
    expected[layout.seq_len:] = expected[layout.seq_len - 1]
    assert torch.equal(flags, expected)
    gathered = 0
    for rank in range(2):
        span = slice(rank * padded_len // 2, (rank + 1) * padded_len // 2)
        segments = local_mod_segments(rows[span], flags[span], "cpu")
        covered = torch.zeros(padded_len // 2, dtype=torch.long)
        cursor = 0
        for start, stop, row in segments:
            assert start == cursor and stop > start
            cursor = stop
            covered[start:stop] = row
            # A per-row span hands the blocks stock's index tensor; the rest are runs.
            assert isinstance(row, torch.Tensor) == bool(flags[span][start])
            gathered += isinstance(row, torch.Tensor)
        assert cursor == padded_len // 2
        assert torch.equal(covered, rows[span])
    assert gathered >= 1


@pytest.mark.parametrize(("world", "ring"), [(1, 1), (2, 1), (2, 2)], ids=["one-rank", "ulysses2", "ring2"])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_the_sharded_forward_gives_stocks_bits_without_a_mask(comfy, monkeypatch, layout, world, ring):
    if ring > 1 and layout != "even":
        pytest.skip("a ring that pads refuses before any block (pad exclusion is Ulysses only)")
    model = _tiny(comfy)
    inputs = _inputs(comfy, layout)
    for inner in (False, True):
        stock = _call(model, inputs, inner, {})
        outputs, harness = _sharded(comfy, monkeypatch, model, inputs, world, ring=ring, inner=inner)
        _assert_stock_bits(outputs, stock)
        assert all(len(seen) == len(model.blocks) for seen in harness.seen.values())


WORLDS = [(1, 1, "even"), (1, 1, "padded"), (1, 1, "odd-grid"), (2, 1, "even"), (2, 1, "padded"),
          (2, 1, "odd-grid"), (2, 2, "even")]
WORLD_IDS = ["one-rank-even", "one-rank-padded", "one-rank-odd-grid", "ulysses2-even",
             "ulysses2-padded", "ulysses2-odd-grid", "ring2-even"]


@pytest.mark.parametrize(("world", "ring", "layout"), WORLDS, ids=WORLD_IDS)
@pytest.mark.parametrize("kind", MASKS)
def test_the_sharded_forward_gives_stocks_bits_under_a_mask(comfy, monkeypatch, kind, world, ring, layout):
    """Each mask kind, at one rank, two Ulysses ranks (even, padded, odd grid) and a ring of two."""
    model = _tiny(comfy)
    inputs = _inputs(comfy, layout)
    masks = _masks(kind, inputs)
    for inner in (False, True):
        stock = _call(model, inputs, inner, masks)
        outputs, harness = _sharded(comfy, monkeypatch, model, inputs, world, ring=ring,
                                    inner=inner, masks=masks)
        _assert_stock_bits(outputs, stock)
        assert all(len(seen) == len(model.blocks) for seen in harness.seen.values())
    # Stock's inner output moves with every mask but all ones, which stock reads as none,
    # so a forward that dropped the mask could not match it.
    plain = _call(model, inputs, True, {})
    moved = not (torch.equal(plain[0], stock[0]) and torch.equal(plain[1], stock[1]))
    assert moved == (kind != "all-ones")


def _rows_and_forms(segments, length):
    """The modulation row of each packed row, and whether it came as a per-row index tensor."""
    rows = torch.zeros(length, dtype=torch.long)
    forms = torch.zeros(length, dtype=torch.bool)
    cursor = 0
    for start, stop, row in segments:
        assert start == cursor and stop > start, "the segments leave a gap or overlap"
        cursor = stop
        rows[start:stop] = row
        forms[start:stop] = isinstance(row, torch.Tensor)
    assert cursor == length, "the segments stop short of the rows"
    return rows, forms


@pytest.mark.parametrize(("world", "ring", "layout"), [(1, 1, "padded"), (2, 1, "padded"), (2, 1, "odd-grid"),
                                                     (2, 2, "even")],
                         ids=["one-rank", "ulysses2-padded", "ulysses2-odd-grid", "ring2-even"])
@pytest.mark.parametrize("kind", ["user", "carry", "carry-and-user", "audio"])
def test_each_rank_hands_its_blocks_stocks_rows_in_stocks_forms(comfy, monkeypatch, kind, world, ring, layout):
    """Each rank's blocks get stock's rows for its shard, a per-row stream as stock's index
    tensor and every other span as a run, as stock's own forward hands its blocks. At one
    rank the segments are stock's own, so each in-place modulation runs over stock's spans."""
    model = _tiny(comfy)
    inputs = _inputs(comfy, layout)
    masks = _masks(kind, inputs)
    seq_len = inputs.payload["layout"].seq_len
    padded_len = -(-seq_len // world) * world
    seen: dict[int, list] = {}
    stock_segments: list = []
    real_blocks, real_block = comfy.h3.MiniMaxH3Model._run_blocks, comfy.h3.DiTBlock.forward

    def run_blocks(self, h, t_emb, mod_segments, *args, **kwargs):
        stock_segments.extend(mod_segments)
        return real_blocks(self, h, t_emb, mod_segments, *args, **kwargs)

    def block(self, x, t_emb, mod_segments, *args, **kwargs):
        seen.setdefault(_rank(), []).append(list(mod_segments))
        return real_block(self, x, t_emb, mod_segments, *args, **kwargs)

    monkeypatch.setattr(comfy.h3.MiniMaxH3Model, "_run_blocks", run_blocks)
    _call(model, inputs, True, masks)
    monkeypatch.setattr(comfy.h3.MiniMaxH3Model, "_run_blocks", real_blocks)
    stock_rows, stock_forms = _rows_and_forms(stock_segments, seq_len)
    assert bool(stock_forms.any()), "this case must give a stream one time per row"
    # Pads repeat the last real row, the target video's, in its form.
    stock_rows = pad_row_index(stock_rows, padded_len)
    stock_forms = torch.cat([stock_forms, stock_forms[-1:].expand(padded_len - seq_len)])
    monkeypatch.setattr(comfy.h3.DiTBlock, "forward", block)
    _sharded(comfy, monkeypatch, model, inputs, world, ring=ring, inner=True, masks=masks)
    share = padded_len // world
    for rank in range(world):
        assert len(seen[rank]) == len(model.blocks)
        span = slice(rank * share, (rank + 1) * share)
        for segments in seen[rank]:
            rows, forms = _rows_and_forms(segments, share)
            assert torch.equal(rows, stock_rows[span]), f"rank {rank} rows differ from stock's"
            assert torch.equal(forms, stock_forms[span]), f"rank {rank} forms differ from stock's"
            if world == 1:
                assert [s[:2] for s in segments] == [s[:2] for s in stock_segments], (
                    "one rank's segments split the rows other than stock's")


@pytest.mark.parametrize(("world", "ring", "layout"), [(3, 1, "even"), (4, 1, "padded"), (4, 2, "even")],
                         ids=["ulysses3", "ulysses4", "four-ranks-ring2"])
@pytest.mark.parametrize("kind", ["user", "carry-and-user", "audio"])
def test_three_and_four_ranks_give_stocks_output_under_a_mask(comfy, monkeypatch, kind, world, ring,
                                                              layout):
    """Shard lines inside a per-row stream, and pad rows: 20 packed rows take one pad at
    three Ulysses ranks, 21 take three at four. A ring degree of two at four ranks splits 20
    with no pad; there the stand-in attends each rank's queries to every rank's keys."""
    model = _tiny(comfy, heads=world // ring)
    inputs = _inputs(comfy, layout)
    masks = _masks(kind, inputs)
    for inner in (False, True):
        stock = _call(model, inputs, inner, masks)
        outputs, harness = _sharded(comfy, monkeypatch, model, inputs, world, ring=ring, inner=inner,
                                    masks=masks)
        _assert_stock_bits(outputs, stock)
        assert all(len(seen) == len(model.blocks) for seen in harness.seen.values())


@pytest.mark.parametrize("kind", ["carry", "user"])
@pytest.mark.parametrize("signature", ["installed", "legacy_fixture"])
def test_a_pdd_head_bank_takes_stocks_per_row_head_rows_under_a_mask(comfy, monkeypatch, kind, signature):
    """A stacked bank needs grids. The shifts fixture tests injection only."""
    model = _tiny(comfy, pdd_steps=2)
    if signature == "legacy_fixture":
        def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, shifts):
            pytest.fail("the stacked shifts head must refuse at injection")

        monkeypatch.setattr(type(model.final_layer), "forward", forward)
    slot = list(inspect.signature(type(model.final_layer).forward).parameters)[7]
    if slot == "shifts":
        with pytest.raises(UnsupportedModelError, match="stacks 2 PDD blocks") as caught:
            MiniMaxH3Adapter().inject_usp(model, InjectionContext(topology_sp=2, usp_attention=object()))
        assert parse_refusal_tag(str(caught.value)).refusal_class is RefusalClass.PHYSICS
        assert "_forward" not in vars(model)
        return
    assert slot == "grids"
    inputs = _inputs(comfy, "padded")
    masks = _masks(kind, inputs)
    for world in (1, 2):
        stock = _call(model, inputs, True, masks)
        outputs, _harness = _sharded(comfy, monkeypatch, model, inputs, world, inner=True, masks=masks)
        _assert_stock_bits(outputs, stock)
