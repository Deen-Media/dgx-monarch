"""LTX adapter: LTXV (video-only DiT) and LTXAV (audio-video DiT).

Covers LTX 2.3 and LTX 2.5: 2.5 binds the same two comfy classes and the same
token layout, RoPE payload, and timestep regime. See docs/MODELS.md for the
required ComfyUI revision.

Injection points:
  * `_process_transformer_blocks` is wrapped: tokens, positional embeddings
    and per-token timesteps shard before the block loop and gather after it.
    Input patchify and the output heads run on the full sequence, so keyframe
    (i2v) token filtering and `_process_output` stay stock.
  * Self-attention modules route through USP. Text cross-attention (attn2 /
    audio_attn2) stays stock: local q against full text k/v is already
    correct, and the text attention_mask keeps being honored. It runs with
    no per-block kernel pin, as do the LTXAV text connectors comfy runs from
    ``extra_conds`` (adapters/stock_attention.py).
  * LTXAV also shards the audio sequence and routes the bidirectional
    audio<->video cross attentions through USP. Video-to-audio needs the
    full video keys on every rank, which the ulysses all-to-all provides.
    A video-side CompressedTimestep keeps stock's one row a frame on every rank,
    beside an index from the rank's rows to those frames (adapters/ltx_timestep.py),
    since a contiguous token split does not align to frame borders. A timestep
    stream of one broadcast row is left whole on every rank.

Image conditioning needs no shard-side work. A per-frame noise mask (both i2v
routes) keeps LTXAV on its compressed timestep path, so its video timestep
arrives one row per frame and stays so; a spatial mask on LTXAV, or any mask on
LTXV, gives one row a token. That is a real token axis, so the one-row broadcast
guard never misfires. LTXV Add Guide appends whole latent frames plus their
`keyframe_idxs`, which comfy consumes in `_process_input` ahead of this
wrapper, so guide tokens ride the block loop as ordinary tokens at the tail of
the video stream.

Per-guide attention attenuation (guide strength != 1.0 / spatial guide masks)
biases the video self-attention. comfy applies that by splitting the query axis
and weighting each group against the whole sequence, which re-expresses exactly
under ulysses because the head scatter leaves every rank holding the whole
token axis and the weights are head-independent. Ring keeps the typed refusal:
its ranks see the keys one block at a time and that kernel takes no bias.

Neither stream need divide the shard degree, so `shard_seq` zero-pads the
shortfall and each patched attention is told which gathered rows are synthetic
and drops them (adapters/usp_pad_exclusion.py). Two of the four are cross
attentions reading one stream's queries against the other's keys, so they
carry both row sets.

The two row-count-keyed kernels in a block, comfy-kitchen's fused AdaLN and the
narrow per-head gate projection, launch at stock's row count while the block
loop runs (adapters/ltx_parity.py), and the patched self-attention applies RoPE
through the call stock makes, so a rank's rows round as one GPU rounds them.
"""
from __future__ import annotations

import torch

from ..log import get_logger
from ..refusal import RefusalClass, refusal
from . import scale_rows
from .attention_patches import assert_no_foreign_attention_override
from .base import (
    Adapter,
    InjectionContext,
    UnsupportedModelError,
    assert_ulysses_only_padding,
    padded_row_indices,
    shard_seq,
    sp_gather,
)
from .ltx_parity import AUDIO as _AUDIO_STREAM
from .ltx_parity import VIDEO as _VIDEO_STREAM
from .ltx_parity import ShardRows, StockRows, bind_stock_row_parity
from .ltx_timestep import rank_frames
from .stock_attention import bind_stock_attention, stock_attention_options

log = get_logger(__name__)

# The wrapper's private channel to the patched attentions: comfy hands one
# transformer_options to every attention in a block (BasicAVTransformerBlock.forward).
_PAD_ROWS_KEY = "_dgxm_ltx_pad_rows"
VIDEO, AUDIO = _VIDEO_STREAM, _AUDIO_STREAM

# Which block Linears read which sharded stream. A cross attention's queries,
# gate and output follow its query stream and its keys and values its context:
# the text context (attn2, audio_attn2) is replicated, and the two modality
# cross attentions read the other stream.
_SCALE_ROLES = scale_rows.by_pattern([
    (r"transformer_blocks\.\d+\.(attn1\.[\w.]+|attn2\.(to_q|to_gate_logits|to_out\.\d+)"
     r"|audio_to_video_attn\.(to_q|to_gate_logits|to_out\.\d+)|video_to_audio_attn\.(to_k|to_v)"
     r"|ff\.net\.[\w.]+)", VIDEO),
    (r"transformer_blocks\.\d+\.(audio_attn1\.[\w.]+|audio_attn2\.(to_q|to_gate_logits"
     r"|to_out\.\d+)|video_to_audio_attn\.(to_q|to_gate_logits|to_out\.\d+)"
     r"|audio_to_video_attn\.(to_k|to_v)|audio_ff\.net\.[\w.]+)", AUDIO),
    # The text cross-attention keys and values read the replicated context.
    (r"transformer_blocks\.\d+\.(attn2|audio_attn2)\.(to_k|to_v)", None),
])

# The two comfy.model_base classes this adapter binds, matched exactly: an
# unvetted LTXV/LTXAV subclass raises typed instead of binding.
_LTX_SUPPORTED_EXACT = ("LTXV", "LTXAV")

# Guide attenuation is a request-decided property of the graph, so both ranks
# reach this on the same request and refuse together. Tagged so the driver
# retires the sample lease consumed and the next queue reuses the same fleet.
_GUIDE_ATTENUATION_RING_REFUSAL = refusal(
    RefusalClass.PHYSICS,
    "ltx guide attenuation is active: a guide carries a strength other than "
    "1.0 or a spatial attention mask, so the model biases attention between "
    "the noisy tokens and the guide tokens. Ulysses can apply that bias, "
    "because its ranks hold the whole key axis; ring and hybrid ranks see the "
    "keys one block at a time, and their kernel takes no bias. Use a "
    "pure-ulysses topology (uly2 on a two-rank fleet), or strength 1.0 on "
    "every LTXV Add Guide with its attention_mask input unconnected, or "
    "topology 'single' (mode=local with gpus_per_host=1).",
    troubleshooting=80,
)

# Backstop one level down: any other mask reaching a patched attention. The
# guide bias arrives as query groups instead, which the sharded kernel applies.
_ATTENTION_BIAS_REFUSAL = refusal(
    RefusalClass.PHYSICS,
    "ltx: an unrecognized attention mask reached a USP-routed attention; USP "
    "kernels support no arbitrary attention bias. Use topology 'single' (mode=local with gpus_per_host=1).",
    troubleshooting=80,
)


def _own_rows(t: torch.Tensor, dim: int = 1) -> tuple[torch.Tensor, int]:
    """``shard_seq``, with this rank's rows copied out of a padded stream.

    The chunk is a view. Of an unpadded stream it holds stock's own tensor, which
    the caller keeps anyway; of a padded one it would hold a second copy of the
    whole stream through the block loop.
    """
    local, orig = shard_seq(t, dim=dim)
    return (local.clone() if _stream_pad_rows(orig, local.shape[dim]) else local), orig


def _shard_timestep(ts):
    """This rank's share of one LTXAV timestep stream, tensor or CompressedTimestep.

    Per-frame rows stay per frame, as stock holds them, and the rank reads them
    through a row to frame index. A pad row reads the first frame; the
    attentions and the gather drop pad rows. Any other token axis shards.

    A stream that carries one row carries a broadcast value, not a token axis,
    and every rank must keep it whole, in both arms. comfy builds that form for
    the video streams whenever the sampler passes a scalar sigma (no denoise
    mask, so `CompressedTimestep` falls back to patches_per_frame 1 over a
    single row). Sharding it pads length 1 up to the SP degree and hands every
    rank after the first an all-zero AdaLN embedding.
    """
    from comfy.ldm.lightricks.av_model import CompressedTimestep

    if isinstance(ts, CompressedTimestep):
        if ts.num_frames * ts.patches_per_frame <= 1:
            return ts
        if ts.patches_per_frame == 1:
            return CompressedTimestep(_own_rows(ts.data)[0], None)
        frames = torch.arange(ts.num_frames, device=ts.data.device)
        rows, _ = shard_seq(frames.repeat_interleave(ts.patches_per_frame), dim=0)
        return rank_frames(ts, rows)
    if torch.is_tensor(ts) and ts.ndim == 3 and ts.shape[1] > 1:
        return _own_rows(ts)[0]
    return ts


def _shard_pe(pe):
    """Shard each supported RoPE payload along its token axis.

    The rotation-matrix form introduced by ComfyUI 7c59a078 (#15056) is
    ``(rotation_matrix, split_mode)`` with shape
    ``(B, T, heads, head_dim/2, 2, 2)``; shard dimension 1. The legacy form is
    ``(cos, sin, split_mode)``: shard dimension 2 for split layout
    ``(B, H, T, d)`` and dimension 1 for interleaved ``(B, T, d)``.

    Reject any other arity with class P before the stock block loop so an
    unknown upstream format cannot silently assign the wrong positions.
    """
    if len(pe) == 2:
        rotation_matrix, split_mode = pe
        rotation_matrix, _ = _own_rows(rotation_matrix, dim=1)
        return (rotation_matrix, split_mode)
    if len(pe) == 3:
        cos, sin, split_mode = pe
        dim = 2 if cos.ndim == 4 else 1
        cos, _ = _own_rows(cos, dim=dim)
        sin, _ = _own_rows(sin, dim=dim)
        return (cos, sin, split_mode)
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"ltx rope payload has {len(pe)} elements; this build shards only the "
        "2-element rotation-matrix form (comfy #15056, 2026-07-24) and the "
        "older 3-element cos/sin/split form. Upstream comfy changed the payload "
        "again, and this build cannot shard the new form correctly. Use topology 'single' "
        "(mode=local with gpus_per_host=1) until dgx-monarch supports the new form.",
    ))


class _GuideBias:
    """comfy's guide bias as query groups, riding the stock mask channel."""

    __slots__ = ("groups",)

    def __init__(self, groups) -> None:
        self.groups = groups


def _guide_bias(mask, queries: int) -> _GuideBias:
    """Re-express a ``GuideAttentionMask`` as ordered query-bias groups.

    The split is comfy's own (``_attention_with_guide_mask``), rebuilt here so
    the sharded kernel runs it. ``queries`` is the stream's own row count, the
    one comfy built the mask over: divisibility pad rows sit past the tail of
    it and leave the kernel before any group is applied, so no group has to
    cover them and no bias grows a column for them.
    """
    guide_start = int(mask.guide_start)
    tracked_end = guide_start + int(mask.tracked_count)
    groups = []
    if guide_start > 0:
        groups.append((0, guide_start, mask.noisy_mask))
    groups.append((guide_start, tracked_end, mask.tracked_mask))
    if tracked_end < queries:
        groups.append((tracked_end, queries, None))
    return _GuideBias(tuple(groups))


def _reject_ring_guide_bias() -> None:
    """Refuse an attenuated guide on a topology that shards the key axis."""
    from xfuser.core.distributed import get_ring_parallel_world_size

    if get_ring_parallel_world_size() > 1:
        raise UnsupportedModelError(_GUIDE_ATTENUATION_RING_REFUSAL)


def _reject_ring_padding(pad_rows: dict[str, list[int]], model: torch.nn.Module | None = None) -> None:
    """Refuse pads ring cannot drop, before any collective; both ranks agree. The
    remedy names what runs by ``model``'s head counts (ring_refusals.counts_remedy)."""
    total = sum(len(rows) for rows in pad_rows.values())
    if not total:
        return
    from xfuser.core.distributed import get_ring_parallel_world_size

    from .ring_refusals import counts_remedy_here, head_counts

    ring = get_ring_parallel_world_size()
    assert_ulysses_only_padding(ring, total, remedy=counts_remedy_here(head_counts(model))
                                if ring > 1 and model is not None else None)


def _stream_pad_rows(orig: int, local: int) -> list[int]:
    """Gathered pad-row indices; a stream shards alone, so they are its tail."""
    return padded_row_indices([(orig, local)])


def _shard_guide_bias(self_attention_mask, video_rows: int):
    """Build the bias over the video stream's own rows, pads excluded.

    Any other mask object refuses rather than being read by duck typing: it
    would carry different semantics under the same attribute names.
    """
    if self_attention_mask is None:
        return None
    from comfy.ldm.lightricks.model import GuideAttentionMask

    if not isinstance(self_attention_mask, GuideAttentionMask):
        raise UnsupportedModelError(_ATTENTION_BIAS_REFUSAL)
    return _guide_bias(self_attention_mask, video_rows)


def _make_usp_cross_attention(attn, queries: str = VIDEO, keys: str | None = None):
    """USP forward for LTX CrossAttention instances.

    It runs self-attention when context is None and audio<->video cross
    attention otherwise; text cross-attention is not patched. ``queries`` and
    ``keys`` name the streams it reads, hence whose pads it drops on each side."""
    keys = queries if keys is None else keys

    def usp_cross_attention(self, x, context=None, mask=None, pe=None, k_pe=None,
                            transformer_options={}):
        if context is None and transformer_options.get("stg_skip_self_attn", False):
            # Spatio-temporal guidance (LTX 2.5) degrades a flagged self-attention
            # to its value projection, ahead of the norms and rope. This
            # replacement bypasses that stock short circuit, so it reads the flag
            # here; otherwise the guidance perturbs nothing and scores against an
            # identical prediction. The projection is per token, so the local
            # shard is exact; a mask is ignored here as stock ignores it.
            out = self.to_v(x)
        else:
            if mask is not None and not isinstance(mask, _GuideBias):
                raise UnsupportedModelError(_ATTENTION_BIAS_REFUSAL)
            q = self.q_norm(self.to_q(x))
            kv_src = x if context is None else context
            k = self.k_norm(self.to_k(kv_src))
            v = self.to_v(kv_src)
            if pe is not None:
                q, k = _stock_rope(q, k, pe, k_pe)

            groups = mask.groups if isinstance(mask, _GuideBias) else None
            pads = transformer_options.get(_PAD_ROWS_KEY) or {}
            # `None` means "keys drop where queries do", the self-attention
            # contract; a cross attention names its stream even when empty.
            out = attn(q, k, v, self.heads, query_bias_groups=groups,
                       drop_rows=pads.get(queries) or None,
                       kv_drop_rows=(None if keys == queries
                                     else pads.get(keys) or []))
            # A padded call returns a strided view at batch 2; stock's attention output is
            # contiguous, and an ungated to_out (LTXV) fuses its bias only for that layout.
            out = out.contiguous()

        if self.to_gate_logits is not None:
            b, t_len, _ = out.shape
            gates = 2.0 * torch.sigmoid(self.to_gate_logits(x))
            out = (out.view(b, t_len, self.heads, self.dim_head) * gates.unsqueeze(-1)).view(b, t_len, -1)
        return self.to_out(out)

    return usp_cross_attention


def _stock_rope(q, k, pe, k_pe):
    """RoPE through the call stock's ``CrossAttention.forward`` makes for these operands.

    Stock pairs q and k in one ``apply_rotary_emb_qk`` call when they share a payload and a
    shape, and rotates each alone otherwise; a ComfyUI from before the paired helper rotates
    each alone always.
    """
    import comfy.ldm.lightricks.model as model

    paired = getattr(model, "apply_rotary_emb_qk", None)
    if paired is not None and k_pe is None and q.shape == k.shape:
        return paired(q, k, pe)
    return model.apply_rotary_emb(q, pe), model.apply_rotary_emb(k, pe if k_pe is None else k_pe)


def _stream(stock: int, local: torch.Tensor) -> ShardRows:
    """A stream sharded on dim 1: stock's rows a sample, and this rank's."""
    return ShardRows(stock=int(stock), local=int(local.shape[1]))


class LTXAdapter(Adapter):
    family = "ltx"
    model_base_classes = ("LTXV", "LTXAV")
    cfg_cond_padding = "none"

    def matches(self, base_model) -> bool:
        import comfy.model_base as model_base

        if not super().matches(base_model):
            return False
        for name in _LTX_SUPPORTED_EXACT:
            cls = getattr(model_base, name, None)
            if cls is not None and type(base_model) is cls:
                return True
        raise UnsupportedModelError(
            f"ltx variant {type(base_model).__name__} is not in the dgx-monarch launch set "
            "(LTXV / LTXAV only, docs/MODELS.md)."
        )

    def inject_usp(self, diffusion_model, ctx: InjectionContext) -> None:
        if hasattr(diffusion_model, "audio_inner_dim"):
            self._inject_ltxav(diffusion_model, ctx)
        else:
            self._inject_ltxv(diffusion_model, ctx)

    def _inject_ltxv(self, diffusion_model, ctx: InjectionContext) -> None:
        usp_self = _make_usp_cross_attention(ctx.usp_attention)
        stock_process_blocks = type(diffusion_model)._process_transformer_blocks
        family = self.family
        # Refuses before any bind when stock's blocks no longer read the routed globals.
        rows = StockRows()
        bind_stock_row_parity(diffusion_model, rows)

        def usp_process_blocks(self, x, context, attention_mask, timestep, pe,
                               transformer_options={}, self_attention_mask=None, **kwargs):
            # Before the first shard, so every rank refuses on the same request.
            assert_no_foreign_attention_override(transformer_options, family)
            if self_attention_mask is not None:
                _reject_ring_guide_bias()
            x, orig_len = _own_rows(x)
            # At batch 2 the shard is a strided view; a Linear fuses its bias only for a
            # contiguous input, as stock's is (LTXV's plain text cross attention reads it raw).
            x = x.contiguous()
            pad_rows = {VIDEO: _stream_pad_rows(orig_len, x.shape[1])}
            _reject_ring_padding(pad_rows, self)
            guide_bias = _shard_guide_bias(self_attention_mask, orig_len)
            pe = _shard_pe(pe)
            if timestep is not None and torch.is_tensor(timestep) and timestep.ndim == 3 and timestep.shape[1] > 1:
                timestep, _ = _own_rows(timestep)

            # The pad rows stay out of the shared nvfp4 activation scale too.
            with rows.sharded({VIDEO: _stream(orig_len, x)}), scale_rows.real_rows(
                    _SCALE_ROLES, {VIDEO: scale_rows.stream((orig_len, x.shape[1]))}):
                x = stock_process_blocks(
                    self, x, context, attention_mask, timestep, pe,
                    transformer_options=stock_attention_options(
                        {**transformer_options, _PAD_ROWS_KEY: pad_rows}),
                    self_attention_mask=guide_bias, **kwargs,
                )
            return sp_gather(x, orig_len, dim=1)

        for block in diffusion_model.transformer_blocks:
            self.bind(block.attn1, "forward", usp_self)
        self.bind(diffusion_model, "_process_transformer_blocks", usp_process_blocks)
        log.info("ltxv USP injected: %d blocks, sp=%d",
                 len(diffusion_model.transformer_blocks), ctx.topology_sp)

    def _inject_ltxav(self, diffusion_model, ctx: InjectionContext) -> None:
        # One forward per role: each stream pads on its own, so a shared
        # forward could not know which rows are synthetic on which side.
        video_self = _make_usp_cross_attention(ctx.usp_attention, VIDEO)
        audio_self = _make_usp_cross_attention(ctx.usp_attention, AUDIO)
        audio_to_video = _make_usp_cross_attention(ctx.usp_attention, VIDEO, AUDIO)
        video_to_audio = _make_usp_cross_attention(ctx.usp_attention, AUDIO, VIDEO)
        stock_process_blocks = type(diffusion_model)._process_transformer_blocks
        family = self.family
        # Refuses before any bind when stock's blocks no longer read the routed globals.
        rows = StockRows()
        gates = bind_stock_row_parity(diffusion_model, rows)

        def usp_process_blocks(self, x, context, attention_mask, timestep, pe,
                               transformer_options={}, self_attention_mask=None, **kwargs):
            # Before the first shard, so every rank refuses on the same request.
            assert_no_foreign_attention_override(transformer_options, family)
            if self_attention_mask is not None:
                _reject_ring_guide_bias()
            vx, ax = x[0], x[1]
            (v_pe, av_cross_v), (a_pe, av_cross_a) = pe[0], pe[1]

            vx, v_orig = _own_rows(vx)
            vx = vx.contiguous()
            # The bias is built over the video stream alone: comfy sizes it from
            # x[0] and hands it to attn1 only (BasicAVTransformerBlock.forward),
            # never to the audio self-attention or either cross attention.
            guide_bias = _shard_guide_bias(self_attention_mask, v_orig)
            v_pe = _shard_pe(v_pe)
            av_cross_v = _shard_pe(av_cross_v)

            pad_rows = {VIDEO: _stream_pad_rows(v_orig, vx.shape[1])}
            has_audio = ax is not None and ax.numel() > 0
            a_orig = 0
            if has_audio:
                ax, a_orig = _own_rows(ax)
                ax = ax.contiguous()
                a_pe = _shard_pe(a_pe)
                av_cross_a = _shard_pe(av_cross_a)
                pad_rows[AUDIO] = _stream_pad_rows(a_orig, ax.shape[1])
            _reject_ring_padding(pad_rows, self)

            v_ts = _shard_timestep(timestep[0])
            a_ts = _shard_timestep(timestep[1]) if has_audio else timestep[1]
            cross_ts = timestep[2]
            if cross_ts:
                a_ss, v_ss, a2v_gate, v2a_gate = cross_ts
                cross_ts = [
                    _shard_timestep(a_ss) if has_audio else a_ss,
                    _shard_timestep(v_ss),
                    _shard_timestep(a2v_gate),
                    _shard_timestep(v2a_gate) if has_audio else v2a_gate,
                ]
            timestep = [v_ts, a_ts, cross_ts, timestep[3], timestep[4]]

            streams = {VIDEO: _stream(v_orig, vx)}
            scale_streams = {VIDEO: scale_rows.stream((v_orig, vx.shape[1]))}
            if has_audio:
                streams[AUDIO] = _stream(a_orig, ax)
                scale_streams[AUDIO] = scale_rows.stream((a_orig, ax.shape[1]))
            # The pad rows stay out of the shared nvfp4 activation scale too.
            with rows.sharded(streams), scale_rows.real_rows(_SCALE_ROLES, scale_streams):
                out = stock_process_blocks(
                    self, [vx, ax], context, attention_mask, timestep,
                    [(v_pe, av_cross_v), (a_pe, av_cross_a)],
                    transformer_options=stock_attention_options(
                        {**transformer_options, _PAD_ROWS_KEY: pad_rows}),
                    self_attention_mask=guide_bias, **kwargs,
                )
            vx, ax = out[0], out[1]
            vx = sp_gather(vx, v_orig, dim=1)
            if has_audio:
                ax = sp_gather(ax, a_orig, dim=1)
            return [vx, ax]

        for block in diffusion_model.transformer_blocks:
            # Video self, audio self and both av cross attentions run over
            # sharded sequences, so they route through USP. comfy names a cross
            # attention for the stream it carries into the other, so
            # audio_to_video takes video queries (BasicAVTransformerBlock.forward).
            self.bind(block.attn1, "forward", video_self)
            self.bind(block.audio_attn1, "forward", audio_self)
            self.bind(block.audio_to_video_attn, "forward", audio_to_video)
            self.bind(block.video_to_audio_attn, "forward", video_to_audio)
        # comfy runs the two text connectors from extra_conds on every rank,
        # with no transformer_options; their stock self-attention must ignore
        # a pinned kernel too.
        for name in ("video_embeddings_connector", "audio_embeddings_connector"):
            for block in getattr(getattr(diffusion_model, name, None), "transformer_1d_blocks", ()):
                bind_stock_attention(block.attn1, "ltx text connector attention")
        self.bind(diffusion_model, "_process_transformer_blocks", usp_process_blocks)
        log.info("ltxav USP injected: %d blocks, %d gates at stock rows, sp=%d",
                 len(diffusion_model.transformer_blocks), gates, ctx.topology_sp)
