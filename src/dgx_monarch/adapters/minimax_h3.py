"""MiniMax H3 packed audio-video DiT adapter.

H3 packs ``[text | condition | references | audio | video]`` into one dim-0
token stream. Packing, condition splicing, projections, timestep embedding,
and modulation indices run replicated. The stream, position IDs, and
per-position modulation indices then take identical sequence shards. Positions
are embedded locally, and the gathered stream is trimmed before the fp32 output
head slices target spans by absolute coordinate.

The packed length depends on prompt and media rows. Because attention is
maskless and bidirectional, synthetic divisibility rows must be excluded from
Ulysses attention; padded Ring or hybrid execution refuses. H3 accepts batch 1,
while CFG parallel has no combined batch to split and data parallel cannot slice
its nested audio-video latent, so both topologies refuse before dispatch. A
latent noise mask (a user's, or the frames ComfyUI's sequential context windows
carry) runs its rows at stock's own times: the plan takes them from the mask
as stock's forward does, and a stream with several levels hands the blocks and
the head stock's per-row index, sharded with the stream.

Video uses the sampler schedule while audio modulation uses its own shifted
schedule. The bound outer forward restores and converts audio, so this inner
forward returns raw negated audio velocity and must not apply that conversion
again. FSDP admits the trained fp32 parameter islands as replicated parameters
(adapters/fsdp_islands.py), and replicates `condition_proj` and
`token_refiner` beside them because comfy runs that pair from `extra_conds`,
outside this forward. A world-2 bf16 Ulysses+FSDP render completed, but that
completion does not establish FSDP fidelity; see docs/VALIDATION.md.
"""
from __future__ import annotations

from collections.abc import Sequence
from numbers import Real  # noqa: F401  (the audio-scale gate's type, registered through here)
from typing import Any

import torch

from .. import accuracy_waiver
from ..log import get_logger
from ..refusal import RefusalClass, refusal
from . import scale_rows
from .base import (
    Adapter,
    InjectionContext,
    UnsupportedModelError,
    padded_row_indices,
    shard_seq,
    sp_gather,
    sp_world,
    usp_options,
)
from .minimax_h3_features import (  # noqa: F401  (the audio-carry check is reached here too)
    _has_current_audio_carry_outer,
    _reject_unsupported_h3_features,
)
from .minimax_h3_packing import (
    _build_packed_layout,
    h3_modulation_plan,
    h3_timestep_embedding,
    head_form,
    head_schedule,
    local_mod_segments,
    masked_row_times,
    pad_row_index,
    per_row_flags,
    refuse_indivisible_dit_heads,
    splice_condition_rows,
)
from .sol_attention import (
    SOL_DENSE_BLOCKS,
    sol_dense_scope,
    sol_dense_step,
    sol_sink_scope,
)
from .stock_attention import bind_stock_attention

log = get_logger(__name__)

# The block Linears read the packed rows (H3 packs one (rows, features) stream
# and shards dim 0); each block's adaLN projection reads the replicated
# timestep embedding, one row a modulation row. MiniMax-H3-Image shares the
# block layout.
H3_SCALE_ROLES = scale_rows.by_pattern([(r"blocks\.\d+\.(attn|mlp)\.\w+", "packed"),
                                         (r"blocks\.\d+\.adaln_proj\.linear", None)])


def _stock_mlp_cut(rows: torch.Tensor) -> Sequence[torch.Tensor]:
    """Stock's own cut of a block's MLP rows (DiTBlock.forward; none before 0.48.0)."""
    from comfy.ldm.minimax import model as stock

    limit = getattr(stock, "MLP_CHUNK_TOKENS", None)
    return (rows,) if limit is None or rows.shape[0] <= limit else rows.tensor_split(2)


def h3_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={},
                     attention=None):
    """Stock's DiTBlock.forward, with the MLP cut where stock cuts the whole stream.

    ComfyUI 0.48.0 and later run the MLP in two halves above 8,192 rows, and an
    NVFP4 layer takes one activation scale a half. A rank's rows halved are not
    stock's halves, so under the shared scale the MLP runs once a half of the
    whole packed stream. Any other call is stock's own forward. The canary's
    stock row pieces seam holds this copy to stock's block.
    """
    pieces = scale_rows.stock_pieces(self.mlp, "packed", x, _stock_mlp_cut)
    if pieces is None:
        return type(self).forward(self, x, t_emb, mod_segments, rope_freqs,
                                  transformer_options=transformer_options, attention=attention)
    from comfy.ldm.minimax import model as stock

    attention = self.attn if attention is None else attention
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    h = stock._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
    h = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
    x = stock._mod_gate(x, gate_msa, h, mod_segments)
    h = stock._mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
    # In place, as stock does, so no second buffer of the stream is held.
    pieces.run(lambda rows: rows.copy_(self.mlp(rows)), h)
    return stock._mod_gate(x, gate_mlp, h, mod_segments)


def bind_h3_blocks(diffusion_model: Any) -> None:
    """Bind ``h3_block_forward`` on every block; MiniMax-H3-Image runs the same blocks."""
    for block in diffusion_model.blocks:
        Adapter.bind(block, "forward", h3_block_forward)


# Exact ComfyUI model class allowed for this family. detect.py owns checkpoint
# discrimination.
_MINIMAX_H3_SUPPORTED_EXACT = ("MiniMaxH3",)

MINIMAX_H3_BATCH_CAPPED = (
    "minimax_h3: cfg-parallel and data-parallel cannot run this family. Every H3 "
    "conditioning publishes its own packed-layout object, so ComfyUI never merges cond "
    "and uncond into one batched call, and cfg-parallel has nothing to split. The DiT "
    "accepts batch 1 only, and the audio-video latent is a packed nested tensor that the "
    "data-parallel slicer refuses. The model is CFG distilled, so a single positive "
    "conditioning is the intended input. Run this workflow on a uly* topology, or take a "
    "true single-GPU reference (mode=local, gpus_per_host=1). The 'single' preset is not "
    "that reference: above world 1 it derives dp and refuses here too "
    "(docs/MODELS.md)."
)
MINIMAX_H3_BATCH_CAPPED_MESSAGE = refusal(RefusalClass.PHYSICS, MINIMAX_H3_BATCH_CAPPED)


def minimax_h3_topology_would_reject(cfg: int, dp: int) -> bool:
    """Return the shared structural cfg/dp refusal decision for H3."""
    return cfg > 1 or dp > 1


# Replicated row source per packed segment kind. Text is assembled from the
# encoder output rather than a row stream, so it is absent. Every other kind
# the modulation plan vets must appear here, which tests/test_minimax_h3.py
# pins in both directions.
H3_STREAM_OF: dict[str, str] = {
    "cond": "video", "ref_img": "video", "video": "video",
    "cond_audio": "audio", "ref_audio": "audio", "audio": "audio",
}

H3_RING_PAD_GUARD = "ring_pad:minimax_h3"


def _sampler_step_position(transformer_options) -> tuple[int, int] | None:
    """(step index, total steps) read from the sampler's own sigma table; None
    when the table is unreadable, which sends the caller to the timestep fallback."""
    options = transformer_options or {}
    current = options.get("sigmas")
    table = options.get("sample_sigmas")
    if current is None or table is None or len(table) < 2:
        return None
    where = torch.where(table == current.flatten()[0].to(table.device))[0]
    if len(where) == 0:
        return None
    return int(where[0]), len(table) - 1


# The canvas way out of a padded ring call. With the one-GPU reference each
# refusal spells at its site (so the class rules read it there), it is all an
# H3 refusal offers besides Ulysses. Neither is the single preset, which
# derives data parallelism above world 1 and is invalid for both H3 families
# (tests/test_minimax_h3.py holds this module to that).
H3_CANVAS_WAY = ("pick a canvas and prompt whose packed token total is a multiple of the "
                 "sequence-parallel degree")


def h3_ways_out(model: torch.nn.Module | None) -> str:
    """The Ulysses presets that exist for ``model``'s heads at this world
    (ring_refusals.ulysses_routes, through ulysses_way_here), or that none does,
    then ``H3_CANVAS_WAY``; "a uly* topology" where no head count or world reads.
    The caller ends the clause with its one-GPU reference."""
    from .ring_refusals import head_counts, ulysses_way_here

    return (ulysses_way_here(head_counts(model), H3_CANVAS_WAY)
            or f"Run this workflow on a uly* topology, or {H3_CANVAS_WAY}")


def _reject_padded_ring(n_pad_rows: int, model: torch.nn.Module | None = None) -> None:
    """Refuse padded Ring or hybrid execution with an H3-valid remedy.

    The generic remedy names ``single``, which derives data parallelism above
    world 1 and is invalid for H3. This seam therefore points to Ulysses before
    the first block: the Ulysses presets that run ``model``'s heads at this
    world, or that none does, and the two other ways out (``h3_ways_out``),
    never ``single``. It shares the generic ``ring_pad`` guard's waiver card, since both
    cover the same measured wrongness (docs/TROUBLESHOOTING.md #49 and #55).
    """
    from xfuser.core.distributed import get_ring_parallel_world_size

    if get_ring_parallel_world_size() > 1:
        if accuracy_waiver.waived(H3_RING_PAD_GUARD):
            return
        raise UnsupportedModelError(refusal(
            RefusalClass.KNOWN_WRONG,
            f"minimax_h3: this packed sequence needs {n_pad_rows} divisibility pad row(s), and "
            "the exact pad exclusion is Ulysses-only. H3's attention is maskless and fully "
            "bidirectional, so ring or hybrid attention would attend the synthetic rows (the "
            f"left-edge corruption measured on 2026-07-10). {h3_ways_out(model)}, or take a "
            "true single-GPU reference (mode=local, gpus_per_host=1).",
            guard=H3_RING_PAD_GUARD,
            waivable=True,
            panel_action=accuracy_waiver.panel_action(H3_RING_PAD_GUARD),
            troubleshooting=49,
        ) + accuracy_waiver.card_tail(H3_RING_PAD_GUARD, family_hint="minimax_h3"))


class MiniMaxH3Adapter(Adapter):
    family = "minimax_h3"
    model_base_classes = _MINIMAX_H3_SUPPORTED_EXACT
    # Exact-type matching prevents an unvetted subclass from inheriting support.
    exact_model_base_classes = _MINIMAX_H3_SUPPORTED_EXACT
    # CFG parallel is structurally unsupported, so no prompt-padding rule applies.
    # No dp_cond_exempt_keys either: data parallel is refused, so no shared
    # prompt array reaches its slicer.
    cfg_cond_padding = "none"

    def matches(self, base_model) -> bool:
        import comfy.model_base as model_base

        if not super().matches(base_model):
            return False
        for name in self.exact_model_base_classes:
            cls = getattr(model_base, name, None)
            if cls is not None and type(base_model) is cls:
                return True
        raise UnsupportedModelError(
            f"minimax_h3 variant {type(base_model).__name__} is a MiniMaxH3 subclass "
            "this adapter has not vetted. Take a true single-GPU reference "
            "(mode=local, gpus_per_host=1) (docs/MODELS.md)."
        )

    def inject_usp(self, diffusion_model, ctx: InjectionContext) -> None:
        attn = ctx.usp_attention
        # The world-4 fold trusts the table's 56 heads; the file's own count decides here.
        refuse_indivisible_dit_heads(diffusion_model, self.family)
        # The head's form decides the last argument; read once, refused here.
        form = head_form(diffusion_model.final_layer)

        def usp_forward(self, x, timestep, context, transformer_options={},
                        minimax_payload=None, denoise_mask=None,
                        audio_denoise_mask=None, **kwargs):
            # transformer_options keeps the fourth positional slot required by
            # the wrapper. H3 passes it to optimized_attention, so usp_options
            # reaches every DiT attention without rebinding modules. The two
            # mask parameters are named rather than absorbed, so a mask from a
            # tree that sends one (comfy ff6c8a8 on) reaches the plan.
            _reject_unsupported_h3_features(
                x, transformer_options, minimax_payload, kwargs, self.forward
            )

            import comfy.ldm.common_dit
            import comfy.model_prefetch
            from comfy.ldm.minimax.model import (
                AUDIO_COND_TIMESTEP,
                VISUAL_COND_TIMESTEP,
                PackedLayout,
                mask_row_values,
                pack_audio,
                patchify_video,
                rope_rotation_table,
                time_shift_sigma,
                unpack_audio,
                unpatchify_video,
            )

            # ComfyUI contract: PackedLayout fields and shift keys define the
            # checkpoint interface; the timestep arrives as sigma * 1000, and
            # model time is 1 - sigma.
            payload = minimax_payload
            video_x, audio_x = x[0], x[1]
            orig_t, orig_h, orig_w = video_x.shape[2:]
            video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, self.patch_size)
            device = video_x.device
            # The packed stream uses the compute dtype; comfy casts context to it.
            dtype = context.dtype

            latent_t, lat_h, lat_w = video_x.shape[2:]
            audio_t = audio_x.shape[-1]
            text_len = context.shape[1]
            layout = payload.get("layout")
            if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
                layout = _build_packed_layout(
                    PackedLayout, payload, text_len, latent_t, lat_h, lat_w, audio_t)

            shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
            shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
            sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
            t_v = float(1.0 - sigma_v)
            t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))
            # Masked rows run at the times stock's forward gives them; None
            # when no row is masked.
            masked = masked_row_times(
                denoise_mask, audio_denoise_mask, mask_row_values, (latent_t, lat_h, lat_w),
                sigma_v, t_v, t_a, (VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP))
            unique_t, row_index, video_row, audio_row = h3_modulation_plan(
                layout, payload, t_v, t_a, VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP,
                masked=masked)

            # Condition rows are fresh and unnoised each step. Per-condition CPU
            # generator reseeding keeps this replicated span rank-invariant.
            all_video_rows = splice_condition_rows(
                patchify_video(video_x.to(torch.float32), self.patch_size),
                self._cond_video_rows(payload, device),
                layout.img_update.to(device), device)
            all_audio_rows = splice_condition_rows(
                pack_audio(audio_x.to(torch.float32)),
                self._cond_audio_rows(payload, device),
                layout.audio_update.to(device), device)

            # Both trained fp32 projections consume the helper-defined packed
            # rows; cast their outputs to the stream dtype.
            video_embed = self.video_patch_proj(all_video_rows).to(dtype)
            audio_embed = self.audio_patch_proj(all_audio_rows).to(dtype)
            text_states = context[0]
            if text_states.shape[-1] != self.hidden_size:
                # Use stock options: this full replicated text sequence must not
                # enter the sharded attention override. The refiner's bound
                # attention drops a pinned kernel (end of inject_usp).
                text_states = self.token_refiner(self.condition_proj(text_states),
                                                 transformer_options=transformer_options)

            # Consume each replicated row source in layout order. The modulation
            # plan has already refused segment kinds outside this map.
            stream_of = H3_STREAM_OF
            embed_of = {"video": video_embed, "audio": audio_embed}
            taken = {"video": 0, "audio": 0}
            h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
            for start, stop, kind in layout.segments:
                if kind == "text":
                    h[start:stop] = text_states
                    continue
                stream = stream_of[kind]
                cursor = taken[stream]
                h[start:stop] = embed_of[stream][cursor:cursor + stop - start]
                taken[stream] = cursor + stop - start
            del all_video_rows, all_audio_rows, video_embed, audio_embed, text_states, embed_of  # freed before the blocks, as comfy 2d6b7328 does
            t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
            t_emb = h3_timestep_embedding(self, t_vals, dtype)

            # Sequence-parallel seam: identically split and pad the stream,
            # position IDs, and modulation row indices. Position IDs are embedded
            # locally. At sp=1 the worker retains the stock ComfyUI forward.
            world = sp_world()
            padded_len = -(-layout.seq_len // world) * world
            row_index = pad_row_index(row_index, padded_len)
            # Nonzero on the rows of a stream that takes one time per row,
            # None when no stream does; it shards as the rows do.
            row_flags = per_row_flags(layout, masked)

            h, seq_orig = shard_seq(h, dim=0)
            pos_local, _ = shard_seq(layout.position_ids, dim=0)
            rows_local, _ = shard_seq(row_index, dim=0)
            flags_local = (None if row_flags is None
                           else shard_seq(pad_row_index(row_flags, padded_len), dim=0)[0])
            local_mod = local_mod_segments(rows_local, flags_local, device)
            rope_freqs = rope_rotation_table(self.rope_freqs(pos_local, device), dtype)
            # Exclude synthetic keys exactly; padded Ring or hybrid refuses here
            # before any block runs.
            drop_rows = padded_row_indices([(seq_orig, h.shape[0])])
            if drop_rows:
                _reject_padded_ring(len(drop_rows), self)
            usp_opts = usp_options(transformer_options, attn, drop_rows=drop_rows)
            packed = scale_rows.stream((seq_orig, h.shape[0]), world=world)

            # A sparse kernel that keeps one contiguous key range exact reads
            # the prefix here. The packed order puts every non-video row before
            # the video segment and divisibility pads are a tail, so this offset
            # is a full-sequence coordinate that survives pad exclusion.
            # Kernels without a sink ignore both scopes; a sequence with no video
            # segment declares none, and the sink-taking kernel refuses rather
            # than run another configuration. The per-step dense schedule, with
            # its timestep fallback, is sol_dense_step; SOL_DENSE_BLOCKS is the
            # per-block half.
            video_start = next(
                (a for a, _, kind in layout.segments if kind == "video"), None)
            dense_step = sol_dense_step(
                _sampler_step_position(transformer_options), t_v)
            with sol_sink_scope(video_start, self):
                prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
                    list(self.blocks), device, transformer_options)
                # Stock's pops, block scope and the unconditional last pop: stock's
                # forward runs this loop inside its malloc graph.
                for index, block in enumerate(self.blocks):
                    comfy.model_prefetch.prefetch_queue_pop(
                        prefetch_queue, device, block, malloc_scope="block")
                    # Stock sets the index on the options its blocks receive.
                    transformer_options["block_index"] = index
                    usp_opts["block_index"] = index
                    # The pad tail stays out of the shared nvfp4 activation scale.
                    with sol_dense_scope(dense_step or index < SOL_DENSE_BLOCKS), \
                            scale_rows.real_rows(H3_SCALE_ROLES, {"packed": packed}):
                        h = block(h, t_emb, local_mod, rope_freqs,
                                  transformer_options=usp_opts)
                comfy.model_prefetch.prefetch_queue_pop(
                    prefetch_queue, device, None, malloc_scope="block")

            # Gather and trim before absolute-coordinate head slicing. t_emb is
            # indexed by modulation row rather than token and remains replicated.
            h = sp_gather(h, seq_orig, dim=0)
            video_seg = next((a, b, video_row) for a, b, kind in layout.segments if kind == "video")
            audio_seg = next((a, b, audio_row) for a, b, kind in layout.segments if kind == "audio")
            # ComfyUI final-layer contract: full stream, one
            # (start, stop, modulation-row) span per modality, then the step the
            # PDD head bank blends over: the sampler's own table off the stock
            # transformer_options, and one sigma grid per stream (ComfyUI 0.45.0).
            video_head, audio_head = self.final_layer(
                h, t_emb, video_seg, audio_seg, sigma_v,
                transformer_options.get("sample_sigmas"),
                head_schedule(form, self.final_layer, (shift_v, shift_a), time_shift_sigma))

            video_out = unpatchify_video(video_head, latent_t, lat_h // 2, lat_w // 2,
                                         self.latents_dim, self.patch_size)
            video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
            audio_out = unpack_audio(audio_head)

            # Inner return contract: negated raw flow velocities. The outer
            # forward converts audio once; never convert it here.
            return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]

        # comfy runs the token refiner from extra_conds on every rank with no
        # transformer_options; its stock attention must ignore a pinned kernel.
        for block in getattr(getattr(diffusion_model, "token_refiner", None), "blocks", ()):
            bind_stock_attention(block.attn, "minimax_h3 token refiner attention")
        bind_h3_blocks(diffusion_model)
        self.bind(diffusion_model, "_forward", usp_forward)
        log.info("minimax_h3 USP injected: %d blocks, sp=%d",
                 len(diffusion_model.blocks), ctx.topology_sp)
