"""Kandinsky5 video and image sequence-parallel adapter.

Visual tokens and `(1, L, 1, ...)` RoPE frequencies take the same contiguous
sequence shard, then gather before the output reshape. Divisibility padding is
zero-pad plus trim. Odd-token testing stayed within the 0.10 one-step NRMS
threshold; see docs/VALIDATION.md for the evidence requirements.
Text blocks stay replicated; cross-attention uses local q against replicated
text k/v. Both keep stock attention, which runs with no per-block kernel pin
(adapters/stock_attention.py).

Self-attention is bound directly because decoder blocks share one options dict
between self- and cross-attention. Each rank calls stock's query and key
helper on its own rows in one call. Above 8,192 tokens stock runs the
feed-forward in four pieces and, in every release through 0.49.3, the query and
key in two, so an NVFP4 layer there takes one activation scale a piece. With the
shared scale on, each rank runs those layers over stock's pieces of the whole
stream. From ComfyUI 0.50.0 each norm of a visual block is comfy-kitchen's fused
call, whose kernel may follow its row count (on 0.2.45 on a GB10 it does not at
this width), so the blocks run it at one GPU's (adapters/adaln_parity_blocks.py).
For the 4096-dim video model, full-grid `h*w >= 14080` controls RoPE scaling, so
USP leaves `_forward` stock: it computes the frequencies from the full grid
before `forward_orig` shards them.
i2v conditioning is carried on x's channel axis and therefore follows x through
patchify and sequence sharding.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from ..log import get_logger
from ..refusal import RefusalClass, refusal
from . import cfg_pad_rows, scale_rows
from .adaln_parity_blocks import bind_blocks, bind_kandinsky5_norm_parity, with_norm_rows
from .attention_patches import assert_usp_scope
from .base import (
    Adapter,
    InjectionContext,
    UnsupportedModelError,
    padded_row_indices,
    shard_seq,
    sp_gather,
)
from .stock_attention import stock_attention_options

log = get_logger(__name__)

# Only these exact model-base forwards have been validated. The image class
# subclasses Kandinsky5 and shares its forward.
_KANDINSKY5_SUPPORTED_EXACT = ("Kandinsky5", "Kandinsky5Image")

# The visual block Linears that see the sharded visual stream. The
# cross-attention keys and values read the replicated text, and the
# modulation reads the per-batch time embedding.
_SCALE_ROLES = scale_rows.by_pattern([
    (r"visual_transformer_blocks\.\d+\.(self_attention\.\w+|cross_attention\.(to_query|out_layer)"
     r"|feed_forward\.\w+)", "visual"),
    (r"visual_transformer_blocks\.\d+\.(cross_attention\.(to_key|to_value)"
     r"|visual_modulation\.out_layer)", None),
    (r"text_transformer_blocks\.\d+\.[\w.]+", None),
])


# Above this many rows FeedForward.forward, and SelfAttention.forward where it
# has num_chunks, run torch.chunk(x, num_chunks) instead of the whole stream.
_STOCK_PIECES_ABOVE = 8192


def _stock_cut(module: Any) -> Callable[[torch.Tensor], Sequence[torch.Tensor]]:
    """Stock's own cut of the rows ``module`` runs (scale_rows.stock_pieces)."""
    count = getattr(module, "num_chunks", 1)
    return lambda rows: rows.chunk(count) if rows.shape[0] > _STOCK_PIECES_ABOVE else (rows,)


def _trim_context_or_raise(context, rows=None):
    """Cut the Worker's cfg pad by its stamped row counts; refuse a ragged rest.

    ``rows`` is the stamp (adapters/cfg_pad_rows.py); None means the call was
    not padded and keeps every row, zero rows included. Kandinsky5 has no mask
    input for its text blocks or cross-attention. cfg2 places cond and uncond
    on separate ranks, so each local batch normally has one real length. A
    ragged one is refused on every rank before this call
    (cfg_scale_calls.split_call, cfg_step.step), and here as the backstop.
    """
    context, residual = cfg_pad_rows.trim(context, rows, "kandinsky5")
    if residual is not None:
        cfg_pad_rows.refuse_two_lengths("kandinsky5")
    return context


class Kandinsky5Adapter(Adapter):
    family = "kandinsky5"
    model_base_classes = ("Kandinsky5",)  # Kandinsky5Image subclasses Kandinsky5
    exact_model_base_classes = _KANDINSKY5_SUPPORTED_EXACT
    # Asymmetric prompts use driver padding, then trim before biased text
    # embeddings because this model has no attention-mask path.
    cfg_cond_padding = "pad"
    cfg_pad_restores_stock_call = True
    cfg_pad_cuts_one_length = True

    @staticmethod
    def require_plain_network(base_model) -> None:
        """A derivative can expose a text-free network under a plain base class."""
        diffusion = getattr(base_model, "diffusion_model", None)
        if getattr(diffusion, "baked_timesteps", None) is not None:
            raise UnsupportedModelError(refusal(
                RefusalClass.PHYSICS,
                "Kandinsky 5 with baked timesteps has no text conditioning. "
                "Use stock ComfyUI on one GPU instead.",
            ))

    def matches(self, base_model) -> bool:
        import comfy.model_base as model_base

        if not super().matches(base_model):
            return False
        self.require_plain_network(base_model)
        for name in self.exact_model_base_classes:
            cls = getattr(model_base, name, None)
            if cls is not None and type(base_model) is cls:
                return True
        raise UnsupportedModelError(
            f"kandinsky5 variant {type(base_model).__name__} is not in the dgx-monarch "
            "launch set, which holds plain Kandinsky 5 video and image only. Render it in "
            "stock ComfyUI on one GPU, or, for a finetune that keeps the plain Kandinsky 5 "
            "forward, set family_adapter='kandinsky5' on the Init node (docs/MODELS.md)."
        )

    def inject_usp(self, diffusion_model, ctx: InjectionContext) -> None:
        attn: Any = ctx.usp_attention
        # The visual loop's pad rows, set around it and read by the rebound
        # visual self-attention (one cell per bound model).
        pads: list[list[int] | None] = [None]

        def query_or_key(self, x, freqs, projection, norm):
            def compute(rows, at):
                return self._compute_qk(rows, at, projection, norm)

            pieces = scale_rows.stock_pieces(projection, "visual", x, _stock_cut(self))
            if pieces is None:
                return compute(x, freqs)
            return torch.cat(pieces.run(compute, x, freqs), dim=1)

        def usp_self_attention(self, x, freqs, transformer_options={}):
            # Use stock's projection, norm weight handling and rotation on
            # the local rows. The last parameter changed name between releases.
            b, s = x.shape[:2]
            n, d = self.num_heads, self.head_dim
            q = query_or_key(self, x, freqs, self.to_query, self.query_norm)
            k = query_or_key(self, x, freqs, self.to_key, self.key_norm)
            v = self.to_value(x).view(b, s, n * d)
            out = attn(q.view(b, s, n * d), k.view(b, s, n * d), v, heads=n,
                       drop_rows=pads[0])
            return self.out_layer(out)

        def usp_feed_forward(self, x):
            pieces = scale_rows.stock_pieces(self, "visual", x, _stock_cut(self))
            if pieces is None:
                return type(self).forward(self, x)
            return torch.cat(pieces.run(self._forward, x), dim=1)

        def usp_forward_orig(self, x, timestep, context, y, freqs, freqs_text,
                             transformer_options={}, **kwargs):
            # Shard visual embeddings and frequencies around the visual loop.
            # Text stays replicated, time_embed is per-batch, and gather must
            # precede the `(B, T, H, W, D)` reshape consumed by out_layer.
            assert_usp_scope(transformer_options, "kandinsky5")
            transformer_options = stock_attention_options(transformer_options)
            patches_replace = transformer_options.get("patches_replace", {})
            context = self.text_embeddings(context)
            time_embed = self.time_embeddings(timestep, x.dtype) + self.pooled_text_embeddings(y)

            for block in self.text_transformer_blocks:
                context = block(context, time_embed, freqs_text, transformer_options=transformer_options)

            visual_embed = self.visual_embeddings(x)
            visual_shape = visual_embed.shape[:-1]
            visual_embed = visual_embed.flatten(1, -2)

            visual_embed, orig_len = shard_seq(visual_embed, dim=1)
            freqs, _ = shard_seq(freqs, dim=1)

            blocks_replace = patches_replace.get("dit", {})
            transformer_options["total_blocks"] = len(self.visual_transformer_blocks)
            transformer_options["block_type"] = "double"
            with_norm_rows(transformer_options, visual=orig_len)
            # The zero rows an odd visual stream took to split evenly get
            # zero RoPE, so each is a zero key: logit 0 still takes softmax
            # weight. Named on every topology, pure Ulysses drops them and ring
            # or hybrid refuses them (class K, ring_pad waiver). The same rows
            # stay out of the shared nvfp4 activation scale.
            # Restored after, so a forward re-entered from a patch keeps this one's rows named.
            saved_pads = pads[0]
            pads[0] = padded_row_indices([(orig_len, visual_embed.shape[1])]) or None
            visual = scale_rows.stream((orig_len, visual_embed.shape[1]))
            try:
                with scale_rows.real_rows(_SCALE_ROLES, {"visual": visual}):
                    for i, block in enumerate(self.visual_transformer_blocks):
                        transformer_options["block_index"] = i
                        if ("double_block", i) in blocks_replace:
                            # The block parameters are positional visual/text embeddings.
                            def block_wrap(args, block=block):
                                return block(args["x"], args["context"], args["time_embed"],
                                             freqs=args["freqs"],
                                             transformer_options=args.get("transformer_options"))

                            visual_embed = blocks_replace[("double_block", i)](
                                {"x": visual_embed, "context": context, "time_embed": time_embed,
                                 "freqs": freqs, "transformer_options": transformer_options},
                                {"original_block": block_wrap})["x"]
                        else:
                            visual_embed = block(visual_embed, context, time_embed, freqs=freqs,
                                                 transformer_options=transformer_options)
            finally:
                pads[0] = saved_pads

            visual_embed = sp_gather(visual_embed, orig_len, dim=1)

            visual_embed = visual_embed.reshape(*visual_shape, -1)
            return self.out_layer(visual_embed, time_embed)

        for block in diffusion_model.visual_transformer_blocks:
            self.bind(block.self_attention, "forward", usp_self_attention)
            self.bind(block.feed_forward, "forward", usp_feed_forward)
        bind_blocks(diffusion_model.visual_transformer_blocks, bind_kandinsky5_norm_parity, "kandinsky5")
        self.bind(diffusion_model, "forward_orig", usp_forward_orig)
        log.info("kandinsky5 USP injected: %d visual blocks, sp=%d",
                 len(diffusion_model.visual_transformer_blocks), ctx.topology_sp)

    def inject_cfg_pad_forward(self, diffusion_model) -> None:
        """Install exact cfg2 handling for asymmetric prompt lengths.

        Cut the Worker's pad rows, by each entry's stamped count, before the
        biased text embeddings, and rebuild 1D RoPE for the real `0..L-1`
        range. Ragged batches receive a typed refusal. Unpadded inputs,
        including fully zeroed real conditioning, remain uncut and take the
        stock path.
        """

        @cfg_pad_rows.reads_rows
        def cfg_pad_forward(self, x, timestep, context=None, y=None, time_dim_replace=None,
                            transformer_options={}, **kwargs):
            context = _trim_context_or_raise(context, kwargs.pop(cfg_pad_rows.TEXT_ROWS, None))
            # The class method builds text RoPE after the cut and applies
            # this release's output crop. Bypass only our instance binding,
            # so a replica uses its own weights and wrappers run just once.
            return type(self)._forward(
                self, x, timestep, context, y, time_dim_replace=time_dim_replace,
                transformer_options=transformer_options, **kwargs)

        self.bind(diffusion_model, "_forward", cfg_pad_forward)
        log.info("kandinsky5 cfg-pad forward installed")
