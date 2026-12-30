"""ComfyUI seam contracts used by adapter-owned model-family forwards.

``comfy_surface.TOUCHPOINTS`` includes six groups (``FAMILY_FORWARD_TOUCHPOINTS``):
helper leaves, the rules for a list of prompts, rebound methods, stock callers of
rebound methods, stock callees used by adapters, and what model patches read.
``STOCK_FORMS`` lists the forwards that differ between supported releases; the canary
asserts the one form that a tree has.
Rebound methods declare exact parameters and variadics because prefix checks
cannot detect same-arity reordering or additions absorbed by ``**kwargs``.

``BROAD_ADAPTER_SUBCLASS_CONTRACTS`` maps broad ``isinstance`` branches to
their declared rebound targets. ``ADAPTER_BIND_SITES`` inventories both bind
forms, and tests require a bijection between sites and concrete contracts.
Together these declarations make inherited and conditional branches explicit
and fail the canary on incompatible upstream signature drift.
"""

from __future__ import annotations

import inspect

from .comfy_rebound_signatures import (
    BROAD_ADAPTER_SUBCLASS_CONTRACTS,
    REBOUND_METHOD_CONTRACTS,
)

# Re-exported for callers that import them from here; the leaf modules own them.
from .comfy_rebound_signatures import (
    ReboundMethodContract as ReboundMethodContract,
)
from .comfy_rebound_sites import (
    ADAPTER_BIND_SITES as ADAPTER_BIND_SITES,
)
from .comfy_rebound_sites import (
    AdapterBindSite as AdapterBindSite,
)
from .comfy_touchpoint import StockForm, Touchpoint, _attr, _call, _incompatible

# Concrete subclasses accepted through broad roots need independent canary
# coverage because each may select a distinct diffusion-model class.
ADDITIONAL_REBOUND_MODEL_BASE_TOUCHPOINTS: tuple[str, ...] = tuple(
    branch.model_base
    for contract in BROAD_ADAPTER_SUBCLASS_CONTRACTS
    for branch in contract.branches
    if branch.model_base != contract.root_model_base
)

# Helper leaves imported by adapter-owned model-family forwards.
HELPER_LEAF_TOUCHPOINTS: tuple[Touchpoint, ...] = (
    _call("comfy.ldm.common_dit", "pad_to_patch_size", positional=("img", "patch_size")),
    _call("comfy.ldm.flux.math", "apply_rope1", positional=("x", "freqs_cis")),
    _call("comfy.ldm.flux.layers", "timestep_embedding", "time_factor", positional=("t", "dim")),
    # What a FLUX block calls where it runs a stream in pieces (adapters/flux_pieces.py).
    _call("comfy.ldm.flux.layers", "modulated_norm", positional=("x", "norm", "scale", "shift")),
    _call("comfy.ldm.flux.layers", "apply_mod", positional=("tensor", "m_mult")),
    _call("comfy.ldm.flux.layers", "attention", "pe", "mask", "transformer_options", "preferred_attention",
          positional=("q", "k", "v")),
    _call("comfy.ldm.flux.layers", "AttentionTensorContainer", positional=("tensor",)),
    _call("comfy.ldm.wan.model", "sinusoidal_embedding_1d", positional=("dim", "position")),
    # The block repeats a per-frame modulation row over the tokens it is handed; a rank
    # answers that call from its own rows' frames (adapters/wan_timestep.py).
    _call("comfy.ldm.wan.model", "repeat_e", positional=("e", "x")),
    _call("comfy.ldm.cogvideo.model", "get_timestep_embedding", positional=("timesteps", "dim", "flip_sin_to_cos", "downscale_freq_shift")),
    _call("comfy.ldm.lightricks.model", "apply_rotary_emb", positional=("input_tensor", "freqs_cis")),
    # LTX's stock-row parity (adapters/ltx_parity.py): the patched self-attention pairs rope
    # as stock does, and each block's fused AdaLN, its own and the text cross attention's,
    # launches at its stream's stock rows.
    _call("comfy.ldm.lightricks.model", "apply_rotary_emb_qk", positional=("q", "k", "freqs_cis")),
    _call("comfy.ldm.lightricks.model", "apply_cross_attention_adaln",
          positional=("x", "context", "attn", "q_shift", "q_scale", "q_gate",
                      "prompt_scale_shift_table", "prompt_timestep", "attention_mask",
                      "transformer_options")),
    _call("comfy.quant_ops", "ck.rms_adaln", positional=("x", "scale", "shift", "eps")),
    # LTX guide attenuation. The adapter reads this object's two rectangles and
    # re-expresses them as query groups, so its identity is a live dependency.
    _attr("comfy.ldm.lightricks.model", "GuideAttentionMask"),
    # Stock's own kernel for a biased attention group: comfy sends those calls
    # through comfy.ldm.modules.attention.attention_pytorch, which calls this.
    _call("comfy.ops", "scaled_dot_product_attention", positional=("q", "k", "v")),
    _call("comfy.ldm.lightricks.av_model", "CompressedTimestep", positional=("tensor", "patches_per_frame")),
    _call("comfy.ldm.lightricks.av_model", "CompressedTimestep.expand", positional=("self",)),
    # A rank subclasses it and runs stock's arithmetic on the frame rows (adapters/ltx_timestep.py).
    _call("comfy.ldm.lightricks.av_model", "CompressedTimestep.expand_for_computation",
          positional=("self", "scale_shift_table", "batch_size", "indices")),
    _call("comfy.ldm.lumina.model", "NextDiT", "pad_tokens_multiple"),
    _call("comfy.ldm.lens.model", "_lens_position_ids", "device", positional=("frame", "height", "width", "text_seq_len")),
    _call("comfy.ldm.pixeldit.modules", "apply_adaln_", positional=("x", "shift", "scale")),
    # Qwen Image 2.1's adapter uses the stock modulation splitter and exact
    # cache-key/fill helpers while it replaces target-row attention.
    _call("comfy.ldm.qwen_image21.model", "_split_rows", positional=("p",)),
    _call("comfy.ldm.qwen_image21.model", "prefix_cache_key",
          positional=("x", "context", "refs", "slots")),
    _call("comfy.ldm.qwen_image21.model", "block_causal_attention",
          positional=("segments",)),
    # Ideogram 4 reads these in both stock forms; STOCK_FORMS below holds the rest.
    _call("comfy.ldm.ideogram4.model", "_split_half_rope_matrix", positional=("freqs_cis",)),
    # FSDP imports this class directly; derived model-base and scan channels
    # cover its module-object imports member by member.
    _attr("comfy.ldm.wan.model", "WanModel"),
    _attr("comfy.ldm.wan.model_animate2", "WanAnimate2Model"),
    # Animate2 reconstructs global frame-major K/V, then calls Comfy's exact
    # attention surface for each local spatial query group.
    _attr("comfy.ldm.modules.attention", "AttentionTensorContainer"),
    # Qwen's direct block callback owns these wrappers before its custom
    # target K/V gather; take transfers their single-use tensor exactly once.
    _call("comfy.ldm.modules.attention", "AttentionTensorContainer.take",
          positional=("self",)),
    _attr("comfy.ldm.modules.attention", "optimized_attention"),
    # Exact ops members reached through FSDP's module-object import.
    _attr("comfy.ops", "disable_weight_init.Conv3d"),
    _attr("comfy.ops", "manual_cast.Conv3d"),
    # MiniMax H3 imports these packing, rope, audio-time, masked-row and
    # prefetch helpers directly. The behavioral seam suite covers the stock
    # outer audio path and the masked-row arithmetic.
    _call("comfy.ldm.minimax.model", "mask_row_values", positional=("mask", "latent_t", "lat_h", "lat_w")),
    _call("comfy.ldm.minimax.model", "patchify_video", positional=("latent", "patch_size")),
    _call("comfy.ldm.minimax.model", "unpatchify_video", positional=("rows", "t", "h", "w", "c", "patch_size")),
    _call("comfy.ldm.minimax.model", "pack_audio", positional=("latent",)),
    _call("comfy.ldm.minimax.model", "unpack_audio", positional=("rows",)),
    _call("comfy.ldm.minimax.model", "rope_rotation_table", positional=("angles", "dtype")),
    _call("comfy.ldm.minimax.model", "time_shift_sigma", positional=("sigma", "from_shift", "to_shift")),
    _call("comfy.ldm.minimax.model", "PackedLayout", "keyframes", "refs",
          positional=("text_len", "latent_t", "latent_h", "latent_w", "audio_t")),
    _attr("comfy.ldm.minimax.model", "VISUAL_COND_TIMESTEP"),
    _attr("comfy.ldm.minimax.model", "AUDIO_COND_TIMESTEP"),
    _call("comfy.model_prefetch", "make_prefetch_queue",
          positional=("queue", "device", "transformer_options")),
    # Stock FLUX.3 hands the pop its dtype and block scope, as the bound forward does.
    _call("comfy.model_prefetch", "prefetch_queue_pop", "malloc_scope",
          positional=("queue", "device", "module", "dtype")),
    # Krea 2 and Qwen Image 2.1 make what outlives a call with the allocation graph paused.
    _call("comfy.model_prefetch", "pause_malloc_graph"),
    # Ernie's pure-Ulysses attention builds q and k on stock's inference
    # branch: the norm weights cast for comfy-kitchen's fused kernel, then
    # released, exactly as ErnieImageAttention.forward does.
    _attr("comfy.model_management", "in_training"),
    _call("comfy.ops", "cast_bias_weight", "offloadable", positional=("s", "input")),
    _call("comfy.ops", "uncast_bias_weight", positional=("s", "weight", "bias", "offload_stream")),
    _call("comfy.quant_ops", "ck.rms_rope_split_half",
          positional=("q", "k", "freqs_cis", "q_scale", "k_scale", "epsilon")),
    # FLUX.3's sharded blocks read this global from Block.forward's own module
    # and launch each call at stock's row count (adapters/flux3_adaln_parity.py).
    _call("comfy.ldm.flux3.model", "modulated_norm", positional=("x", "norm", "scale", "shift")),
    # MOSS-Image's sharded blocks read these globals from Block.forward's own
    # module: the fused norm launches at stock's rows (adapters/moss_image_seams.py),
    # through the module's modulate, which the inject-time tree check requires,
    # and the head calls the norm itself on the gathered rows. The class sits here, ahead of its
    # rebound _forward, so a missing class is named first.
    _attr("comfy.ldm.moss_image.model", "MOSSImage"),
    _call("comfy.ldm.moss_image.model", "modulated_rms_norm",
          positional=("x", "norm", "scale", "shift")),
    _call("comfy.ldm.moss_image.model", "attention",
          positional=("q", "k", "v", "q_norm", "k_norm", "pe", "heads", "comfy_attention",
                      "transformer_options")),
    # The cfg2 pad stamps each entry's pre-pad row count as a model cond of this
    # class (adapters/cfg_pad_rows.py); the seam suite's "cfg pad row stamp"
    # holds how comfy carries it to the forward.
    _call("comfy.conds", "CONDRegular", positional=("cond",)),
)

REBOUND_FORWARD_TOUCHPOINTS: tuple[Touchpoint, ...] = tuple(
    contract.touchpoint for contract in REBOUND_METHOD_CONTRACTS
)


# Stock callers are call seams, not bind targets, so prefix checks are valid.
REBOUND_CALLER_TOUCHPOINTS: tuple[Touchpoint, ...] = (
    _call("comfy.ldm.kandinsky5.model", "Kandinsky5.forward",
          positional=("self", "x", "timestep", "context", "y", "time_dim_replace",
                      "transformer_options")),
    _call(
        "comfy.ldm.krea2.model",
        "SingleStreamDiT.forward",
        positional=(
            "self", "x", "timesteps", "context", "attention_mask", "ref_latents",
            "transformer_options",
        ),
    ),
    _call(
        "comfy.ldm.minimax.model",
        "MiniMaxH3Model.forward",
        "minimax_payload",
        positional=("self", "x", "timestep", "context", "transformer_options"),
    ),
    # MiniMax-H3-Image (ComfyUI 0.45.0): the bound forward keeps stock's outer
    # forward. The build from pdd_sigmas and pdd_steps is a canary seam.
    _call(
        "comfy.ldm.minimax.model",
        "MiniMaxH3ImageModel.forward",
        "minimax_payload",
        positional=("self", "x", "timestep", "context", "transformer_options"),
    ),
)


# Stock renamed the last parameter from norm_fn to norm. The adapter always
# supplies the norm positionally. Admit only the two known names.
KANDINSKY_QK = _call("comfy.ldm.kandinsky5.model", "SelfAttention._compute_qk",
                     positional=("self", "x", "freqs", "proj_fn", "norm"))


def positional_call_matches(touchpoint: Touchpoint, signature: inspect.Signature) -> bool:
    """Check positional names up to the last argument the adapter passes."""
    names = tuple(
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    expected = touchpoint.positional
    if touchpoint == KANDINSKY_QK:
        return (
            names in (expected, (*expected[:-1], "norm_fn"))
            and all(parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                    and parameter.default is inspect.Parameter.empty
                    for parameter in signature.parameters.values())
        )
    return names[:len(expected)] == expected


# Stock blocks and helpers invoked by adapter-owned forwards.
REWRITTEN_FORWARD_CALLEE_TOUCHPOINTS: tuple[Touchpoint, ...] = (
    KANDINSKY_QK,
    # One piece of stock's cut feed-forward (kandinsky5.py, scale_rows.stock_pieces).
    _call("comfy.ldm.kandinsky5.model", "FeedForward._forward", positional=("self", "x")),
    _call(
        "comfy.ldm.krea2.model",
        "SingleStreamBlock.forward",
        "transformer_options",
        positional=("self", "x", "vec", "freqs", "mask"),
    ),
    # What the bound H3 block runs itself where stock cuts the MLP; any other
    # call is stock's DiTBlock.forward (its rebound contract).
    _call("comfy.ldm.minimax.model", "AdalnProj.forward", positional=("self", "t_emb")),
    _call("comfy.ldm.minimax.model", "MLP.forward", positional=("self", "x")),
    _call("comfy.ldm.minimax.model", "_mod_scale_shift",
          positional=("h", "shift", "scale", "segments")),
    _call("comfy.ldm.minimax.model", "_mod_gate", positional=("x", "gate", "other", "segments")),
    # comfy 2504e68d made the step's sigma and the sampler's table required: a
    # PDD LoRA stacks head row blocks, and the head blends the blocks the current
    # step spans. ComfyUI ede4e5f (v0.45.0, this build's floor) replaced the two
    # flow shifts after them with one sigma grid per stream. The rebound forward
    # hands all three down and reads this name at inject (head_form).
    _call(
        "comfy.ldm.minimax.model",
        "FinalLayer.forward",
        positional=("self", "x", "t_emb", "video_seg", "audio_seg",
                    "sigma", "sample_sigmas", "grids"),
    ),
    _call(
        "comfy.ldm.minimax.model",
        "MiniMaxH3Model.rope_freqs",
        positional=("self", "position_ids", "device"),
    ),
    _call(
        "comfy.ldm.minimax.model",
        "MiniMaxH3Model._cond_video_rows",
        positional=("self", "payload", "device"),
    ),
    _call(
        "comfy.ldm.minimax.model",
        "MiniMaxH3Model._cond_audio_rows",
        positional=("self", "payload", "device"),
    ),
    _call(
        "comfy.ldm.minimax.model",
        "TokenRefiner.forward",
        "transformer_options",
        positional=("self", "x"),
    ),
    # The MiniMax-H3-Image forward runs stock's own packing and timestep rows
    # on every rank before the shard.
    _call(
        "comfy.ldm.minimax.model",
        "MiniMaxH3Model._embed_and_pack",
        positional=("self", "video_x", "audio_x", "context", "layout", "payload",
                    "transformer_options"),
    ),
    _call(
        "comfy.ldm.minimax.model",
        "MiniMaxH3Model._time_embedding",
        positional=("self", "unique_t", "device", "dtype"),
    ),
    # FLUX.3's sharded forward calls stock's own methods for its prelude and
    # runs stock's Block code on each rank's rows and clipped spans, with each
    # fused-norm call launched at stock's row count for its span.
    _call("comfy.ldm.flux3.model", "Flux3.preprocess_conds",
          positional=("self", "context", "ref_latents", "vec_target", "transformer_options")),
    _call("comfy.ldm.flux3.model", "Flux3.image_ids", positional=("self", "h", "w", "index", "device")),
    _call("comfy.ldm.flux3.model", "Flux3.ref_ids", positional=("self", "ref_shapes", "device")),
    _call("comfy.ldm.flux3.model", "Flux3.text_ids", positional=("self", "length", "device")),
    _call("comfy.ldm.flux3.model", "Flux3.rope", positional=("self", "ids")),
    _call("comfy.ldm.flux3.model", "Block.forward",
          positional=("self", "x", "spans", "pe", "transformer_options")),
    # LTX's sharded block loop runs stock's block code with the fused AdaLN routed to
    # stock's rows; the text cross attention names its stream by the attention it gets.
    _call("comfy.ldm.lightricks.av_model", "BasicAVTransformerBlock.forward",
          "transformer_options", positional=("self", "x")),
    _call("comfy.ldm.lightricks.av_model", "BasicAVTransformerBlock._apply_text_cross_attention",
          positional=("self", "x", "context", "attn", "scale_shift_table",
                      "prompt_scale_shift_table", "timestep", "prompt_timestep",
                      "attention_mask", "transformer_options")),
    _call("comfy.ldm.lightricks.model", "BasicTransformerBlock.forward",
          "transformer_options", positional=("self", "x")),
    # Wan's and WanDancer's sharded block loops run stock's block code with its
    # per-frame repeat routed to the rank's rows.
    _call("comfy.ldm.wan.model", "WanAttentionBlock.forward",
          "transformer_options", positional=("self", "x", "e", "freqs", "context")),
    # MOSS-Image's sharded forward checks the stock tree at inject, calls
    # stock's rope in the one form this release knows (the seam reads the exact
    # names, with the ones after these five, and refuses any other form), and
    # runs stock's Block and TextEmbedder code on stock's call shapes.
    _attr("comfy.ldm.moss_image.model", "Block"),
    _attr("comfy.ldm.moss_image.model", "TextEmbedder"),
    _call("comfy.ldm.moss_image.model", "MOSSImage.rope",
          positional=("self", "h", "w", "text_len", "device")),
    _call("comfy.ldm.moss_image.model", "MOSSImage.forward", "transformer_options",
          positional=("self", "x", "timestep", "context")),
    _call("comfy.ldm.moss_image.model", "Block.forward",
          positional=("self", "x", "mod", "pe", "transformer_options")),
    _call("comfy.ldm.moss_image.model", "TextEmbedder.forward",
          positional=("self", "x", "pe", "transformer_options")),
)


# Model patches the Skip Layer Guidance carrier and the LoRA shape guard call
# (actor/guidance_render.py, actor/lora_shape_guard.py); comfy_surface.py sits
# at its line ceiling, so they join the family manifest here.
MODEL_PATCH_TOUCHPOINTS: tuple[Touchpoint, ...] = (
    _call("comfy_extras.nodes_slg", "SkipLayerGuidanceDiTSimple.execute",
          "double_layers", "single_layers", positional=("model", "start_percent", "end_percent")),
    _call("comfy.lora", "calculate_shape", positional=("patches", "weight", "key")),
    _call("comfy.utils", "get_attr", positional=("obj", "attr")),
    # The sample-time estimate actor/held_rows_price.py reads and re-prices, and
    # the mask rule it counts kept tokens with (UltraTex, ComfyUI 0.45.0, the
    # oldest this release runs on). A rename of the rule would leave an UltraTex
    # render on stock's whole-token estimate, so the canary names it here.
    _call("comfy.ldm.flux.model", "foreground_tokens", positional=("mask", "h", "w")),
    _call("comfy.sampler_helpers", "estimate_memory", positional=("model", "noise_shape", "conds")),
    _call("comfy.model_base", "BaseModel.memory_required", "cond_shapes", positional=("self", "input_shape")),
    _call("comfy.model_base", "BaseModel.extra_conds_shapes", positional=("self",)),
)


# What ComfyUI adds to a list of prompts before sampling, asked by the driver
# for stand-ins of the conditionings (adapters/cfg_list_plan.py).
LIST_OF_PROMPTS_TOUCHPOINTS: tuple[Touchpoint, ...] = (
    _call("comfy.samplers", "create_cond_with_same_area_if_none", positional=("conds", "c")),
    _call("comfy.samplers", "apply_empty_x_to_equal_area",
          positional=("conds", "uncond", "name", "uncond_fill_func")),
)

FAMILY_FORWARD_TOUCHPOINTS: tuple[Touchpoint, ...] = (
    HELPER_LEAF_TOUCHPOINTS
    + LIST_OF_PROMPTS_TOUCHPOINTS
    + REBOUND_FORWARD_TOUCHPOINTS
    + REBOUND_CALLER_TOUCHPOINTS
    + REWRITTEN_FORWARD_CALLEE_TOUCHPOINTS
    + MODEL_PATCH_TOUCHPOINTS
)

_IDEOGRAM4 = "comfy.ldm.ideogram4.model"

# Forwards ComfyUI rebuilt between releases this project supports. The adapter
# reads the form a tree has with select_stock_form and runs that construction.
STOCK_FORMS: tuple[StockForm, ...] = (
    # Ideogram 4 before ComfyUI 7f20a415 (0.45.0 to 0.47): one packed stream with a
    # per-token role indicator; input_proj and the final layer run on every row.
    StockForm("ideogram4", "indicator", _attr(_IDEOGRAM4, "LLM_TOKEN_INDICATOR"), (
        _attr(_IDEOGRAM4, "OUTPUT_IMAGE_INDICATOR"),
        _call(_IDEOGRAM4, "Ideogram4Transformer2DModel._image_position_ids",
              positional=("self", "gh", "gw", "device")),
    )),
    # From 7f20a415 (0.48.0): text, Ideogram 4.6's reference latents and the image are
    # projected on their own rows and joined; the final layer runs on the image rows.
    StockForm("ideogram4", "parts", _attr(_IDEOGRAM4, "ASSISTANT_PROMPT_TOKENS"), (
        _attr(_IDEOGRAM4, "IMAGE_POSITION_OFFSET"),
        _call(_IDEOGRAM4, "Ideogram4Transformer2DModel._grid_position_ids",
              positional=("self", "gh", "gw", "offset", "device")),
        _call(_IDEOGRAM4, "Ideogram4Transformer2DModel._ref_to_tokens",
              positional=("self", "ref")),
    )),
)


def select_stock_form(family: str, module: object) -> str | None:
    """The one form of ``family`` whose marker ``module`` defines, or None.

    None when no form's marker is there or more than one is: a construction
    this build does not know.
    """
    named = [form.form for form in STOCK_FORMS
             if form.family == family and hasattr(module, form.marker.attribute)]
    return named[0] if len(named) == 1 else None


def stock_form_touchpoints(modules: dict[str, object]) -> tuple[Touchpoint, ...]:
    """The marker and touchpoints of the form each family's tree has, to assert whole.

    ``modules`` holds every TOUCHPOINTS module, already imported; a form's names
    live in modules TOUCHPOINTS reaches (tests/test_comfy_surface.py). The
    selector is the one the adapter reads, so the canary checks the form that
    runs. A tree with no form's marker, or two, is incompatible.
    """
    chosen: list[Touchpoint] = []
    for family in dict.fromkeys(form.family for form in STOCK_FORMS):
        forms = [form for form in STOCK_FORMS if form.family == family]
        name = select_stock_form(family, modules[forms[0].marker.module])
        if name is None:
            markers = ", ".join(form.marker.path for form in forms)
            raise _incompatible(f"{family} stock form", f"exactly one of {markers} must exist")
        form = next(form for form in forms if form.form == name)
        chosen += (form.marker, *form.touchpoints)
    return tuple(chosen)
