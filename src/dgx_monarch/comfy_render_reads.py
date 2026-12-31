"""ComfyUI names that the driver and the Worker read outside the adapters.

Part of the inventory in comfy_surface.py, which checks RENDER_TOUCHPOINTS with
its own. They stand there also where the read has a fallback, since the fallback
loses something: a price, a guide's length, the count of the CPU work that a
prompt still owes. Names whose absence their callers handle without an outage
stand in OPTIONAL_TOUCHPOINTS, each group with what its absence does.
"""
from __future__ import annotations

from .comfy_touchpoint import Touchpoint, _attr, _call

RENDER_TOUCHPOINTS: tuple[Touchpoint, ...] = (
    # Which checkout this process runs (runtime_provenance.py).
    _attr("comfy", "__path__"),
    _attr("comfy.model_management", "__file__"),
    # The stock class of a header, for the render price and a renamed LoRA key.
    _call("comfy.model_detection", "unet_prefix_from_state_dict", positional=("state_dict",)),
    _call("comfy.model_detection", "model_config_from_unet", "metadata", positional=("state_dict", "unet_key_prefix")),
    _call("comfy.model_detection", "model_config_from_diffusers_unet", positional=("state_dict",)),
    _call("comfy.model_detection", "convert_diffusers_mmdit", positional=("state_dict", "output_prefix")),
    _call("comfy.utils", "state_dict_prefix_replace", "filter_keys", positional=("state_dict", "replace_prefix")),
    # Sampling: the stock sampler types, their table, and the CFG of two models.
    _call("comfy.samplers", "KSAMPLER.sample", "latent_image", "denoise_mask", "disable_pbar",
          positional=("self", "model_wrap", "sigmas", "extra_args", "callback", "noise")),
    _attr("comfy.samplers", "KSAMPLER_NAMES"),
    _call("comfy.samplers", "ksampler", positional=("sampler_name",)),
    _call("comfy.samplers", "cfg_function", "model_options",
          positional=("model", "cond_pred", "uncond_pred", "cond_scale", "x", "timestep")),
    # What the guider of two models on cfg2 takes over around ComfyUI's own sampling (actor/dual_model_cfg.py).
    _call("comfy.samplers", "CFGGuider.outer_sample", positional=("self", "noise", "latent_image", "sampler", "sigmas")),
    _call("comfy.model_patcher", "ModelPatcher.restore_hook_patches", positional=("self",)),
    _call("comfy.model_base", "model_sampling", positional=("model_config", "model_type")),
    _attr("comfy.latent_formats", "MiniMaxH3AV"),
    _call("comfy.utils", "common_upscale", positional=("samples", "width", "height", "upscale_method", "crop")),
    _attr("comfy_extras.nodes_advanced_samplers", "sample_euler_pp"),
    _call("comfy_extras.nodes_context_windows", "MiniMaxH3ContextWindowsNode.execute", "split_conds_to_windows",
          positional=("model", "context_length", "context_overlap", "fuse_method", "freenoise")),
    # Weights: local shard bytes, the cast-time LoRA patch, comfy-managed residency.
    _call("comfy.model_management", "module_size", positional=("module",)),
    _call("comfy.model_management", "dtype_size", positional=("dtype",)),
    _call("comfy.model_management", "loaded_models"),
    _call("comfy.model_management", "is_nvidia"),
    _attr("comfy.model_management", "torch_version_numeric"),
    _call("comfy.model_patcher", "LowVramPatch", positional=("key", "patches")),
    _attr("comfy.model_patcher", "CoreModelPatcher"),
    _attr("comfy.model_patcher", "ModelPatcherDynamic"),
    _attr("comfy.ops", "MixedPrecisionOp"),
    _attr("comfy.ops", "QUANT_ALGOS"),
    # The split VAE decode wraps these two and lets a unit fail where stock would change its formula.
    _call("comfy.sd", "VAE.decode_tiled", positional=("self", "samples")),
    _call("comfy.utils", "tiled_scale_multidim", positional=("samples", "function")),
    _call("comfy.model_management", "raise_non_oom", positional=("e",)),
    # What makes a text model's cache ready where ComfyUI builds no queue for it (driver_text_generation.py).
    _call("comfy.model_prefetch", "pin_modules", positional=("comfy_modules", "device")),
    _call("comfy.model_prefetch", "cleanup_prefetched_modules", positional=("module", "comfy_modules")),
    # The prompt ComfyUI runs: its id, its node classes and the files it names.
    _call("comfy_execution.utils", "get_executing_context"),
    _call("comfy_api.latest._io", "get_finalized_class_inputs", positional=("d", "live_inputs")),
    _attr("nodes", "NODE_CLASS_MAPPINGS"),
    _call("folder_paths", "get_annotated_filepath", positional=("name",)),
    # An organization's custom node policy (actor/comfy_custom_nodes.py). A Worker reads a missing
    # GOVERNANCE_REQUIRED as "no policy", so under another name it would load packs that ComfyUI refuses.
    _attr("app.governance", "GOVERNANCE_REQUIRED"),
    _call("app.governance", "initialize"),
    _call("app.governance", "pack_refusal", positional=("module_path",)),
    _call("app.governance", "pack_module_spec", positional=("name", "path")),
)


# Real reads whose callers fall back safely when the name is absent. Listing
# them keeps them visible without making their absence an outage.
OPTIONAL_TOUCHPOINTS: tuple[str, ...] = (
    # The loader-site footprint preflight (nodes/loader_graph.py) and the
    # render-site unload (driver_unload.py) read what comfy holds. Absence means
    # "nothing loaded": the first over-charges, the second refuses unchanged.
    "comfy.model_management.current_loaded_models", "comfy.model_management.LoadedModel.model",
    "comfy.memory_management.aimdo_enabled", "comfy.utils.DISABLE_MMAP",
    "comfy.model_patcher.ModelPatcher.model.model_loaded_weight_memory",
    "comfy.model_patcher.ModelPatcher.model.model_lowvram", "comfy.model_patcher.ModelPatcher.load_device",
    # The per-module activation scale comfy's quantized Linear reads with a
    # default of None. No shipped nvfp4 artifact carries one; the shared-scale
    # hook writes it for one forward at a time (adapters/quant_activation_scale.py),
    # so its absence is normal.
    "comfy.ops.mixed_precision_ops.Linear.input_scale",
    # ModelSamplingMiniMaxH3 (DGX Monarch): absent, an H3 shift render refuses class P.
    "comfy_extras.nodes_minimax_h3.MiniMaxH3SigmaShift.execute",
    "comfy.model_management.cleanup_ephemeral_models",  # absent (0.47), a sample registers nothing to release
    "comfy.ldm.minimax.model.MLP_CHUNK_TOKENS",  # absent (before 0.48.0), a block runs its MLP in one call
    "comfy.ldm.flux.layers.CHUNK_TOKENS", "comfy.ldm.flux.layers.chunk_tokens",  # absent (before 0.47.0), no cut
    "comfy.text_encoders.llama.FixedKV.cast",  # absent (before 0.48.0), a text model's cache stays in GPU memory
)
