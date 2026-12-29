"""Full flag-combination operand tracing for every scoped model family.

For every model class ``test_scale_rows_every_family`` discovers from
``comfy.model_base`` and every ``(outcome, flag combination)`` emitted by
``_layouts``, this module either:

- runs a real toy forward twice (once unpatched on one GPU as the stock
  reference, once on two, three or four rank threads through the family's real
  adapter with ``nan_pads`` poisoning divisibility pad rows and distinct
  per-stream magnitudes peaking on the last real row), asserting that every
  quantized Linear call across entry, off-block, block, and final projections
  matches the one-GPU real-row maximum; or
- verifies that an explicitly listed stock-unsupported combination still fails
  stock forward with its recorded exception and reason.
"""
from __future__ import annotations

import copy
import importlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import torch

import test_scale_rows_every_family as every_family
from dgx_monarch.adapters import (
    base,
    chroma_text,
    flux_family,
    hunyuan,
    lens,
    minimax_h3,
    minimax_h3_image,
    qwen_image,
    scale_rows,
    wan_variants,
)
from dgx_monarch.adapters.anima import AnimaAdapter
from dgx_monarch.adapters.base import InjectionContext
from dgx_monarch.adapters.boogu import BooguAdapter
from dgx_monarch.adapters.cogvideo import CogVideoXAdapter
from dgx_monarch.adapters.ernie import ErnieAdapter
from dgx_monarch.adapters.flux3 import Flux3Adapter
from dgx_monarch.adapters.flux_family import ChromaAdapter, FluxAdapter
from dgx_monarch.adapters.fsdp_blocks import BLOCK_LIST_ATTRS
from dgx_monarch.adapters.hunyuan import HunyuanAdapter
from dgx_monarch.adapters.kandinsky5 import Kandinsky5Adapter
from dgx_monarch.adapters.krea2 import Krea2Adapter
from dgx_monarch.adapters.lens import LensAdapter
from dgx_monarch.adapters.ltx import LTXAdapter
from dgx_monarch.adapters.minimax_h3 import MiniMaxH3Adapter
from dgx_monarch.adapters.minimax_h3_image import MiniMaxH3ImageAdapter
from dgx_monarch.adapters.pixeldit import Ideogram4Adapter
from dgx_monarch.adapters.qwen_image import QwenImageAdapter
from dgx_monarch.adapters.qwen_image21 import QwenImage21Adapter
from dgx_monarch.adapters.wan_family import WanAdapter
from dgx_monarch.adapters.wan_variants import SCAIL2Adapter, SCAILAdapter, WanDancerAdapter
from pad_rows_comfy_helpers import (
    WORLD,
    ScaleRecorder,
    assert_every_block_linear_named,
    assert_scales_match,
    fabric_max,
    fill_parameters,
    install,
    nan_pads,
    replicas,
    run_ranks,
)
from test_flux_pad_exclusion import _rank


@dataclass(frozen=True)
class UnsupportedRule:
    """A flag combination that stock ComfyUI cannot run in forward, with reason."""

    class_name: str
    matches: Callable[[str, dict], bool]
    exception: type[Exception]
    match: str
    reason: str


UNSUPPORTED_COMBINATIONS: tuple[UnsupportedRule, ...] = (
    UnsupportedRule(
        "Flux",
        lambda _o, cfg: bool(cfg.get("mlp_silu_act", False)) and bool(cfg.get("yak_mlp", False)),
        RuntimeError,
        "shapes cannot be multiplied",
        "stock Flux SingleStreamBlock sizes linear1 for doubled SwiGLU while yak_mlp changes the MLP split",
    ),
    UnsupportedRule(
        "Flux",
        lambda _o, cfg: not cfg.get("final_layer", True),
        AttributeError,
        "final_layer",
        "stock Flux.forward_orig unconditionally invokes self.final_layer, which is omitted when final_layer=False",
    ),
    UnsupportedRule(
        "HunyuanVideo",
        lambda _o, cfg: not cfg.get("final_layer", True),
        AttributeError,
        "final_layer",
        "stock HunyuanVideo.forward_orig unconditionally invokes self.final_layer, omitted when final_layer=False",
    ),
    UnsupportedRule(
        "LTXVModel",
        lambda _o, cfg: bool(cfg.get("cross_attention_adaln", False)) and not cfg.get("use_prompt_adaln_single", True),
        AttributeError,
        "NoneType",
        "stock LTXVModel leaves prompt_adaln_single as None when use_prompt_adaln_single=False, which "
        "cross_attention_adaln=True dereferences during forward",
    ),
    UnsupportedRule(
        "LTXAVModel",
        lambda _o, cfg: bool(cfg.get("cross_attention_adaln", False)) and not cfg.get("use_prompt_adaln_single", True),
        AttributeError,
        "NoneType",
        "stock LTXAVModel leaves prompt_adaln_single as None when use_prompt_adaln_single=False, which "
        "cross_attention_adaln=True dereferences during forward",
    ),
    UnsupportedRule(
        "QwenImageTransformer2DModel",
        lambda _o, cfg: not cfg.get("final_layer", True),
        AttributeError,
        "norm_out",
        "stock QwenImageTransformer2DModel._forward unconditionally calls self.norm_out and self.proj_out, "
        "omitted when final_layer=False",
    ),
)


def unsupported_rule(class_name: str, outcome: str, config: dict) -> UnsupportedRule | None:
    """Return the recorded stock-unsupported rule for this combination, or None."""
    for rule in UNSUPPORTED_COMBINATIONS:
        if rule.class_name == class_name and rule.matches(outcome, config):
            return rule
    return None


def distinct_tokens(shape: tuple[int, ...], *, seed: int, scale: float, last_row_peak: float | None = None,
                    axis: int = 1, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Seeded tensor with channel 0 cleared on non-final rows and an optional channel-0 spike on the final row."""
    gen = torch.Generator().manual_seed(seed)
    tensor = torch.randn(*shape, generator=gen, dtype=dtype) * scale
    tensor[..., 0] = 0.0
    if last_row_peak is not None:
        tail = tensor.narrow(axis, shape[axis] - 1, 1)
        tail.zero_()
        tail[..., 0] = last_row_peak
    return tensor


def distinct_spatial(shape: tuple[int, ...], *, seed: int, scale: float, last_peak: float | None = None,
                     patch: int | tuple[int, ...] = 1, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Seeded 4D/5D latent with channel 0 cleared everywhere except an optional spike in the final patch."""
    gen = torch.Generator().manual_seed(seed)
    tensor = torch.randn(*shape, generator=gen, dtype=dtype) * scale
    tensor[:, 0] = 0.0
    if last_peak is not None:
        if len(shape) == 5:
            pt, ph, pw = (patch, patch, patch) if isinstance(patch, int) else patch
            tensor[:, :, -pt:, -ph:, -pw:] = 0.0
            tensor[:, 0, -pt, -ph, -pw] = last_peak
        else:
            ph, pw = (patch, patch) if isinstance(patch, int) else patch
            tensor[:, :, -ph:, -pw:] = 0.0
            tensor[:, 0, -ph, -pw] = last_peak
    return tensor


_INPUT_EMBED_PREFIXES = (
    "img_in", "img_in_patch", "txt_in", "vision_in", "byt5_in", "patchify_proj", "audio_patchify_proj",
    "caption_projection", "patch_embed", "x_embedder", "emb_in", "text_proj", "first", "txtmlp", "txtfusion",
    "ref_image_patch_embedder", "time_caption_embed.caption_embedder", "input_proj", "llm_cond_proj",
    "visual_embeddings", "text_embeddings", "video_patch_proj", "audio_patch_proj", "condition_proj",
    "patch_embedding", "patch_embedding_pose", "patch_embedding_mask", "text_embedding", "nerf_image_embedder",
)
_NON_INPUT_SEGMENTS = frozenset({"individual_token_refiner", "t_embedder", "c_embedder", "layerwise_blocks", "refiner_blocks"})


def _is_input_embedder(name: str) -> bool:
    if _is_block_linear(name) or _NON_INPUT_SEGMENTS.intersection(name.split(".")):
        return False
    return any(name == p or name.startswith(f"{p}.") for p in _INPUT_EMBED_PREFIXES)


def _preserve_last_row_spike(model: torch.nn.Module) -> None:
    """Center norm affine weights around 1.0 and isolate channel 0 through input embedders
    so only the final real row's channel-0 spike stays concentrated through block norms."""
    with torch.no_grad():
        for name, mod in model.named_modules():
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor) or not w.is_floating_point():
                continue
            if w.ndim == 1 and ("norm" in name.lower() or "norm" in type(mod).__name__.lower()):
                w.add_(1.0)
                continue
            if (isinstance(mod, torch.nn.Linear) and w.ndim == 2
                    and name.endswith((
                        "img_instruct_attn.processor.img_to_q",
                        "img_instruct_attn.processor.img_to_k",
                        "img_instruct_attn.processor.img_to_v",
                        "img_instruct_attn.processor.img_out",
                    ))):
                w[0, :] = 0.0
                w[0, 0] = 10.0
                continue
            if not _is_input_embedder(name):
                continue
            b = getattr(mod, "bias", None)
            if isinstance(b, torch.Tensor) and b.is_floating_point() and b.ndim == 1:
                b[0] = 0.0
            if isinstance(mod, torch.nn.Linear) and w.ndim == 2:
                w[0, :] = 0.0
                w[0, 0] = 10.0
            elif isinstance(mod, (torch.nn.Conv2d, torch.nn.Conv3d)) and w.ndim in (4, 5):
                w[0] = 0.0
                w[(0, 0, *((0,) * (w.ndim - 2)))] = 10.0


def _sdpa_kernel(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
    def split(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(t.shape[0], t.shape[1], heads, -1).transpose(1, 2)

    out = torch.nn.functional.scaled_dot_product_attention(split(q), split(k), split(v))
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)


def _gqa_kernel(kv_heads: int) -> Callable:
    def kernel(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
        b, lq, _ = q.shape
        lk = k.shape[1]
        d = q.shape[2] // heads
        qh = q.reshape(b, lq, heads, d).transpose(1, 2)
        kh = k.reshape(b, lk, heads, d).transpose(1, 2)
        vh = v.reshape(b, lk, heads, d).transpose(1, 2)
        if kv_heads < heads:
            repeats = heads // kv_heads
            kh = kh[:, ::repeats].contiguous()
            vh = vh[:, ::repeats].contiguous()
            out = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh, enable_gqa=True)
        else:
            out = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh)
        return out.transpose(1, 2).reshape(b, lq, heads * d)

    return kernel


def _override_sdpa(func, q, k, v, heads, mask=None, skip_reshape=False,
                   skip_output_reshape=False, **kwargs):
    if not skip_reshape:
        q = q.reshape(q.shape[0], q.shape[1], heads, -1).transpose(1, 2)
        k = k.reshape(k.shape[0], k.shape[1], heads, -1).transpose(1, 2)
        v = v.reshape(v.shape[0], v.shape[1], heads, -1).transpose(1, 2)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    if skip_output_reshape:
        return out
    return out.transpose(1, 2).reshape(q.shape[0], -1, heads * q.shape[-1])


def _ltx_override(ops):
    def override(func, q, k, v, heads, mask=None, skip_reshape=False,
                 skip_output_reshape=False, **kwargs):
        return _override_sdpa(func, q, k, v, heads, mask=mask, skip_reshape=skip_reshape,
                              skip_output_reshape=skip_output_reshape)

    setattr(override, base.USP_ATTENTION_OVERRIDE_ATTR, True)
    return override


def _is_block_linear(path: str) -> bool:
    return any(path.startswith(f"{attr}.") for attr in BLOCK_LIST_ATTRS)


def _fill_h3(model: torch.nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if name.endswith("inv_freq"):
                tensor.copy_(1.0 / (10000 ** (torch.arange(tensor.numel()) / tensor.numel())))
            elif "norm" in name and name.endswith("weight"):
                tensor.copy_(1.0 + 0.05 * torch.randn_like(tensor))
            else:
                tensor.copy_(0.05 * torch.randn_like(tensor))


def _expected_non_block_prefixes(class_name: str, config: dict) -> tuple[str, ...]:
    """Non-block projection prefixes (entry, off-block, final) expected to quantize."""
    if class_name == "Flux":
        prefixes = ["img_in", "txt_in", "time_in", "final_layer.linear"]
        if config.get("global_modulation", False):
            prefixes += ["double_stream_modulation_img.lin", "double_stream_modulation_txt.lin",
                         "single_stream_modulation.lin"]
        if config.get("guidance_embed", False):
            prefixes.append("guidance_in")
        return tuple(prefixes)
    if class_name == "Chroma":
        prefixes = ["img_in", "txt_in", "distilled_guidance_layer"]
        if config.get("final_layer", True):
            prefixes.append("final_layer.linear")
        return tuple(prefixes)
    if class_name == "ChromaRadiance":
        prefixes = ["nerf_image_embedder.embedder.0", "txt_in", "distilled_guidance_layer",
                    "nerf_blocks.0.param_generator"]
        if config.get("nerf_final_head_type", "linear") == "linear":
            prefixes.append("nerf_final_layer.linear")
        return tuple(prefixes)
    if class_name == "HunyuanVideo":
        prefixes = ["txt_in", "time_in", "final_layer.linear"]
        if config.get("guidance_embed", False):
            prefixes.append("guidance_in")
        if config.get("vision_in_dim") is not None:
            prefixes.append("vision_in")
        if config.get("byt5", False):
            prefixes.append("byt5_in")
        if config.get("meanflow", False):
            prefixes.append("time_r_in")
        return tuple(prefixes)
    if class_name == "LTXVModel":
        return ("patchify_proj", "adaln_single", "proj_out")
    if class_name == "LTXAVModel":
        return ("patchify_proj", "audio_patchify_proj", "adaln_single", "audio_adaln_single",
                "proj_out", "audio_proj_out")
    if class_name == "CogVideoXTransformer3DModel":
        return ("time_embedding_linear_1", "time_embedding_linear_2", "patch_embed.text_proj",
                "norm_out.linear", "proj_out")
    if class_name == "Anima":
        return ("x_embedder", "t_embedder", "final_layer.linear")
    if class_name == "QwenImageTransformer2DModel":
        return ("img_in", "txt_in", "proj_out")
    if class_name == "QwenImage21Transformer2DModel":
        return ("img_in", "txt_in", "proj_out")
    if class_name == "Flux3":
        prefixes = ["emb_in.image", "emb_in.image_cond", "txt_in", "time_in.in_layer",
                    "early_stream_modulations.image.lin", "single_stream_modulations.image.lin",
                    "final_layer.image.linear"]
        if config.get("flow_map", False):
            prefixes.append("ref_time_in")
        return tuple(prefixes)
    if class_name == "LensTransformer2DModel":
        return ("img_in", "txt_in", "proj_out")
    if class_name == "ErnieImageModel":
        return ("text_proj", "final_norm", "final_linear")
    if class_name == "SingleStreamDiT":
        return ("first", "txtmlp.1", "txtfusion.projector", "last.linear")
    if class_name == "BooguTransformer2DModel":
        return ("x_embedder", "time_caption_embed.caption_embedder.1",
                "time_caption_embed.timestep_embedder.linear_1", "norm_out.linear_1",
                "norm_out.linear_2", "ref_image_patch_embedder")
    if class_name == "Ideogram4Transformer2DModel":
        return ("input_proj", "llm_cond_proj", "adaln_proj", "final_layer.linear")
    if class_name == "Kandinsky5":
        return ("visual_embeddings", "text_embeddings", "out_layer.out_layer")
    if class_name == "MiniMaxH3Model":
        return ("video_patch_proj", "audio_patch_proj", "condition_proj",
                "final_layer.video_out", "final_layer.audio_out")
    if class_name == "MiniMaxH3ImageModel":
        return ("video_patch_proj", "condition_proj", "final_layer.adaln_proj.linear")
    if class_name in ("WanModel", "SCAILWanModel", "SCAIL2WanModel", "WanDancerModel"):
        return ("text_embedding", "time_embedding", "head.head")
    return ()


@dataclass(frozen=True)
class FamilySpec:
    """How to build, patch, and invoke one scoped model class across all its layouts."""

    adapter_cls: type
    build_kwargs: Callable[[str, dict], dict]
    make_calls: Callable[[str, dict, object], list[Callable]]
    kernel: Callable[[object], Callable]
    world: int = WORLD
    patches: Callable[[], tuple] = lambda: ()
    ctx_attention: Callable[[], object | None] = lambda: None
    stock_only: frozenset[str] = frozenset()
    post_build: Callable[[torch.nn.Module], None] | None = None


def _flux_patches(world: int = WORLD) -> tuple:
    return (
        (flux_family, "sp_rank", _rank),
        (chroma_text, "sp_rank", _rank),
        (chroma_text, "sp_world", lambda: world),
    )


def _hunyuan_patches(world: int = WORLD) -> tuple:
    return (
        (hunyuan, "sp_rank", _rank),
        (chroma_text, "sp_rank", _rank),
        (chroma_text, "sp_world", lambda: world),
    )


def _qwen_patches(world: int = WORLD) -> tuple:
    return (
        (qwen_image, "sp_rank", _rank),
        (chroma_text, "sp_rank", _rank),
        (chroma_text, "sp_world", lambda: world),
    )


def _lens_patches(world: int = WORLD) -> tuple:
    return (
        (lens, "sp_rank", _rank),
        (chroma_text, "sp_rank", _rank),
        (chroma_text, "sp_world", lambda: world),
    )


def _flux_calls(outcome: str, cfg: dict, _ops) -> list[Callable]:
    t, guid = torch.tensor([0.6]), torch.tensor([3.5])
    # Call 1: odd text spiked (text padded & sensitive); Call 2: even text + odd image spiked (image & joint).
    x_plain = distinct_spatial((1, 16, 6, 6), seed=101, scale=0.4)
    x_peak = distinct_spatial((1, 16, 6, 6), seed=101, scale=0.4, last_peak=7.0, patch=2)
    txt_odd = distinct_tokens((1, 5, 64), seed=205, scale=0.8, last_row_peak=29.0)
    txt_even = distinct_tokens((1, 6, 64), seed=206, scale=0.8)
    return [
        lambda m, x=x_plain, t=t, txt=txt_odd, guid=guid: m(x, t, txt, guidance=guid, transformer_options={}),
        lambda m, x=x_peak, t=t, txt=txt_even, guid=guid: m(x, t, txt, guidance=guid, transformer_options={}),
    ]


def _chroma_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    t, guid = torch.tensor([0.5]), torch.tensor([0.3])
    x_plain = distinct_spatial((1, 4, 6, 6), seed=102, scale=0.4)
    x_peak = distinct_spatial((1, 4, 6, 6), seed=102, scale=0.4, last_peak=9.0, patch=2)
    txt_odd = distinct_tokens((1, 5, 8), seed=215, scale=0.8, last_row_peak=27.0)
    txt_even = distinct_tokens((1, 6, 8), seed=216, scale=0.8)
    return [
        lambda m, x=x_plain, t=t, txt=txt_odd, guid=guid: m._forward(x, t, txt, guid, None, {}),
        lambda m, x=x_peak, t=t, txt=txt_even, guid=guid: m._forward(x, t, txt, guid, None, {}),
    ]


def _radiance_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    t, guid = torch.tensor([0.5]), torch.tensor([0.3])
    x_plain = distinct_spatial((1, 3, 12, 12), seed=103, scale=0.4)
    x_peak = distinct_spatial((1, 3, 12, 12), seed=103, scale=0.4, last_peak=9.0, patch=4)
    txt_odd = distinct_tokens((1, 5, 8), seed=225, scale=0.8, last_row_peak=25.0)
    txt_even = distinct_tokens((1, 6, 8), seed=226, scale=0.8)
    return [
        lambda m, x=x_plain, t=t, txt=txt_odd, guid=guid: m._forward(x, t, txt, guid, None, {}),
        lambda m, x=x_peak, t=t, txt=txt_even, guid=guid: m._forward(x, t, txt, guid, None, {}),
    ]


def _hunyuan_calls(outcome: str, cfg: dict, _ops) -> list[Callable]:
    shape = (1, 4, 3, 3) if outcome == "image 2.1" else (1, 4, 1, 3, 3)
    seed_x = 104 if outcome == "image 2.1" else 105
    x_plain = distinct_spatial(shape, seed=seed_x, scale=0.4)
    x_peak = distinct_spatial(shape, seed=seed_x, scale=0.4, last_peak=9.0)
    has_vis = cfg.get("vision_in_dim") is not None
    has_byt5 = bool(cfg.get("byt5", False))
    byt5_tail = has_byt5 and not bool(cfg.get("use_cond_type_embedding", False))
    extra_rows = (3 if has_vis else 0) + (3 if has_byt5 else 0)
    odd_txt_rows = 5 if (extra_rows % 2 == 0) else 4
    even_txt_rows = odd_txt_rows + 1
    extra_text: dict = {}
    extra_joint: dict = {}
    if has_vis:
        vis = distinct_tokens((1, 3, int(cfg["vision_in_dim"])), seed=106, scale=0.8)
        extra_text["clip_fea"] = vis
        extra_joint["clip_fea"] = vis
    if has_byt5:
        extra_text["txt_byt5"] = distinct_tokens(
            (1, 3, 1472), seed=166, scale=0.05, last_row_peak=5.0 if byt5_tail else None)
        extra_joint["txt_byt5"] = distinct_tokens((1, 3, 1472), seed=166, scale=0.05)
    ts, guid = torch.tensor([0.5]), torch.tensor([3.5])
    opts = {"sigmas": torch.tensor([0.5]), "sample_sigmas": torch.tensor([1.0, 0.5, 0.0])}
    txt_odd = distinct_tokens((1, odd_txt_rows, 32), seed=235, scale=0.8, last_row_peak=None if byt5_tail else 23.0)
    txt_even = distinct_tokens((1, even_txt_rows, 32), seed=236, scale=0.8)
    return [
        lambda m, x=x_plain, ts=ts, txt=txt_odd, guid=guid, opts=opts, extra=extra_text: m._forward(
            x, ts, txt, guidance=guid, transformer_options=dict(opts), **extra),
        lambda m, x=x_peak, ts=ts, txt=txt_even, guid=guid, opts=opts, extra=extra_joint: m._forward(
            x, ts, txt, guidance=guid, transformer_options=dict(opts), **extra),
    ]


def _ltxv_calls(_o: str, cfg: dict, ops) -> list[Callable]:
    cdim = 32 if cfg.get("caption_proj_before_connector", False) else 16
    x = distinct_spatial((1, 8, 1, 3, 3), seed=107, scale=0.4, last_peak=11.0)
    txt = distinct_tokens((1, 5, cdim), seed=108, scale=0.9, last_row_peak=31.0)
    ts = torch.tensor([0.5])
    ov = _ltx_override(ops)
    return [lambda m, x=x, ts=ts, txt=txt, ov=ov: m(
        x, ts, txt, None, transformer_options={"optimized_attention_override": ov})]


def _ltxav_calls(_o: str, cfg: dict, ops) -> list[Callable]:
    cdim = 48 if cfg.get("caption_proj_before_connector", False) else 32
    vx = distinct_spatial((1, 8, 1, 3, 3), seed=109, scale=0.4, last_peak=11.0)
    ax = distinct_tokens((1, 8, 5, 16), seed=110, scale=0.7, last_row_peak=23.0, axis=2)
    txt = distinct_tokens((1, 5, cdim), seed=111, scale=1.1, last_row_peak=41.0)
    ts = [torch.tensor([0.5]), torch.tensor([0.5])]
    ov = _ltx_override(ops)
    return [lambda m, vx=vx, ax=ax, ts=ts, txt=txt, ov=ov: m(
        [vx, ax], ts, txt, None, transformer_options={"optimized_attention_override": ov})]


def _cogvideo_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    x = distinct_spatial((1, 4, 1, 6, 10), seed=112, scale=0.4, last_peak=11.0, patch=(1, 2, 2))
    ts = torch.tensor([400.0])
    # Joint stream is [txt, img]; keep txt plain so the final real image row uniquely dominates.
    txt = distinct_tokens((1, 5, 12), seed=113, scale=0.9)
    return [lambda m, x=x, ts=ts, txt=txt: m._forward(x, ts, txt, transformer_options={})]


def _anima_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    x = distinct_spatial((1, 4, 1, 6, 10), seed=114, scale=0.4, last_peak=11.0, patch=(1, 2, 2))
    ts = torch.tensor([0.4])
    txt = distinct_tokens((1, 5, 12), seed=115, scale=0.9, last_row_peak=29.0)
    return [lambda m, x=x, ts=ts, txt=txt: m._forward(x, ts, txt, transformer_options={})]


def _qwen_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    x = distinct_spatial((1, 16, 1, 6, 6), seed=116, scale=0.4, last_peak=11.0, patch=(1, 2, 2))
    ts = torch.tensor([0.5])
    txt = distinct_tokens((1, 5, 12), seed=117, scale=0.9, last_row_peak=29.0)
    return [lambda m, x=x, ts=ts, txt=txt: m._forward(x, ts, txt, transformer_options={})]


def _qwen21_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    x = distinct_spatial((1, 64, 3, 5), seed=118, scale=0.4, last_peak=11.0)
    ts = torch.tensor([0.4])
    txt = distinct_tokens((1, 5, 4), seed=119, scale=0.9, last_row_peak=29.0)
    ref = distinct_spatial((1, 64, 2, 2), seed=120, scale=1.3, last_peak=47.0)
    return [lambda m, x=x, ts=ts, txt=txt, ref=ref: m._forward(
        x, ts, txt, ref_latents=[ref], image_slots=[2], transformer_options={})]


def _flux3_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    ts = torch.tensor([0.6])
    # 9 image + 3 reference + 5 text = 17 joint tokens ([image, ref, txt]).
    # Call 1 spikes image (proves image stream); Call 2 spikes text (tail of joint stream).
    x_peak = distinct_spatial((1, 128, 3, 3), seed=121, scale=0.4, last_peak=11.0)
    x_plain = distinct_spatial((1, 128, 3, 3), seed=121, scale=0.4)
    txt_plain = distinct_tokens((1, 5, 20480), seed=122, scale=0.05)
    txt_peak = distinct_tokens((1, 5, 20480), seed=122, scale=0.05, last_row_peak=2.5)
    ref = distinct_spatial((1, 128, 1, 3), seed=123, scale=0.8)
    opts = {"sigmas": torch.tensor([0.6]), "sample_sigmas": torch.tensor([1.0, 0.6, 0.0])}
    return [
        lambda m, x=x_peak, ts=ts, txt=txt_plain, ref=ref, opts=opts: m(
            x, ts, txt, ref_latents=[ref], transformer_options=dict(opts)),
        lambda m, x=x_plain, ts=ts, txt=txt_peak, ref=ref, opts=opts: m(
            x, ts, txt, ref_latents=[ref], transformer_options=dict(opts)),
    ]


def _lens_calls(_o: str, cfg: dict, _ops) -> list[Callable]:
    x = distinct_spatial((1, 8, 3, 3), seed=124, scale=0.4, last_peak=11.0)
    ts = torch.tensor([0.3])
    cdim = 24 if cfg.get("multi_layer_encoder_feature", True) else 12
    txt = distinct_tokens((1, 5, cdim), seed=125, scale=0.9, last_row_peak=29.0)
    return [lambda m, x=x, ts=ts, txt=txt: m._forward(x, ts, txt, attention_mask=None, transformer_options={})]


def _ernie_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    # Joint stream is [image, text] (9 + 6 = 15 odd); spike only text tail.
    x = distinct_spatial((1, 4, 3, 3), seed=126, scale=0.4)
    ts = torch.tensor([0.5])
    txt = distinct_tokens((1, 6, 24), seed=127, scale=0.9, last_row_peak=29.0)
    return [lambda m, x=x, ts=ts, txt=txt: m(x, ts, txt, transformer_options={})]


def _krea2_calls(_o: str, _cfg: dict, ops) -> list[Callable]:
    # Joint stream is [context (5), image (9)] with both segments odd; 6x6 divides patch=2 cleanly.
    x = distinct_spatial((1, 4, 6, 6), seed=128, scale=0.4, last_peak=11.0, patch=2)
    ts = torch.tensor([0.3])
    txt = distinct_tokens((1, 5, 96), seed=129, scale=0.9)
    ov = _ltx_override(ops)
    return [lambda m, x=x, ts=ts, txt=txt, ov=ov: m._forward(
        x, ts, txt, transformer_options={"optimized_attention_override": ov})]


def _boogu_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    ts = torch.tensor([0.5])
    x_plain = distinct_spatial((1, 4, 6, 6), seed=130, scale=0.4)
    x_peak = distinct_spatial((1, 4, 6, 6), seed=130, scale=0.4, last_peak=11.0, patch=2)
    txt_peak = distinct_tokens((1, 5, 16), seed=131, scale=0.9, last_row_peak=29.0)
    txt_plain = distinct_tokens((1, 5, 16), seed=131, scale=0.9)
    # ref=3 (2x6) pads ref and single (5+3+9=17); ref=2 (2x4) pads combined image (2+9=11).
    # Call 1 spikes instruct & ref; Call 2 spikes noise (tail of noise, joint, single);
    # Call 3 spikes noise with ref_even (tail of padded combined image stream).
    ref_odd_peak = distinct_spatial((1, 4, 2, 6), seed=132, scale=1.3, last_peak=43.0, patch=2)
    ref_odd_plain = distinct_spatial((1, 4, 2, 6), seed=132, scale=1.3)
    ref_even_plain = distinct_spatial((1, 4, 2, 4), seed=133, scale=1.3)
    return [
        lambda m, x=x_plain, ts=ts, txt=txt_peak, ref=ref_odd_peak: m.forward(
            x, ts, txt, 5, ref_latents=[ref], transformer_options={}),
        lambda m, x=x_peak, ts=ts, txt=txt_plain, ref=ref_odd_plain: m.forward(
            x, ts, txt, 5, ref_latents=[ref], transformer_options={}),
        lambda m, x=x_peak, ts=ts, txt=txt_plain, ref=ref_even_plain: m.forward(
            x, ts, txt, 5, ref_latents=[ref], transformer_options={}),
    ]


def _ideogram4_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    # Packed stream is [text (6), image (9)] = 15 odd; spike only image tail.
    x = distinct_spatial((1, 16, 3, 3), seed=133, scale=0.4, last_peak=11.0)
    ts = torch.tensor([0.3])
    txt = distinct_tokens((1, 6, 32), seed=134, scale=0.9)
    return [lambda m, x=x, ts=ts, txt=txt: m._forward(x, ts, txt, transformer_options={})]


def _kandinsky5_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    importlib.import_module("comfy.patcher_extension")
    x = distinct_spatial((1, 4, 1, 6, 10), seed=135, scale=0.4, last_peak=11.0, patch=(1, 2, 2))
    ts = torch.tensor([0.4])
    txt = distinct_tokens((1, 5, 12), seed=136, scale=0.9, last_row_peak=29.0)
    pooled = torch.full((1, 10), 1.5)
    return [lambda m, x=x, ts=ts, txt=txt, pooled=pooled: m._forward(
        x, ts, txt, pooled, transformer_options={})]


def _h3_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    h3 = importlib.import_module("comfy.ldm.minimax.model")
    mb = importlib.import_module("comfy.model_base")
    lat = (6, 6)
    # Packed order is [text (8), audio (4), video (9)] = 21 odd; spike only the final video patch.
    video = distinct_spatial((1, 24, 1, *lat), seed=137, scale=0.4, last_peak=11.0, patch=(1, 2, 2))
    audio = distinct_spatial((1, 32, 2, 2), seed=138, scale=0.8)
    txt = distinct_tokens((1, 8, 40), seed=139, scale=1.1)
    ts = torch.tensor([810.083])
    opts = {"minimax_h3_sigma_shift_video": 1.0, "minimax_h3_sigma_shift_audio": 1.0,
            "sample_sigmas": torch.tensor([1.0, 0.810083, 0.1, 0.0]), "sigmas": ts / 1000.0}
    payload = {"seed": 7, "audio_scale": 1.0}
    payload.update(mb.MiniMaxH3._cond_latents(None, []))
    payload["layout"] = h3.PackedLayout(8, 1, 6, 6, 2)
    return [lambda m, v=video, a=audio, ts=ts, txt=txt, opts=opts, p=payload: m.forward(
        [v.clone(), a.clone()], ts, txt.clone(), dict(opts), minimax_payload=dict(p))]


def _h3_image_calls(_o: str, _cfg: dict, _ops) -> list[Callable]:
    h3 = importlib.import_module("comfy.ldm.minimax.model")
    mb = importlib.import_module("comfy.model_base")
    lat = (6, 6)
    # Packed order is [text (8), video (9)] = 17 odd; spike only the final video patch.
    x = distinct_spatial((1, 24, 1, *lat), seed=140, scale=0.4, last_peak=11.0, patch=(1, 2, 2))
    txt = distinct_tokens((1, 8, 40), seed=141, scale=1.1)
    ts = torch.tensor([500.0])
    opts = {"sample_sigmas": torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]), "sigmas": ts / 1000.0}
    payload = {"seed": 7, "audio_scale": 1.0}
    payload.update(mb.MiniMaxH3._cond_latents(None, []))
    payload["layout"] = h3.PackedLayout(8, 1, 6, 6, 0)
    return [lambda m, x=x, ts=ts, txt=txt, opts=opts, p=payload: m.forward(
        x.clone(), ts, txt.clone(), dict(opts), minimax_payload=dict(p))]


def _wan_calls(kind: str) -> Callable:
    def make(outcome: str, _cfg: dict, _ops) -> list[Callable]:
        if kind == "wan":
            x = distinct_spatial((1, 4, 1, 6, 6), seed=142, scale=0.4, last_peak=11.0, patch=(1, 2, 2))
            extra = {"clip_fea": distinct_tokens((1, 3, 1280), seed=143, scale=0.6)} if outcome == "i2v" else {}
        elif kind == "scail":
            # Sequence is [x, scail_x]; spike only the final pose patch at the tail of x.
            x = distinct_spatial((1, 4, 3, 8, 12), seed=144, scale=0.4)
            extra = {"pose_latents": distinct_spatial((1, 4, 3, 4, 6), seed=145, scale=0.8, last_peak=23.0, patch=(1, 2, 2))}
        elif kind == "scail2":
            x = distinct_spatial((1, 4, 1, 12, 12), seed=146, scale=0.4)
            extra = {"pose_latents": distinct_spatial((1, 4, 1, 6, 6), seed=147, scale=0.8, last_peak=23.0, patch=(1, 2, 2)),
                     "sam_latents": distinct_spatial((1, 3, 1, 6, 6), seed=148, scale=1.0)}
        else:
            x = distinct_spatial((1, 4, 1, 8, 8), seed=149, scale=0.4, last_peak=11.0, patch=(1, 2, 2))
            extra = {"audio_embed": distinct_tokens((1, 4, 5), seed=150, scale=0.9)}
        ts = torch.tensor([400.0])
        txt = distinct_tokens((1, 7, 12), seed=151, scale=1.2)
        return [lambda m, x=x, ts=ts, txt=txt, extra=extra: m._forward(
            x, ts, txt, transformer_options={}, **extra)]

    return make


_WAN_BASE = {
    "patch_size": (1, 2, 2), "text_len": 7, "in_dim": 4, "dim": 32, "ffn_dim": 64,
    "freq_dim": 16, "text_dim": 12, "out_dim": 4, "num_heads": 2, "num_layers": 1,
}


def _anima_kernel(_ops):
    p2 = importlib.import_module("comfy.ldm.cosmos.predict2")

    def kernel(q, k, v, heads):
        shaped = [t.reshape(t.shape[0], t.shape[1], heads, -1) for t in (q, k, v)]
        return p2.torch_attention_op(*shaped)

    return kernel


COMBO_SPECS: dict[str, FamilySpec] = {
    "Flux": FamilySpec(
        FluxAdapter,
        lambda _o, c: {**c, "depth": 1, "depth_single_blocks": 1},
        _flux_calls,
        lambda _ops: importlib.import_module("comfy.ldm.flux.math").optimized_attention,
        patches=_flux_patches,
    ),
    "Chroma": FamilySpec(
        ChromaAdapter,
        lambda _o, c: {**c, "in_channels": 16, "out_channels": 16, "depth": 1, "depth_single_blocks": 1},
        _chroma_calls,
        lambda _ops: importlib.import_module("comfy.ldm.flux.math").optimized_attention,
        patches=_flux_patches,
    ),
    "ChromaRadiance": FamilySpec(
        ChromaAdapter,
        lambda _o, c: {**c, "depth": 1, "depth_single_blocks": 1, "nerf_depth": 1,
                       "nerf_hidden_size": 16, "nerf_mlp_ratio": 1, "patch_size": 4, "nerf_tile_size": 16},
        _radiance_calls,
        lambda _ops: importlib.import_module("comfy.ldm.flux.math").optimized_attention,
        patches=_flux_patches,
    ),
    "HunyuanVideo": FamilySpec(
        HunyuanAdapter,
        lambda _o, c: {**c, "depth": 1, "depth_single_blocks": 1},
        _hunyuan_calls,
        lambda _ops: _sdpa_kernel,
        patches=_hunyuan_patches,
    ),
    "LTXVModel": FamilySpec(
        LTXAdapter,
        lambda _o, c: {**c, "num_layers": 1},
        _ltxv_calls,
        lambda _ops: _sdpa_kernel,
    ),
    "LTXAVModel": FamilySpec(
        LTXAdapter,
        lambda _o, c: {**c, "num_layers": 1, "audio_in_channels": 128, "audio_out_channels": 128},
        _ltxav_calls,
        lambda _ops: _sdpa_kernel,
    ),
    "CogVideoXTransformer3DModel": FamilySpec(
        CogVideoXAdapter,
        lambda _o, c: {"num_attention_heads": 6, "attention_head_dim": 16, "in_channels": 4, "out_channels": 4,
                       "time_embed_dim": 16, "text_embed_dim": 12, "num_layers": 1, "patch_size": 2,
                       "sample_frames": 8, "sample_height": 12, "sample_width": 12, **c},
        _cogvideo_calls,
        lambda _ops: importlib.import_module("comfy.ldm.cogvideo.model").optimized_attention,
    ),
    "Anima": FamilySpec(
        AnimaAdapter,
        lambda _o, c: {**c, "max_img_h": 64, "max_img_w": 64, "max_frames": 8, "in_channels": 4, "out_channels": 4,
                       "model_channels": 32, "num_blocks": 1, "num_heads": 2, "crossattn_emb_channels": 12,
                       "adaln_lora_dim": 16},
        _anima_calls,
        _anima_kernel,
    ),
    "QwenImageTransformer2DModel": FamilySpec(
        QwenImageAdapter,
        lambda _o, c: {"patch_size": 2, "in_channels": 64, "out_channels": 16, "num_layers": 1,
                       "attention_head_dim": 16, "num_attention_heads": 2, "joint_attention_dim": 12,
                       "pooled_projection_dim": 8, "axes_dims_rope": (4, 6, 6), **c},
        _qwen_calls,
        lambda _ops: _sdpa_kernel,
        patches=_qwen_patches,
    ),
    "QwenImage21Transformer2DModel": FamilySpec(
        QwenImage21Adapter,
        lambda _o, c: {"in_channels": 64, "out_channels": 64, "num_layers": 1, "attention_head_dim": 6,
                       "num_attention_heads": 2, "context_in_dim": 4, "mlp_ratio": 1,
                       "axes_dims_rope": (2, 2, 2), **c},
        _qwen21_calls,
        lambda _ops: importlib.import_module("comfy.ldm.qwen_image21.model").optimized_attention,
        ctx_attention=lambda: SimpleNamespace(effective_kernel="TORCH_FLASH"),
        post_build=lambda m: m.reset_prefix_cache(False),
    ),
    "Flux3": FamilySpec(
        Flux3Adapter,
        lambda _o, c: {"hidden_size": 256, "num_heads": 2, "depth": 1, "depth_single_blocks": 1, **c},
        _flux3_calls,
        lambda _ops: importlib.import_module("comfy.ldm.flux3.model").optimized_attention,
    ),
    "LensTransformer2DModel": FamilySpec(
        LensAdapter,
        lambda _o, c: {"patch_size": 2, "in_channels": 8, "out_channels": 2, "num_layers": 1,
                       "attention_head_dim": 8, "num_attention_heads": 4, "enc_hidden_dim": 12,
                       "axes_dims_rope": (2, 2, 4), "selected_layer_index": (0, 1), **c},
        _lens_calls,
        lambda _ops: importlib.import_module("comfy.ldm.lens.model").optimized_attention,
        patches=_lens_patches,
    ),
    "ErnieImageModel": FamilySpec(
        ErnieAdapter,
        lambda _o, c: {"hidden_size": 32, "num_attention_heads": 2, "num_layers": 1, "ffn_hidden_size": 64,
                       "in_channels": 4, "out_channels": 4, "patch_size": 1, "text_in_dim": 24,
                       "rope_theta": 256, "rope_axes_dim": (4, 6, 6), "eps": 1e-5, **c},
        _ernie_calls,
        lambda _ops: importlib.import_module("comfy.ldm.ernie.model").optimized_attention,
    ),
    "SingleStreamDiT": FamilySpec(
        Krea2Adapter,
        lambda _o, c: {"features": 64, "tdim": 32, "txtdim": 32, "heads": 4, "kvheads": 2, "multiplier": 4,
                       "layers": 1, "patch": 2, "channels": 4, "txtlayers": 3, "txtheads": 2, "txtkvheads": 2, **c},
        _krea2_calls,
        lambda _ops: _gqa_kernel(2),
    ),
    "BooguTransformer2DModel": FamilySpec(
        BooguAdapter,
        lambda _o, c: {"patch_size": 2, "in_channels": 4, "hidden_size": 32, "num_layers": 1,
                       "num_double_stream_layers": 1, "num_refiner_layers": 1, "num_attention_heads": 4,
                       "num_kv_heads": 2, "multiple_of": 16, "axes_dim_rope": (2, 2, 4),
                       "axes_lens": (64, 64, 64), "instruction_feat_dim": 16, "timestep_scale": 1000.0, **c},
        _boogu_calls,
        lambda _ops: _gqa_kernel(2),
    ),
    "Ideogram4Transformer2DModel": FamilySpec(
        Ideogram4Adapter,
        lambda _o, c: {"in_channels": 16, "num_layers": 1, "num_attention_heads": 2, "attention_head_dim": 16,
                       "intermediate_size": 64, "adaln_dim": 16, "llm_features_dim": 32, "rope_theta": 10000.0,
                       "mrope_section": (4, 2, 2), **c},
        _ideogram4_calls,
        lambda _ops: _sdpa_kernel,
    ),
    "Kandinsky5": FamilySpec(
        Kandinsky5Adapter,
        lambda _o, c: {"in_visual_dim": 4, "out_visual_dim": 4, "in_text_dim": 12, "in_text_dim2": 10,
                       "time_dim": 16, "model_dim": 32, "ff_dim": 64, "visual_embed_dim": 16,
                       "patch_size": (1, 2, 2), "num_text_blocks": 1, "num_visual_blocks": 1,
                       "axes_dims": (4, 6, 6), **c},
        _kandinsky5_calls,
        lambda _ops: importlib.import_module("comfy.ldm.kandinsky5.model").optimized_attention,
    ),
    "MiniMaxH3Model": FamilySpec(
        MiniMaxH3Adapter,
        lambda _o, c: {"hidden_size": 48, "num_layers": 1, "token_refiner_num_layers": 1,
                       "num_attention_heads": 2, "attention_head_dim": 24, "ffn_hidden_size": 64,
                       "text_dim": 40, "time_embed_dim": 16, "rope_inv_freq_len": 4,
                       "adaln_curve_grid": 4097, **c},
        _h3_calls,
        lambda _ops: importlib.import_module("comfy.ldm.minimax.model").optimized_attention,
        patches=lambda: ((minimax_h3, "sp_world", lambda: WORLD),),
    ),
    "MiniMaxH3ImageModel": FamilySpec(
        MiniMaxH3ImageAdapter,
        lambda _o, c: {"pdd_sigmas": [1.0, 0.75, 0.5, 0.25, 0.0], "pdd_steps": 4, "hidden_size": 48,
                       "num_layers": 1, "token_refiner_num_layers": 1, "num_attention_heads": 2,
                       "attention_head_dim": 24, "ffn_hidden_size": 64, "text_dim": 40, "time_embed_dim": 8,
                       "rope_inv_freq_len": 4, "adaln_curve_grid": 1025, **c},
        _h3_image_calls,
        lambda _ops: importlib.import_module("comfy.ldm.minimax.model").optimized_attention,
        patches=lambda: ((minimax_h3_image, "sp_world", lambda: WORLD),),
    ),
    "WanModel": FamilySpec(
        WanAdapter,
        lambda _o, c: {**_WAN_BASE, **c},
        _wan_calls("wan"),
        lambda _ops: importlib.import_module("comfy.ldm.wan.model").optimized_attention,
    ),
    "SCAILWanModel": FamilySpec(
        SCAILAdapter,
        lambda _o, c: {**_WAN_BASE, **c},
        _wan_calls("scail"),
        lambda _ops: importlib.import_module("comfy.ldm.wan.model").optimized_attention,
        world=4,
        patches=lambda: ((wan_variants, "_requested_ring_degree", lambda: 1),),
    ),
    "SCAIL2WanModel": FamilySpec(
        SCAIL2Adapter,
        lambda _o, c: {**_WAN_BASE, "mask_in_dim": 3, **c},
        _wan_calls("scail2"),
        lambda _ops: importlib.import_module("comfy.ldm.wan.model").optimized_attention,
        patches=lambda: ((wan_variants, "_requested_ring_degree", lambda: 1),),
    ),
    "WanDancerModel": FamilySpec(
        WanDancerAdapter,
        lambda _o, c: {**_WAN_BASE, "audio_inject_layers": [0], "music_dim": 16, "music_heads": 2,
                       "music_feature_dim": 5, "music_latent_dim": 16, **c},
        _wan_calls("wan_dancer"),
        lambda _ops: importlib.import_module("comfy.ldm.wan.model").optimized_attention,
        world=3,
        patches=lambda: ((wan_variants, "_requested_ring_degree", lambda: 1),),
        stock_only=frozenset({"music_injector.injector.0.q", "music_injector.injector.0.k"}),
    ),
}


def _construct_toy_model(klass: type, kwargs: dict, ops):
    if klass.__name__ == "Anima":
        # Stock Anima.__init__ unconditionally constructs a 6-layer 1024-wide LLMAdapter (~539 MB)
        # that _forward never invokes; shrink it to toy dimensions so 32 layouts stay well within CPU RSS.
        anima_mod = importlib.import_module(klass.__module__)
        orig_adapter = getattr(anima_mod, "LLMAdapter", None)
        if orig_adapter is not None:
            def _toy_llm_adapter(*args, **kw):
                kw.setdefault("source_dim", 16)
                kw.setdefault("target_dim", 16)
                kw.setdefault("model_dim", 16)
                kw.setdefault("num_layers", 1)
                kw.setdefault("num_heads", 2)
                return orig_adapter(*args, **kw)

            anima_mod.LLMAdapter = _toy_llm_adapter
            try:
                return klass(**kwargs, device="cpu", dtype=torch.float32, operations=ops.disable_weight_init)
            finally:
                anima_mod.LLMAdapter = orig_adapter
    return klass(**kwargs, device="cpu", dtype=torch.float32, operations=ops.disable_weight_init)


def build_toy_model(klass: type, spec: FamilySpec, outcome: str, config: dict, ops, *, seed: int = 17):
    """Build a small real CPU model with deterministic weights for one layout."""
    kwargs = spec.build_kwargs(outcome, config)
    model = _construct_toy_model(klass, kwargs, ops)
    if klass.__name__ in ("MiniMaxH3Model", "MiniMaxH3ImageModel"):
        _fill_h3(model, seed)
    else:
        fill_parameters(model, seed=seed, std=0.05)
    _preserve_last_row_spike(model)
    model.requires_grad_(False)
    if spec.post_build is not None:
        spec.post_build(model)
    return model


def verify_combination(monkeypatch, klass: type, outcome: str, label: str, config: dict, ops,
                       *, calls_override: list[Callable] | None = None) -> tuple[str, set[str]]:
    """Trace one layout against its stock reference or verify its unsupported reason.

    Returns ``("unsupported", set())`` or ``("supported", quantized_paths)``.
    """
    class_name = klass.__name__
    spec = COMBO_SPECS[class_name]
    rule = unsupported_rule(class_name, outcome, config)
    calls = calls_override if calls_override is not None else spec.make_calls(outcome, config, ops)
    model = build_toy_model(klass, spec, outcome, config, ops)

    if rule is not None:
        try:
            with torch.no_grad():
                calls[0](model)
        except rule.exception as exc:
            assert rule.match in str(exc), (
                f"{class_name} {outcome} {label}: caught {type(exc).__name__}({exc!r}), "
                f"expected message matching {rule.match!r} ({rule.reason})"
            )
            return "unsupported", set()
        raise AssertionError(
            f"{class_name} {outcome} {label}: recorded unsupported ({rule.reason}) "
            f"expecting {rule.exception.__name__}, but stock forward succeeded"
        )

    role_table = every_family._role_of(spec.adapter_cls())
    assert role_table is not None, spec.adapter_cls
    assert_every_block_linear_named(model, role_table)
    all_paths: set[str] = set()
    opened_streams: set[str] = set()
    seen_streams: set[str] = set()
    padded_streams: set[str] = set()
    sensitive_streams: set[str] = set()
    for call in calls:
        with monkeypatch.context() as mp:
            recorder = ScaleRecorder(mp)
            stock_model = copy.deepcopy(model)
            assert ScaleRecorder.install(stock_model) > 0, (class_name, outcome, label)
            with torch.no_grad():
                call(stock_model)
            stock_calls = recorder.take()[0]
            assert stock_calls, f"{class_name} {outcome} {label}: stock quantized nothing"
            paths = {path for path, _amax in stock_calls}
            assert any(_is_block_linear(p) for p in paths), (
                f"{class_name} {outcome} {label}: no block Linear quantized: {sorted(paths)}")
            assert any(not _is_block_linear(p) for p in paths), (
                f"{class_name} {outcome} {label}: no entry/off-block/final Linear quantized: {sorted(paths)}")
            for prefix in _expected_non_block_prefixes(class_name, config):
                assert any(p == prefix or p.startswith(f"{prefix}.") for p in paths), (
                    f"{class_name} {outcome} {label}: expected non-block projection {prefix!r} "
                    f"to be quantized, saw {sorted(p for p in paths if not _is_block_linear(p))}")
            all_paths.update(paths)

            nan_pads(mp)
            harness = install(mp, spec.kernel(ops), world=spec.world)
            for mod, attr, value in spec.patches():
                mp.setattr(mod, attr, value)
            orig_real_rows = scale_rows.real_rows
            orig_spans = scale_rows.spans
            probe_lock = threading.Lock()
            rank_call_ord: dict[tuple[int, str, str], int] = {}
            call_operands: dict[tuple[str, str, int], dict[int, tuple[float, float, bool]]] = {}

            def traced_real_rows(role, streams, _orig=orig_real_rows, _lock=probe_lock):
                with _lock:
                    opened_streams.update(streams.keys())
                return _orig(role, streams)

            def traced_spans(path: str, value: torch.Tensor, _orig=orig_spans,
                             _lock=probe_lock, _ord=rank_call_ord, _ops=call_operands):
                views = _orig(path, value)
                scope = scale_rows._SCOPE.get()
                if scope is not None:
                    sname = scope.role(path)
                    if sname is not None and sname in scope.streams:
                        st = scope.streams[sname]
                        rank = base.sp_rank()
                        axis = st.axis % value.ndim
                        full_v = max((float(v.abs().amax()) for v in views), default=0.0)
                        trimmed_views: list[torch.Tensor] = []
                        nonempty = [i for i, (_loc, real) in enumerate(st.segments) if real > 0]
                        last_seg = nonempty[-1] if nonempty else -1
                        offset = 0
                        for idx, (loc, real) in enumerate(st.segments):
                            keep = (real - 1) if idx == last_seg else real
                            if keep > 0:
                                trimmed_views.append(value.narrow(axis, offset, keep))
                            offset += loc
                        trim_v = max((float(v.abs().amax()) for v in trimmed_views), default=0.0)
                        with _lock:
                            seen_streams.add(sname)
                            if any(real < loc for loc, real in st.segments):
                                padded_streams.add(sname)
                            seq_ord = _ord.get((rank, sname, path), 0)
                            _ord[(rank, sname, path)] = seq_ord + 1
                            _ops.setdefault((sname, path, seq_ord), {})[rank] = (
                                full_v, trim_v, bool(nonempty))
                return views

            mp.setattr(scale_rows, "real_rows", traced_real_rows)
            mp.setattr(scale_rows, "spans", traced_spans)
            ctx_attn = spec.ctx_attention() or base.make_usp_attention("TORCH_FLASH")
            reduce = fabric_max(harness)
            rank_models = replicas(model, spec.world)
            for rank_model in rank_models:
                spec.adapter_cls().inject_usp(rank_model, InjectionContext(
                    topology_sp=spec.world, usp_attention=ctx_attn, pure_ulysses=True))
                ScaleRecorder.install(rank_model, reduce)
            run_ranks(harness, rank_models, call)
            assert_scales_match(stock_calls, recorder.take(), spec.world, stock_only=spec.stock_only)
            for (sname, _path, _seq_ord), by_rank in call_operands.items():
                live_ranks = [r for r, (_f, _t, has_r) in by_rank.items() if has_r]
                if not live_ranks:
                    continue
                tail_rank = max(live_ranks)
                full_global = max(f for f, _t, _h in by_rank.values())
                trimmed_global = max(
                    t if r == tail_rank else f for r, (f, t, _h) in by_rank.items())
                if trimmed_global < full_global - 1e-5 * max(1.0, full_global):
                    sensitive_streams.add(sname)
    if calls_override is None:
        assert opened_streams, f"{class_name} {outcome} {label}: no sharded stream opened"
        assert seen_streams == opened_streams, (
            f"{class_name} {outcome} {label}: opened sharded streams never reached spans: "
            f"{sorted(opened_streams - seen_streams)}"
        )
        assert padded_streams == opened_streams, (
            f"{class_name} {outcome} {label}: sharded streams never padded: "
            f"{sorted(opened_streams - padded_streams)}"
        )
        assert sensitive_streams == opened_streams, (
            f"{class_name} {outcome} {label}: sharded streams lacked operand-level truncation sensitivity "
            f"on their final real row: {sorted(opened_streams - sensitive_streams)}"
        )
    return "supported", all_paths


def make_two_flag_flux_mutant(stock_flux: type, mode: str) -> type:
    """Subclass ``Flux`` that alters one Linear's operand only when two flags coexist.

    The mutated Linear keeps the exact same module path name (``double_blocks.0.txt_mlp.0``
    for ``truncate``, ``double_blocks.0.img_mlp.0`` for ``poison``), so name-only walks and
    single-flag tests pass unchanged while operand tracing on the two-flag combination fails.
    """
    def _mutant_pre_hook(module, args, kwargs):
        img = kwargs["img"] if "img" in kwargs else args[0]
        txt = kwargs["txt"] if "txt" in kwargs else args[1]
        if mode == "truncate":
            # Feed image rows (same local shape, peak on rank 1's last real row)
            # into txt_mlp[0] while FLUX_SCALE_ROLES slices it with text's real rows.
            _ = module.txt_mlp[0](img)
        elif mode == "poison":
            # Feed text rows (holding rank 1's NaN pad row) into img_mlp[0]
            # while FLUX_SCALE_ROLES slices it with image's full local rows.
            _ = module.img_mlp[0](txt)
        else:
            raise ValueError(mode)
        return None

    class _TwoFlagMutantFlux(stock_flux):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.params.global_modulation and self.txt_norm is not None and self.double_blocks:
                self.double_blocks[0].register_forward_pre_hook(_mutant_pre_hook, with_kwargs=True)

    _TwoFlagMutantFlux.__name__ = stock_flux.__name__
    _TwoFlagMutantFlux.__module__ = stock_flux.__module__
    return _TwoFlagMutantFlux
