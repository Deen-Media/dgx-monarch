"""Every family's role table names each block Linear under every layout ComfyUI builds.

Under the shared NVFP4 activation scale a block Linear the family's role table
does not know refuses (adapters/scale_rows.py), so a layout ComfyUI's
detection builds and the table does not cover turns a render that works into
a refusal. This walks, on real ComfyUI, every model class each scoped family
binds (its adapter's model base classes), built on the meta device:

- under each boolean flag ComfyUI's own detection sets (read from the source of
  ``comfy.model_detection`` at test time, so a flag new on master is flipped
  here with no change) that the class takes, flipped alone and all together;
- under each non-boolean detection outcome the family's adapter accepts
  (``OUTCOMES``: a Wan ``model_type``, a Hunyuan variant, a CogVideoX version);

and fails naming the family, the class, the flags and every unnamed path. A
flag today's class takes and later stops taking fails too (``EXPECTED``):
detection and the class have parted. ``CANNOT_BUILD`` says which layouts the
test cannot build, and why. The comfy-canary job runs it against comfy master
and the newest release.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import re
import sys

import torch

from pad_rows_comfy_helpers import real_comfy

# Classes whose constructor has no complete default: the toy values the pack's
# other tests build them with.
BASE = {
    "Flux": {"in_channels": 16, "out_channels": 16, "vec_in_dim": None, "context_in_dim": 64,
             "hidden_size": 256, "mlp_ratio": 4.0, "num_heads": 2, "depth": 2,
             "depth_single_blocks": 2, "axes_dim": [16, 56, 56], "theta": 10000,
             "patch_size": 2, "qkv_bias": True, "guidance_embed": False, "txt_ids_dims": []},
    "Chroma": {"image_model": None, "in_channels": 4, "out_channels": 4, "context_in_dim": 8,
               "hidden_size": 64, "mlp_ratio": 2.0, "num_heads": 2, "depth": 2,
               "depth_single_blocks": 2, "axes_dim": [8, 12, 12], "theta": 10000,
               "patch_size": 2, "qkv_bias": True, "in_dim": 64, "out_dim": 64,
               "hidden_dim": 32, "n_layers": 1, "txt_ids_dims": [2, 2, 4], "vec_in_dim": None},
    "HunyuanVideo": {"in_channels": 4, "out_channels": 4, "vec_in_dim": None,
                     "context_in_dim": 32, "hidden_size": 64, "mlp_ratio": 4.0, "num_heads": 2,
                     "depth": 2, "depth_single_blocks": 2, "axes_dim": [16, 16], "theta": 256,
                     "patch_size": [1, 1], "qkv_bias": True, "guidance_embed": False,
                     "byt5": True, "meanflow": False, "use_cond_type_embedding": False,
                     "vision_in_dim": None, "meanflow_sum": False},
    "MiniMaxH3ImageModel": {"pdd_sigmas": [1.0, 0.75, 0.5, 0.25, 0.0]},
    "Anima": {"max_img_h": 240, "max_img_w": 240, "max_frames": 128, "in_channels": 16,
              "out_channels": 16, "patch_spatial": 2, "patch_temporal": 1,
              "concat_padding_mask": True, "model_channels": 256, "num_blocks": 2,
              "num_heads": 16, "crossattn_emb_channels": 1024, "pos_emb_cls": "rope3d",
              "pos_emb_learnable": True, "pos_emb_interpolation": "crop", "min_fps": 1,
              "max_fps": 30, "use_adaln_lora": True, "adaln_lora_dim": 256,
              "rope_h_extrapolation_ratio": 4.0, "rope_w_extrapolation_ratio": 4.0,
              "rope_t_extrapolation_ratio": 1.0, "extra_per_block_abs_pos_emb": False},
}
# Non-boolean detection outcomes, each a configuration the family's adapter accepts.
OUTCOMES = {
    "WanModel": {"t2v": {"model_type": "t2v"}, "i2v": {"model_type": "i2v"}},
    "HunyuanVideo": {
        "image 2.1": {},
        "video 1.5": {"patch_size": [1, 1, 1], "axes_dim": [8, 12, 12], "guidance_embed": True,
                      "use_cond_type_embedding": True, "vision_in_dim": 16},
    },
    "CogVideoXTransformer3DModel": {
        "1.0": {"patch_size_t": None, "use_rotary_positional_embeddings": False},
        "1.5": {"patch_size_t": 2, "use_rotary_positional_embeddings": True},
    },
}
# Layouts this test cannot build, by class and flag, with the reason. Every flag
# and outcome above builds today on ComfyUI 0.47.0 and master, so it is empty;
# a layout that stops building fails, naming itself, until it is listed here.
# Out of scope by design: model bases no scoped adapter binds (Wan VACE, camera,
# S2V or HuMo; Wan-Animate 2, MOSS-Image, Mage Flow, PixelDiT, Z-Image and
# Omnigen2, whose forwards open no shared-scale scope).
CANNOT_BUILD: dict[tuple[str, str], str] = {}
# The detection flags each class took when this test was written: one it stops
# taking fails, where the walk alone would flip it no more.
EXPECTED = {
    "Flux": {"global_modulation", "guidance_embed", "mlp_silu_act", "ops_bias", "qkv_bias",
             "txt_norm", "yak_mlp"},
    "Chroma": {"qkv_bias"},
    "HunyuanVideo": {"byt5", "guidance_embed", "meanflow", "meanflow_sum", "qkv_bias",
                     "use_cond_type_embedding"},
    "Flux3": {"flow_map", "fused_qkv"},
    "QwenImageTransformer2DModel": {"use_additional_t_cond"},
    "QwenImage21Transformer2DModel": {"fused_mlp"},
    "MiniMaxH3Model": {"gate_compress"},
    "WanModel": {"cross_attn_norm", "qk_norm"},
    "CogVideoXTransformer3DModel": {"use_learned_positional_embeddings",
                                    "use_rotary_positional_embeddings"},
}


def _detection_flags(model_detection) -> set[str]:
    """Every ``dit_config`` key ComfyUI's detection sets to a boolean."""
    keys = set()
    for node in ast.walk(ast.parse(inspect.getsource(model_detection))):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        boolean = ((isinstance(value, ast.Constant) and isinstance(value.value, bool))
                   or isinstance(value, (ast.Compare, ast.BoolOp))
                   or (isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not))
                   or (isinstance(value, ast.Call)
                       and getattr(value.func, "id", "") in ("any", "all", "bool",
                                                             "any_suffix_in")))
        for target in node.targets:
            if (boolean and isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name) and target.value.id == "dit_config"
                    and isinstance(target.slice, ast.Constant)):
                keys.add(target.slice.value)
    return keys


def _model_class(model_base_class):
    """The diffusion model class a model base builds (its ``unet_model``)."""
    for owner in model_base_class.__mro__:
        init = vars(owner).get("__init__")
        if init is None:
            continue
        match = re.search(r"unet_model\s*=\s*([\w.]+)", inspect.getsource(init))
        if match and match.group(1) != "UNetModel":
            module, name = match.group(1).rsplit(".", 1)
            return getattr(importlib.import_module(module), name)
    return None


def _accepted(klass) -> dict[str, object]:
    """Constructor keywords the class takes, through **kwargs and a Params dataclass, with defaults."""
    found: dict[str, object] = {}
    for owner in klass.__mro__:
        init = vars(owner).get("__init__")
        if init is None or owner is object:
            continue
        parameters = inspect.signature(init).parameters
        for name, parameter in parameters.items():
            found.setdefault(name, parameter.default)
        if not any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
            break
    params = getattr(sys.modules[klass.__module__], f"{klass.__name__}Params", None)
    if params is not None and dataclasses.is_dataclass(params):
        for field in dataclasses.fields(params):
            found.setdefault(field.name, field.default)
    return found


def _scoped_families():
    """(family, role table, model base class names) of every family that scopes the scale."""
    from dgx_monarch.adapters import ADAPTERS, scale_rows
    from dgx_monarch.adapters.wan_family import WAN_SCALE_ROLES

    rows = []
    for adapter in ADAPTERS:
        module = sys.modules[type(adapter).__module__]
        tables = [value for name, value in vars(module).items()
                  if name.endswith("SCALE_ROLES") and callable(value)]
        if module.__name__.endswith("wan_variants"):  # SCAIL and WanDancer scope under Wan's
            tables = [WAN_SCALE_ROLES]
        if len(tables) != 1:
            continue
        names = tuple(dict.fromkeys((*getattr(adapter, "model_base_classes", ()),
                                     *(getattr(adapter, "exact_model_base_classes", ()) or ()))))
        rows.append((adapter.family, tables[0], names))
    assert scale_rows.UNLISTED and rows
    return rows


def _unlisted(model, role) -> list[str]:
    from dgx_monarch.adapters import scale_rows
    from dgx_monarch.adapters.fsdp_blocks import BLOCK_LIST_ATTRS

    return sorted({re.sub(r"\.\d+\.", ".N.", name, count=1)
                   for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear)
                   and any(name.startswith(f"{attr}.") for attr in BLOCK_LIST_ATTRS)
                   and role(name) == scale_rows.UNLISTED})


def test_every_scoped_family_names_every_block_linear_under_every_detected_layout():
    with real_comfy("scale-rows-every-family", "comfy.model_detection", "comfy.model_base") as (
            ops, model_detection, model_base):
        flags = _detection_flags(model_detection)
        assert {"yak_mlp", "qkv_bias", "fused_qkv"} <= flags  # the reader still finds them
        problems: list[str] = []
        walked: set[str] = set()
        for family, role, names in _scoped_families():
            for name in names:
                base_class = getattr(model_base, name, None)
                if base_class is None:
                    continue  # a ComfyUI that predates the family binds nothing here
                klass = _model_class(base_class)
                if klass is None:
                    problems.append(f"{family} {name}: no model class found")
                    continue
                accepted = _accepted(klass)
                for flag in sorted(EXPECTED.get(klass.__name__, set()) - set(accepted)):
                    problems.append(f"{family} {klass.__name__}: detection sets {flag!r}, which "
                                    "the class no longer takes")
                class_flags = sorted(flags & set(accepted))
                for outcome, extra in OUTCOMES.get(klass.__name__, {"as built": {}}).items():
                    config = {**BASE.get(klass.__name__, {}), **extra}
                    variants = [("defaults", {})]
                    flipped = {}
                    for flag in class_flags:
                        if (klass.__name__, flag) in CANNOT_BUILD:
                            continue
                        start = config.get(flag, accepted.get(flag))
                        value = not bool(start) if start is not inspect.Parameter.empty else True
                        variants.append((f"{flag}={value}", {flag: value}))
                        flipped[flag] = value
                    if len(flipped) > 1:
                        variants.append(("every flag flipped", flipped))
                    for label, change in variants:
                        where = f"{family} {name} {klass.__name__} {outcome} {label}"
                        try:
                            with torch.device("meta"):
                                model = klass(**{**config, **change}, device="meta",
                                              dtype=torch.float32,
                                              operations=ops.disable_weight_init)
                        except Exception as exc:  # named below, never skipped
                            problems.append(f"{where}: does not build ({type(exc).__name__}: "
                                            f"{exc})")
                            continue
                        walked.add(f"{klass.__name__} {outcome} {label}")
                        for path in _unlisted(model, role):
                            problems.append(f"{where}: the role table does not name {path}")
        assert not problems, "\n".join(problems)
        assert len(walked) > 40, sorted(walked)
