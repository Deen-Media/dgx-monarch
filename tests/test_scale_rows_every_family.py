"""Every family's role table names each block Linear under every layout ComfyUI builds.

Under the shared NVFP4 activation scale a block Linear the family's role table
does not know refuses (adapters/scale_rows.py), so a layout ComfyUI's
detection builds and the table does not cover turns a render that works into
a refusal. This walks, on real ComfyUI, the model class of every
``comfy.model_base`` class the pack's own adapter registry accepts for a family
that opens a scale scope (a subclass bound by isinstance included, such as
Chroma Radiance on the Chroma adapter), built on the meta device:

- under each boolean flag ComfyUI's own detection sets (read from the source of
  ``comfy.model_detection`` at test time, so a flag new on master is flipped
  here with no change) that the class takes, and each boolean keyword the
  class takes, which a file's own metadata can set where detection merges it
  into the constructor (LTX, MiniMax H3, Wan), in every combination: each
  alone, every pair and so on up to all together;
- under each non-boolean detection outcome the family's adapter accepts
  (``OUTCOMES``: a Wan ``model_type``, a Hunyuan variant, a CogVideoX version,
  Radiance's NeRF head);

and fails naming the family, the class, the flags and every unnamed path. A
name is no proof of a role, so a flag that builds a block Linear the default
layout lacks must also have a test that runs it under the shared scale and
counts its rows against one GPU (``NUMERIC``;
tests/test_scale_rows_flag_layouts.py), and a set of flags may build no block
Linear that its flags do not build one at a time. Every
adapter module that opens a scope (``real_rows`` or ``named_pads``) must be among
the walked families, so a family lost to discovery fails rather than shrinks. A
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
import itertools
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
    "ChromaRadiance": {"image_model": None, "in_channels": 3, "out_channels": 3,
                       "context_in_dim": 8, "hidden_size": 64, "mlp_ratio": 2.0, "num_heads": 2,
                       "depth": 2, "depth_single_blocks": 2, "axes_dim": [8, 12, 12],
                       "theta": 10000, "patch_size": 16, "qkv_bias": True, "in_dim": 64,
                       "out_dim": 64, "hidden_dim": 32, "n_layers": 1, "txt_ids_dims": [],
                       "vec_in_dim": None, "nerf_hidden_size": 64, "nerf_mlp_ratio": 4,
                       "nerf_depth": 2, "nerf_max_freqs": 8, "nerf_tile_size": 512,
                       "nerf_final_head_type": "linear", "nerf_embedder_dtype": torch.float32,
                       "use_x0": False, "use_sequential_txt_ids": False},
    "MiniMaxH3ImageModel": {"pdd_sigmas": [1.0, 0.75, 0.5, 0.25, 0.0]},
    # LTX builds at its defaults, but at toy width: its classes take the most
    # flags, and every combination of them is built.
    "LTXVModel": {"in_channels": 8, "cross_attention_dim": 32, "attention_head_dim": 8,
                  "num_attention_heads": 4, "caption_channels": 16, "num_layers": 2},
    "LTXAVModel": {"in_channels": 8, "audio_in_channels": 8, "cross_attention_dim": 32,
                   "audio_cross_attention_dim": 16, "attention_head_dim": 8,
                   "audio_attention_head_dim": 8, "num_attention_heads": 4,
                   "audio_num_attention_heads": 2, "caption_channels": 16, "num_layers": 2,
                   "connector_attention_head_dim": 8, "connector_num_attention_heads": 1,
                   "connector_num_layers": 1},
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
    "ChromaRadiance": {"linear NeRF head": {"nerf_final_head_type": "linear"},
                       "conv NeRF head": {"nerf_final_head_type": "conv"}},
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


# A flag that builds a block Linear the default layout lacks needs more than a
# name in the role table: the test that runs it under the shared scale with NaN
# pad rows and counts its rows against one GPU. A flag that adds one and is not
# named here fails the walk.
_FLAG_LAYOUTS = "tests/test_scale_rows_flag_layouts.py::" \
                "test_a_flag_built_block_linear_counts_what_one_gpu_counts"
NUMERIC = {
    ("Flux", "yak_mlp"): f"{_FLAG_LAYOUTS}[flux-gated-mlp]",
    ("Flux3", "fused_qkv"): f"{_FLAG_LAYOUTS}[flux3-fused-qkv]",
    ("MiniMaxH3Model", "gate_compress"): f"{_FLAG_LAYOUTS}[minimax-h3-compress-gate]",
    ("MiniMaxH3ImageModel", "gate_compress"):
        f"{_FLAG_LAYOUTS}[minimax-h3-image-compress-gate]",
    ("QwenImage21Transformer2DModel", "fused_mlp"): f"{_FLAG_LAYOUTS}[qwen-image21-split-mlp]",
    # The LTX test's own toy builds the gated attention.
    ("LTXAVModel", "apply_gated_attention"): "tests/test_scale_rows_families.py::test_ltx",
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


SCOPE_CALLS = ("real_rows", "named_pads", "_named_pads")


def _scope_modules() -> set[str]:
    """The adapter modules whose source opens a shared-scale scope (scale_rows defines it)."""
    from pathlib import Path

    import dgx_monarch.adapters as package

    found = set()
    for path in Path(package.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                func = node.func
                called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                if called in SCOPE_CALLS:
                    found.add(path.stem)
                    break
    return found - {"scale_rows"}


def _role_of(adapter):
    """The role table an adapter's forward scopes under, or None for an unscoped family."""
    from dgx_monarch.adapters.wan_family import WAN_SCALE_ROLES

    module = sys.modules[type(adapter).__module__]
    if module.__name__.endswith("wan_variants"):  # SCAIL and WanDancer scope under Wan's
        return WAN_SCALE_ROLES
    tables = [value for name, value in vars(module).items()
              if name.endswith("SCALE_ROLES") and callable(value)]
    return tables[0] if len(tables) == 1 else None


def _accepted_bases(model_base):
    """(adapter, model base name, class) for every model base the registry accepts.

    Asked of the pack's own registry (``get_adapter``) on a bare instance of each
    ``comfy.model_base`` class, so a subclass bound by isinstance counts and a
    variant an adapter refuses (Wan VACE, plain HunyuanVideo) does not.
    """
    from dgx_monarch.adapters import UnsupportedModelError, get_adapter

    rows = []
    for name, klass in sorted(inspect.getmembers(model_base, inspect.isclass)):
        if klass.__module__ != model_base.__name__ or not issubclass(klass, model_base.BaseModel):
            continue
        try:
            adapter = get_adapter(klass.__new__(klass))
        except UnsupportedModelError:
            continue  # no adapter, or one that refuses this variant
        rows.append((adapter, name, klass))
    return rows


def _block_linears(model) -> dict[str, str]:
    """Each block Linear's path, by the path with its block index written N."""
    from dgx_monarch.adapters.fsdp_blocks import BLOCK_LIST_ATTRS

    return {re.sub(r"\.\d+\.", ".N.", name, count=1): name
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
            and any(name.startswith(f"{attr}.") for attr in BLOCK_LIST_ATTRS)}


def _unlisted(model, role) -> list[str]:
    from dgx_monarch.adapters import scale_rows

    return sorted(shown for shown, name in _block_linears(model).items()
                  if role(name) == scale_rows.UNLISTED)


def test_every_scoped_family_names_every_block_linear_under_every_detected_layout():
    with real_comfy("scale-rows-every-family", "comfy.model_detection", "comfy.model_base") as (
            ops, model_detection, model_base):
        problems, walked = _walk_every_family(ops, model_detection, model_base)
        assert not problems, "\n".join(problems)
        assert len(walked) > 40, sorted(walked)
        # A subclass bound by isinstance, and the keywords a file's own metadata sets.
        for prefix in REQUIRED_WALKS:
            assert any(entry.startswith(prefix) for entry in walked), prefix
        # Flux takes seven detection flags and more: every combination was built.
        flux = [entry for entry in walked if entry.startswith("Flux as built ")]
        assert len(flux) >= 2 ** len(EXPECTED["Flux"]), len(flux)
        assert "Flux as built txt_norm=True yak_mlp=True" in walked


def test_the_layouts_are_every_combination_of_the_flags():
    """With three flags: the defaults, each alone, each pair and all three, once each."""
    class Toy:
        def __init__(self, first=False, second=True, third=False, width=4):
            pass

    layouts = list(_layouts(Toy, _accepted(Toy), set()))
    built = [(config.get("first", False), config.get("second", True), config.get("third", False))
             for _outcome, _label, config in layouts]
    assert sorted(built) == sorted(itertools.product([False, True], repeat=3))
    assert len({label for _outcome, label, _config in layouts}) == 8
    assert all("width" not in config for _outcome, _label, config in layouts)


def test_a_flag_that_builds_a_block_linear_no_test_counts_fails(monkeypatch):
    """A name in the role table is not enough for a Linear only a flag builds: with the
    gated MLP's numeric case taken away, the walk names the flag and what it builds."""
    import test_scale_rows_every_family as this

    monkeypatch.setattr(this, "NUMERIC", {key: value for key, value in NUMERIC.items()
                                          if key != ("Flux", "yak_mlp")})
    with real_comfy("scale-rows-uncounted-flag", "comfy.model_detection",
                    "comfy.model_base") as (ops, model_detection, model_base):
        problems, _walked = _walk_every_family(ops, model_detection, model_base)
    # Every layout with the gated MLP in it, on every model base that builds Flux's class.
    assert problems and all(" Flux as built " in line and "img_mlp.gate_proj" in line
                            for line in problems), problems[:3]
    assert any("Flux as built yak_mlp=True: builds double_blocks.N.img_mlp.down_proj, "
               "double_blocks.N.img_mlp.gate_proj" in line for line in problems), problems[:3]


def test_a_scoped_family_lost_to_discovery_fails(monkeypatch):
    """If discovery stopped reaching a family that opens a scope (here LTX), the walk
    would shrink without a word; the module check names it instead."""
    import test_scale_rows_every_family as this

    role_of = this._role_of
    monkeypatch.setattr(this, "_role_of", lambda adapter: None
                        if type(adapter).__module__.endswith(".ltx") else role_of(adapter))
    with real_comfy("scale-rows-lost-family", "comfy.model_detection", "comfy.model_base") as (
            ops, model_detection, model_base):
        problems, _walked = _walk_every_family(ops, model_detection, model_base)
    assert any("adapter module ltx.py opens a scale scope" in line for line in problems)


def _walk_every_family(ops, model_detection, model_base):
    """Every unnamed path and broken layout (problems), and every layout walked."""
    flags = _detection_flags(model_detection)
    assert {"yak_mlp", "qkv_bias", "fused_qkv"} <= flags  # the reader still finds them
    problems: list[str] = []
    walked: set[str] = set()
    walked_modules: set[str] = set()
    for adapter, name, base_class in _accepted_bases(model_base):
        family, role = adapter.family, _role_of(adapter)
        if role is None:
            continue  # an unscoped family; the module check below holds that list
        walked_modules.add(type(adapter).__module__.rsplit(".", 1)[-1])
        klass = _model_class(base_class)
        if klass is None:
            problems.append(f"{family} {name}: no model class found")
            continue
        accepted = _accepted(klass)
        for flag in sorted(EXPECTED.get(klass.__name__, set()) - set(accepted)):
            problems.append(f"{family} {klass.__name__}: detection sets {flag!r}, which "
                            "the class no longer takes")
        default_paths: dict[str, set[str]] = {}
        counted: dict[str, set[str]] = {}
        for outcome, label, kwargs in _layouts(klass, accepted, flags):
            where = f"{family} {name} {klass.__name__} {outcome} {label}"
            try:
                with torch.device("meta"):
                    model = klass(**kwargs, device="meta", dtype=torch.float32,
                                  operations=ops.disable_weight_init)
            except Exception as exc:  # named below, never skipped
                problems.append(f"{where}: does not build ({type(exc).__name__}: {exc})")
                continue
            walked.add(f"{klass.__name__} {outcome} {label}")
            problems += [f"{where}: the role table does not name {path}"
                         for path in _unlisted(model, role)]
            # A layout that builds a block Linear the defaults lack: a name is no
            # proof of its role, so a test must count its rows (NUMERIC).
            paths = set(_block_linears(model))
            if label == "defaults":
                default_paths[outcome] = counted[outcome] = paths
                continue
            added = sorted(paths - counted.get(outcome, paths))
            flag = label.partition("=")[0]
            if added and " " not in label and (klass.__name__, flag) in NUMERIC:
                counted[outcome] = counted[outcome] | paths
            elif added:
                problems.append(
                    f"{where}: builds {', '.join(added)}, which the default layout lacks, and "
                    "no test counts those rows under the shared scale; add a case to "
                    "tests/test_scale_rows_flag_layouts.py and name it in NUMERIC")
    missing = sorted(_scope_modules() - walked_modules)
    problems += [f"adapter module {module}.py opens a scale scope, but no model base the "
                 "registry accepts reaches it with a role table" for module in missing]
    return problems, walked


# Walks this test must make whatever discovery finds: Radiance on the Chroma adapter,
# and keyword booleans for the classes whose files carry their own constructor config.
REQUIRED_WALKS = ("ChromaRadiance conv NeRF head", "LTXVModel as built cross_attention_adaln=",
                  "LTXAVModel as built apply_gated_attention=",
                  "MiniMaxH3Model as built gate_compress=", "WanModel i2v qk_norm=")


def _layouts(klass, accepted, flags):
    """(outcome, label, kwargs) for each layout of ``klass`` the test builds.

    Per outcome: the defaults, each flag flipped alone, and every set of two
    or more flags flipped together, up to all of them: with n flags, 2**n
    layouts. The flags are detection's booleans the class takes and every
    boolean keyword it takes, which a file's own metadata can set where
    detection merges the file's config into the constructor.
    """
    keywords = {key for key, default in accepted.items() if isinstance(default, bool)}
    class_flags = sorted((flags & set(accepted)) | keywords)
    for outcome, extra in OUTCOMES.get(klass.__name__, {"as built": {}}).items():
        config = {**BASE.get(klass.__name__, {}), **extra}
        yield outcome, "defaults", config
        flipped = {}
        for flag in class_flags:
            if (klass.__name__, flag) in CANNOT_BUILD:
                continue
            start = config.get(flag, accepted.get(flag))
            value = not bool(start) if start is not inspect.Parameter.empty else True
            flipped[flag] = value
            yield outcome, f"{flag}={value}", {**config, flag: value}
        for count in range(2, len(flipped) + 1):
            for chosen in itertools.combinations(sorted(flipped), count):
                label = ("every flag flipped" if count == len(flipped)
                         else " ".join(f"{flag}={flipped[flag]}" for flag in chosen))
                yield outcome, label, {**config, **{flag: flipped[flag] for flag in chosen}}
