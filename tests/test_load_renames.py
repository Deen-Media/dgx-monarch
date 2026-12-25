"""actor/load_renames.py: the file key of a tensor ComfyUI renames as it loads a checkpoint.

A LoRA names the model's key; a bake that restores from the file needs the
file's. The inverse is taken from the model config's own
``process_unet_state_dict``, run over the header's names. The first tests use a
stand-in config; the last two run ComfyUI's real configs (skipped where
ComfyUI is not importable): FLUX's ``_norm.scale`` rule, the one the
2026-11-11 uly2+fsdp crash met, and every registered config, none of which may
raise through ``load_time_renames``.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from dgx_monarch.actor.load_renames import load_time_renames, renamed_file_key
from module_location_helpers import from_checkout


def _flux_rule(state_dict):
    return {(k[:-len(".scale")] + ".weight" if k.endswith("_norm.scale") else k): v
            for k, v in state_dict.items()}


def _model(process=_flux_rule):
    return SimpleNamespace(model_config=SimpleNamespace(process_unet_state_dict=process))


@pytest.mark.parametrize("namespace", ["", "diffusion_model.", "model.diffusion_model."])
def test_a_renamed_tensor_maps_back_to_its_file_key(namespace):
    header = {f"{namespace}double_blocks.0.img_attn.norm.query_norm.scale": object(),
              f"{namespace}double_blocks.0.img_attn.qkv.weight": object()}
    renames = load_time_renames(_model(), header)
    assert renames["double_blocks.0.img_attn.norm.query_norm.weight"] == (
        f"{namespace}double_blocks.0.img_attn.norm.query_norm.scale")
    # Only renamed tensors appear; the patcher's key finds it with or without its prefix.
    assert "double_blocks.0.img_attn.qkv.weight" not in renames
    for key in ("diffusion_model.double_blocks.0.img_attn.norm.query_norm.weight",
                "double_blocks.0.img_attn.norm.query_norm.weight"):
        assert renamed_file_key(renames, key) == f"{namespace}double_blocks.0.img_attn.norm.query_norm.scale"
    assert renamed_file_key(renames, "diffusion_model.double_blocks.0.img_attn.qkv.weight") is None


def _comfy_like_prefix(state_dict):
    """comfy.model_detection.unet_prefix_from_state_dict's rule for these names."""
    counts = {c: sum(k.startswith(c) for k in state_dict) for c in ("model.diffusion_model.", "model.model.", "net.")}
    top = max(counts, key=counts.get)
    return top if counts[top] > 5 else "model."


def test_a_tensor_held_under_two_prefixes_binds_the_one_comfys_load_read():
    """ComfyUI loads one namespace; a decoy under another must never be the bound file tensor."""
    bare = {f"blocks.{i}.weight": object() for i in range(6)}
    decoy = {"diffusion_model.blocks.0.q_norm.scale": object()}
    header = {**decoy, "blocks.0.q_norm.scale": object(), **bare}
    renames = load_time_renames(_model(), header, detect=_comfy_like_prefix)
    # No name starts with "model.", so ComfyUI loads every name as it is: the bare scale is the tensor.
    assert renamed_file_key(renames, "diffusion_model.blocks.0.q_norm.weight") == "blocks.0.q_norm.scale"
    prefixed = {f"model.diffusion_model.{k}": v for k, v in header.items()}
    renames = load_time_renames(_model(), {**prefixed, "blocks.0.q_norm.scale": object()}, detect=_comfy_like_prefix)
    assert renamed_file_key(renames, "diffusion_model.blocks.0.q_norm.weight") == (
        "model.diffusion_model.blocks.0.q_norm.scale")


def test_a_detection_that_cannot_answer_reads_every_namespace_as_before():
    header = {"diffusion_model.a_norm.scale": object()}

    def broken(_names):
        raise KeyError("no")

    renames = load_time_renames(_model(), header, detect=broken)
    assert renamed_file_key(renames, "diffusion_model.a_norm.weight") == "diffusion_model.a_norm.scale"


def test_no_config_no_function_or_a_function_that_reads_tensors_yields_nothing():
    header = {"a_norm.scale": object()}
    assert load_time_renames(SimpleNamespace(), header) == {}
    assert load_time_renames(SimpleNamespace(model_config=SimpleNamespace()), header) == {}
    assert load_time_renames(_model(lambda sd: {k: v * 2.5 for k, v in sd.items()}), header) == {}
    assert load_time_renames(_model(lambda sd: None), header) == {}


def test_a_value_that_is_not_a_header_name_is_dropped():
    """A config that builds new tensors (not a rename) names nothing in the file."""
    header = {"a.weight": object(), "b.weight": object()}
    merged = _model(lambda sd: {"ab.weight": sd["a.weight"] + sd["b.weight"], "a.weight": sd["a.weight"]})
    assert load_time_renames(merged, header) == {}


def _strip_and_split(state_dict):
    """PixelDiT's kind of config: strips ``net.``, reads a shape, and splits one weight in two."""
    width = state_dict["net.embed.weight"].shape[0]
    out = {}
    for key, value in state_dict.items():
        key = key[len("net."):]
        if key.endswith(".mod.weight"):
            half = value.shape[0] // (2 * width) * width
            out[key.replace(".mod.", ".mod_a.")] = value[:half].contiguous()
            out[key.replace(".mod.", ".mod_b.")] = value.view(2, -1)[1].reshape(half, -1)
        else:
            out[key] = value
    return out


def test_a_config_that_also_builds_weights_still_maps_the_keys_it_only_moves():
    """A weight built from part of a tensor has no file key; a moved one keeps its own."""
    header = {"net.embed.weight": SimpleNamespace(shape=(4, 3)),
              "net.blocks.0.attn.weight": SimpleNamespace(shape=(4, 4)),
              "net.blocks.0.mod.weight": SimpleNamespace(shape=(16, 4))}
    renames = load_time_renames(_model(_strip_and_split), header)
    assert renames == {"embed.weight": "net.embed.weight",
                       "blocks.0.attn.weight": "net.blocks.0.attn.weight"}
    # Without the header's shapes the config's arithmetic fails: no rename is known.
    assert load_time_renames(_model(_strip_and_split), list(header)) == {}


def test_the_models_own_config_is_not_changed_by_the_lookup():
    """A config that keeps state as it runs (ComfyUI's SAM3 stashes keys) runs on a copy."""
    class Stashing:
        def process_unet_state_dict(self, state_dict):
            self.stash = dict(state_dict)
            return {key.replace(".scale", ".weight"): value for key, value in state_dict.items()}

    config = Stashing()
    renames = load_time_renames(SimpleNamespace(model_config=config), {"a_norm.scale": object()})
    assert renames == {"a_norm.weight": "a_norm.scale"}
    assert not hasattr(config, "stash")


@pytest.fixture(scope="module")
def supported_models():
    """ComfyUI's real model configs with --cpu, restored afterwards."""
    def is_comfy(name):
        return name == "folder_paths" or name == "comfy" or name.startswith(("comfy.", "comfy_"))

    configured = comfy_dir_configured()
    comfy_path = optional_comfy_dir()
    comfy_dir = str(comfy_path) if comfy_path is not None else None
    preserved = {name: module for name, module in sys.modules.items() if is_comfy(name)}
    for name in preserved:
        sys.modules.pop(name, None)
    path_before, argv_before = list(sys.path), sys.argv
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        sys.argv = ["pytest-load-renames", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_path):
                pytest.skip("no ComfyUI on sys.path")
            import comfy.options as options
            options.enable_args_parsing()
            import comfy.supported_models as module
        finally:
            sys.argv = argv_before
        yield module
    finally:
        gone = [name for name, module in list(sys.modules.items())
                if is_comfy(name) or (comfy_dir is not None and from_checkout(module, comfy_dir))]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        sys.path[:] = path_before


def _config(cls):
    try:
        return cls({})
    except Exception:
        return cls.__new__(cls)


def test_comfyuis_flux_configs_map_a_norm_weight_to_its_scale(supported_models):
    """The crash's own key, through ComfyUI's own rename, for FLUX and FLUX.2."""
    file_key = "double_blocks.0.img_attn.norm.query_norm.scale"
    header = {file_key: object(), "double_blocks.0.img_attn.qkv.weight": object(),
              "single_blocks.8.norm.key_norm.scale": object()}
    for name in ("Flux", "Flux2"):
        model = SimpleNamespace(model_config=_config(getattr(supported_models, name)))
        renames = load_time_renames(model, header)
        assert renamed_file_key(
            renames, "diffusion_model.double_blocks.0.img_attn.norm.query_norm.weight") == file_key, name
        assert renamed_file_key(
            renames, "diffusion_model.single_blocks.8.norm.key_norm.weight") == "single_blocks.8.norm.key_norm.scale"
        assert renamed_file_key(renames, "diffusion_model.double_blocks.0.img_attn.qkv.weight") is None


def test_comfyuis_own_prefix_detection_picks_the_tensor_its_load_reads(supported_models):
    """Through ComfyUI's unet_prefix_from_state_dict: a decoy under another prefix is never bound."""
    from comfy.model_detection import unet_prefix_from_state_dict

    model = SimpleNamespace(model_config=_config(supported_models.Flux))
    plain = {f"double_blocks.{i}.img_attn.qkv.weight": object() for i in range(6)}
    header = {"diffusion_model.double_blocks.0.img_attn.norm.query_norm.scale": object(),
              "double_blocks.0.img_attn.norm.query_norm.scale": object(), **plain}
    assert unet_prefix_from_state_dict(dict.fromkeys(header)) == "model."  # and no name has it
    renames = load_time_renames(model, header)
    assert renamed_file_key(renames, "diffusion_model.double_blocks.0.img_attn.norm.query_norm.weight") == (
        "double_blocks.0.img_attn.norm.query_norm.scale")


def test_comfyuis_pixeldit_config_maps_moved_keys_and_leaves_split_ones_out(supported_models):
    """PixelDiT strips ``net.`` and splits each pixel block's modulation weight in two.

    The split reads tensor shapes, which used to lose the whole map; a LoRA on
    any key of such a file then met the refusal for a tensor the file does hold.
    """
    if not hasattr(supported_models, "PixelDiTT2I"):
        pytest.skip("this ComfyUI has no PixelDiT config")
    pixel_dim, p2, width = 16, 4, 64
    header = {"net.pixel_embedder.proj.weight": SimpleNamespace(shape=(pixel_dim, 3)),
              "net.blocks.0.attn.qkv.weight": SimpleNamespace(shape=(3 * width, width)),
              "net.pixel_blocks.0.adaLN_modulation.0.weight": SimpleNamespace(
                  shape=(6 * p2 * pixel_dim, width)),
              "net.pixel_blocks.0.adaLN_modulation.0.bias": SimpleNamespace(shape=(6 * p2 * pixel_dim,)),
              "net_ema.blocks.0.attn.qkv.weight": SimpleNamespace(shape=(3 * width, width))}
    model = SimpleNamespace(model_config=_config(supported_models.PixelDiTT2I))
    renames = load_time_renames(model, header)
    assert renames == {"pixel_embedder.proj.weight": "net.pixel_embedder.proj.weight",
                       "blocks.0.attn.qkv.weight": "net.blocks.0.attn.qkv.weight"}
    for built in ("pixel_blocks.0.adaLN_modulation_msa.weight", "pixel_blocks.0.adaLN_modulation_mlp.bias"):
        assert renamed_file_key(renames, "diffusion_model." + built) is None


def test_no_registered_config_raises_and_every_rename_names_a_header_key(supported_models):
    header = {name: object() for name in (
        "double_blocks.0.img_attn.norm.query_norm.scale", "blocks.0.norm.scale", "a.b.scale",
        "double_blocks.0.img_attn_qkv.weight", "single_blocks.0.modulation.linear.weight",
        "txt_in.t_embedder.mlp.0.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight")}
    renaming = []
    for cls in supported_models.models:
        renames = load_time_renames(SimpleNamespace(model_config=_config(cls)), header)
        assert all(value in header for value in renames.values()), cls.__name__
        if renames:
            renaming.append(cls.__name__)
    assert "Flux2" in renaming and "Flux" in renaming, renaming


def test_the_map_is_the_same_in_every_process_for_two_names_renamed_onto_one():
    """Python salts str hashing per process, so a map built by walking a set can pick
    another file key on each rank when two file names load onto one model key. The map
    walks the header in file order, so the last one wins in every process, as it does in
    the dict ComfyUI builds."""
    import subprocess

    code = (
        "from types import SimpleNamespace\n"
        "from dgx_monarch.actor.load_renames import load_time_renames\n"
        "def rule(sd):\n"
        "    return {(k.rsplit('.', 1)[0] + '.weight' if k.endswith(('.scale', '.alt')) else k): v\n"
        "            for k, v in sd.items()}\n"
        "header = {f'b.{i}.norm.{s}': None for i in range(8) for s in ('scale', 'alt')}\n"
        "model = SimpleNamespace(model_config=SimpleNamespace(process_unet_state_dict=rule))\n"
        "print(sorted(load_time_renames(model, header).items()))\n")
    outs = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": str(seed)},
                           capture_output=True, text=True, check=True).stdout for seed in range(4)}
    assert len(outs) == 1, outs
    assert outs.pop().count(".alt'") == 8
