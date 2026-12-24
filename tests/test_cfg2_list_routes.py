"""auto's route for lists of prompts that cfg2 cannot run, from the sampler's tag to the row.

tests/test_cfg2_list_routes_comfy.py holds the driver's answer to the Worker's on ComfyUI's
own models. Here the sampler node's tag, the checkpoint's header and auto's table meet: the
route a user gets, and the reason in words.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

import test_cfg_pair_kind as files
from dgx_monarch import family_select, latent_scale, topology_cfg_evidence
from dgx_monarch.adapters import stream_rows
from dgx_monarch.nodes import called_rows, common, render_preflight
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.topology_cfg_evidence import nvfp4_scales_each_call

LAYER = "blocks.0.attn.to_q"
files_nvfp4 = files.LAYOUTS["nvfp4"]
# An NVFP4 file whose layer holds its activation scale takes none from the call.
NVFP4_STATIC = {**files_nvfp4, f"{LAYER}.input_scale": ("F32", [1])}
# The cfg2 rows of auto that take a block-scaled file, by family and pixels a side.
ROWS = [("krea2", 1280), ("qwen_image", 1280), ("chroma", 1024), ("chroma", 1216), ("boogu", 1024)]
PADS = {"krea2", "qwen_image", "chroma"}
REASON = "cannot be shown to run this list of prompts at every step"


@pytest.fixture
def layouts(monkeypatch):
    monkeypatch.setitem(files.LAYOUTS, "nvfp4_static", NVFP4_STATIC)
    monkeypatch.setitem(files.LAYOUTS, "mixed_static", {
        **NVFP4_STATIC, **{name.replace("to_q", "to_k"): spec for name, spec in files_nvfp4.items()}})
    monkeypatch.setitem(files.LAYOUTS, "nvfp4_pre_quant", {
        name.replace("input_scale", "pre_quant_scale"): spec for name, spec in NVFP4_STATIC.items()})


def _entries(*rows, masked=False, **extras):
    return [[torch.ones(1, count, 4), {**extras, **({"attention_mask": torch.ones(1, count)} if masked else {})}]
            for count in rows]


def _model(monkeypatch, tmp_path, family, layout, world):
    path = files._checkpoint(tmp_path / f"{layout}.safetensors", layout)
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda _kind, _name: path
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(latent_scale, "comfy_spatial_downscale", lambda _path: 8)
    return ModelSpec(
        mesh=MeshSpec(handle=SimpleNamespace(world=world), topology_preset="auto", attention="TORCH_FLASH",
                      sync_ulysses=True, worker_args={family_select.WORKER_ARG_KEY: family}),
        unet_name="model.safetensors", options={})


def _latent(px, positive, negative, batch=1, cfg=4.0):
    return render_preflight.sampler_latent(
        {"samples": torch.zeros(batch, 16, px // 8, px // 8)}, "euler", cfg_value=cfg,
        calls={"positive": positive, "negative": negative})


def _route(monkeypatch, tmp_path, family, px, layout, positive, negative, world=2, batch=1, cfg=4.0):
    model = _model(monkeypatch, tmp_path, family, layout, world)
    latent = _latent(px, positive, negative, batch, cfg)
    topo, sage, reason = common._resolve_topology_for_latent(model, latent, cfg, world)
    return topo.describe(), sage, reason


@pytest.mark.parametrize(("family", "px"), ROWS)
def test_auto_takes_ulysses_for_a_list_cfg2_may_refuse_and_keeps_cfg2_for_the_others(
        monkeypatch, tmp_path, layouts, family, px):
    masked = family == "boogu"
    for layout, nvfp4 in (("mxfp8", False), ("nvfp4_static", False), ("nvfp4", True), ("mixed_static", True)):
        for negative, refused in (((24,), nvfp4 or family in PADS), ((40,), nvfp4 or family in PADS),
                                  ((40, 32), nvfp4 or family == "chroma"), ((40, 24), False),
                                  ((32,), not nvfp4 and family in PADS)):
            route, sage, reason = _route(monkeypatch, tmp_path, family, px, layout, _entries(40, 24, masked=masked),
                                   _entries(*negative, masked=masked))
            case = (layout, negative, reason)
            assert route == ("uly2" if refused else "cfg2"), case
            assert (REASON in reason) is refused and not sage, case


@pytest.mark.parametrize("layout", ["fp8_scaled", "mxfp8"])
@pytest.mark.parametrize(("family", "px"), [("krea2", 1280), ("chroma", 1216)])
def test_a_list_that_leaves_cfg2_does_not_turn_sage_on(monkeypatch, tmp_path, family, px, layout):
    """The cfg2 row runs the kernel of the Init node and gives one GPU's picture. SAGE gives
    another, and refuses without its package, so the way out of cfg2 must not switch to it."""
    def route(positive, negative, px=px, **kwargs):
        return _route(monkeypatch, tmp_path, family, px, layout, positive, negative, **kwargs)

    two = _entries(40, 24)
    assert route(_entries(40), _entries(24))[:2] == ("cfg2", False)
    topology, sage, reason = route(two, _entries(24))
    assert (topology, common.resolve_sample_attention("TORCH_FLASH", sage)) == ("uly2", "TORCH_FLASH")
    assert "SAGE stays off" in reason
    assert route(two, _entries(24), world=4, batch=2)[1] is False
    # No list decides these: cfg2 has nothing to split at CFG 1, and no row at this size.
    for kept in (route(two, _entries(24), cfg=1.0), route(two, _entries(24), px=1600)):
        assert kept[:2] == ("uly2", True) and "SAGE stays off" not in kept[2]


def test_a_plain_pair_on_a_kroma_file_keeps_sage(monkeypatch, tmp_path):
    """No cfg2 row takes a Kroma file, so its FP8 pairs run on Ulysses, with SAGE at this size.
    Only what cfg2 may refuse turns SAGE off: a list, or on four Sparks a ControlNet."""
    monkeypatch.setattr(topology_cfg_evidence, "sniffed_checkpoint_variant", lambda _path, _family: "kroma")

    def sage(*positive, world=2, **extras):
        return _route(monkeypatch, tmp_path, "krea2", 1280, "fp8_scaled", _entries(*positive, **extras),
                      _entries(24, **extras), world)[:2]

    control = object()
    assert sage(40) == sage(40, control=control) == ("uly2", True)
    assert sage(40, world=4) == ("uly2+ring2", True)
    assert sage(40, 24) == ("uly2", False)
    assert sage(40, world=4, control=control) == ("uly2+ring2", False)


def _parts(*parts, masked=False):
    """One entry for each (rows, start, end)."""
    return [entry for rows, start, end in parts
            for entry in _entries(rows, masked=masked, start_percent=start, end_percent=end)]


@pytest.mark.parametrize("layout", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize(("family", "px"), ROWS)
def test_timestep_ranges_count_on_either_side(monkeypatch, tmp_path, family, px, layout):
    """Two texts in turn meet at the end of the first range: a step that falls on it runs both,
    and the pad then makes one call of three. A Boogu file without NVFP4 layers runs that step
    as ComfyUI's own calls. With a gap between the ranges no step holds both."""
    masked = family == "boogu"
    one, whole = _entries(40, masked=masked), _entries(40, 24, masked=masked)
    meets = "cfg2" if masked and layout == "mxfp8" else "uly2"
    in_turn, apart = (_parts((24, 0.0, end), (40, 0.5, 1.0), masked=masked) for end in (0.5, 0.4))
    late = _parts((40, 0.0, 1.0), (24, 0.5, 1.0), masked=masked)
    for positive, negative, route in ((one, in_turn, meets), (in_turn, one, meets), (one, apart, "cfg2"),
                                      (apart, one, "cfg2"), (late, one, meets), (one, late, meets),
                                      (late, late, "cfg2"), (whole, whole, "cfg2")):
        assert _route(monkeypatch, tmp_path, family, px, layout, positive, negative)[0] == route


@pytest.mark.parametrize("held", ["hooks", "control"])
def test_a_hook_or_controlnet_on_the_prompt_alone_takes_ulysses(monkeypatch, tmp_path, held):
    one = {held: object()}
    for on_the_negative, route in (({}, "uly2"), ({held: object()}, "uly2"), (one, "cfg2")):
        assert _route(monkeypatch, tmp_path, "krea2", 1280, "mxfp8", _entries(40, **one),
                      _entries(40, **on_the_negative))[0] == route


@pytest.mark.parametrize("layout", ["nvfp4", "mxfp8"])
def test_four_sparks_leave_the_cfg_row_too(monkeypatch, tmp_path, layout):
    def route(positive, negative):
        return _route(monkeypatch, tmp_path, "krea2", 1280, layout, positive, negative, 4, 2)

    kept, left = route(_entries(40, 24), _entries(40, 24)), route(_entries(40, 24), _entries(24))
    assert "cfg2" in kept[0] and "cfg2" not in left[0] and REASON in left[2]
    # The Worker copies each side's ControlNet to split the batch, and ComfyUI joins no two.
    control = {"control": object()}
    assert "cfg2" in route(_entries(40), _entries(24))[0]
    assert "cfg2" not in route(_entries(40, **control), _entries(40, **control))[0]


def test_only_a_layer_without_a_scale_of_its_own_takes_one_from_each_call(tmp_path, layouts):
    assert {layout: nvfp4_scales_each_call(files._checkpoint(tmp_path / f"{layout}.safetensors", layout))
            for layout in ("nvfp4", "nvfp4_static", "nvfp4_pre_quant", "mixed_static", "mxfp8", "fp8_scaled",
                           "bf16")} == {
        "nvfp4": True, "nvfp4_static": False, "nvfp4_pre_quant": False, "mixed_static": True, "mxfp8": False,
        "fp8_scaled": False, "bf16": False}
    assert nvfp4_scales_each_call(str(tmp_path / "gone.safetensors")) is False


def test_what_decides_a_list_is_no_input_of_the_model():
    """The tag of a list carries it on its first entry, whose rows still count, and a plain
    pair's tag stays as it was."""
    entries = called_rows.called_rows({"positive": _entries(77, 512), "negative": _entries(77)}, {}, 4.0)
    assert called_rows.list_plan_of(entries) is not None
    assert stream_rows.normalized_extras("flux", dict(entries[0][2])) == called_rows.extras_of(entries[0]) == {}
    for negative, cfg in ((_entries(24), 4.0), (_entries(24, 77), 1.0)):  # at CFG 1.0 no negative runs
        assert called_rows.list_plan_of(called_rows.called_rows(
            {"positive": _entries(77), "negative": negative}, {}, cfg)) is None
