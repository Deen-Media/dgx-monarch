"""Model Sampling Discrete (DGX Monarch): the wire, the node, the CogVideoX refusal and the template guard.

The comfy half (tests/test_discrete_sampling_comfy.py) holds the widgets and
the Worker's clone to ComfyUI's own node, and samples a model whose right
answer is known. This half needs no ComfyUI.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.graph_advisor import SWAPS
from dgx_monarch.mesh_residency import assert_request_artifact_binding, request_combo_key
from dgx_monarch.mesh_safety import ArtifactBindingError
from dgx_monarch.model_sampling import (
    DISCRETE_SAMPLINGS,
    ModelSamplingSpec,
    freeze_model_sampling,
    normalize_model_sampling,
    sampling_kind,
)
from dgx_monarch.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, cogvideo_sampling, model_patch_preflight
from dgx_monarch.nodes import fleet as fleet_mod
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.model_sampling import DGXMonarchModelSamplingDiscrete
from dgx_monarch.refusal import RefusalClass, parse_refusal_tag
from test_docs_status_sync import _SUPPORT_ROW_CONTRACT
from test_example_workflows import EVERY_TEMPLATE, TEMPLATE_DIR, TEMPLATE_FOR_ROW

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.sweep import convert, matrix

WIRE = {"kind": "discrete", "sampling": "v_prediction", "zsnr": True}
NODE = "DGXMonarchModelSamplingDiscrete"
CKPT = "CogVideoX_1_5_5b_T2V_bf16.safetensors"


def _model(**kwargs) -> ModelSpec:
    mesh = MeshSpec(handle=SimpleNamespace(world=2), topology_preset="uly2",
                    attention="TORCH_FLASH", sync_ulysses=True)
    return ModelSpec(mesh=mesh, unet_name=CKPT, **kwargs)


# --- the wire ---------------------------------------------------------------


def test_the_discrete_wire_round_trips():
    normalized = normalize_model_sampling(WIRE)
    assert normalized == WIRE and normalized is not WIRE
    spec = freeze_model_sampling(WIRE)
    assert spec == ModelSamplingSpec(kind="discrete", sampling="v_prediction", zsnr=True)
    assert normalize_model_sampling(spec) == WIRE
    assert sampling_kind(spec) == sampling_kind(WIRE) == "discrete"


@pytest.mark.parametrize("value", [
    {"kind": "discrete", "sampling": "v_prediction"},
    {"kind": "discrete", "zsnr": True},
    {**WIRE, "shift": 1.0},
    {**WIRE, "sampling": "velocity"},
    {**WIRE, "sampling": ["v_prediction"]},
    {**WIRE, "zsnr": 1},
    {**WIRE, "zsnr": "true"},
    {"kind": "sd3", "shift": 3.0, "zsnr": True},
    ModelSamplingSpec(kind="discrete"),
    ModelSamplingSpec(kind="discrete", shift=3.0, sampling="eps", zsnr=False),
    ModelSamplingSpec(kind="discrete", shift_audio=3.0, sampling="eps", zsnr=False),
    ModelSamplingSpec(kind="sd3", shift=3.0, zsnr=True),
    ModelSamplingSpec(kind="minimax_h3", shift=1.0, shift_audio=1.0, sampling="eps"),
])
def test_the_wire_refuses_malformed_values(value):
    with pytest.raises(ValueError, match="model_sampling"):
        normalize_model_sampling(value)


# --- the node ---------------------------------------------------------------


def test_the_node_is_registered_and_the_advisor_offers_it():
    assert NODE_CLASS_MAPPINGS[NODE] is DGXMonarchModelSamplingDiscrete
    assert NODE_DISPLAY_NAME_MAPPINGS[NODE] == "Model Sampling Discrete (DGX Monarch)"
    assert SWAPS["ModelSamplingDiscrete"] == NODE
    assert "#160" in DGXMonarchModelSamplingDiscrete.DESCRIPTION


def test_the_node_puts_its_widgets_on_the_model_request():
    model = _model()
    patched, = DGXMonarchModelSamplingDiscrete().patch(model, "v_prediction", True)
    assert model.model_sampling is None
    assert patched.request_dict()["model_sampling"] == WIRE
    # A later sampling node replaces an earlier one, as stock's do.
    again, = DGXMonarchModelSamplingDiscrete().patch(patched, "eps", False)
    assert again.request_dict()["model_sampling"] == {"kind": "discrete", "sampling": "eps", "zsnr": False}


# --- the driver refusal -----------------------------------------------------


ORDINARY, OWN_START = object(), object()


@pytest.fixture
def facts(monkeypatch):
    """Answer the header sniff and the question about ComfyUI's class."""
    box = {"family": "cogvideo", "raw": True}

    def raw():
        if isinstance(box["raw"], Exception):
            raise box["raw"]
        return box["raw"]

    monkeypatch.setattr(model_patch_preflight, "_sniffed_checkpoint",
                        lambda _name, _override: box["family"] and (box["family"], "bf16"))
    monkeypatch.setattr(cogvideo_sampling, "_comfy_hands_cogvideo_raw_latents", raw)
    monkeypatch.setattr(cogvideo_sampling, "_starts_from_scaled_noise",
                        lambda sampler: sampler is not OWN_START)
    return box


@pytest.mark.parametrize("sampler", [None, ORDINARY])
@pytest.mark.parametrize("sampling", [
    None, {"kind": "sd3", "shift": 3.0}, *({**WIRE, "sampling": name} for name in DISCRETE_SAMPLINGS
                                           if name != "v_prediction"), {**WIRE, "sampling": "eps", "zsnr": False}])
def test_cogvideo_under_an_ordinary_sampler_refuses_with_the_node_named(facts, sampler, sampling):
    model = _model() if sampling is None else _model().with_model_sampling(sampling)
    with pytest.raises(UnsupportedModelError) as caught:
        cogvideo_sampling.preflight_unit_input(model, sampler)
    message = str(caught.value)
    tag = parse_refusal_tag(message)
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
    assert "#160" in message and CKPT in message
    assert "Model Sampling Discrete (DGX Monarch)" in message and "zsnr on" in message


def test_the_negative_model_is_checked_too(facts):
    model, = DGXMonarchModelSamplingDiscrete().patch(_model(), "v_prediction", True)
    uncond = {"unet_name": "negative.safetensors"}
    with pytest.raises(UnsupportedModelError, match=r"negative\.safetensors"):
        cogvideo_sampling.preflight_unit_input(model, None, uncond)
    cogvideo_sampling.preflight_unit_input(model, None, {**uncond, "model_sampling": WIRE})


def test_the_node_or_a_sampler_of_its_own_passes(facts):
    model, = DGXMonarchModelSamplingDiscrete().patch(_model(), "v_prediction", True)
    cogvideo_sampling.preflight_unit_input(model)
    cogvideo_sampling.preflight_unit_input(_model(), OWN_START)


@pytest.mark.parametrize("zsnr", [True, False])
def test_zsnr_off_passes_with_a_warning(facts, caplog, zsnr):
    model, = DGXMonarchModelSamplingDiscrete().patch(_model(), "v_prediction", zsnr)
    with caplog.at_level("WARNING", logger=cogvideo_sampling.log.name):
        cogvideo_sampling.preflight_unit_input(model)
    assert (CKPT in caplog.text and "zsnr off" in caplog.text) is not zsnr
    caplog.clear()
    facts["family"] = "wan"
    cogvideo_sampling.preflight_unit_input(model)
    assert not caplog.text


@pytest.mark.parametrize("change", [
    {"family": "wan"}, {"family": None}, {"raw": False}, {"raw": ImportError("no such class")}])
def test_other_families_a_corrected_comfyui_and_unread_facts_pass(facts, change):
    facts.update(change)
    cogvideo_sampling.preflight_unit_input(_model())


def test_every_render_and_fleet_reach_the_check(facts, monkeypatch):
    with pytest.raises(UnsupportedModelError, match="#160"):
        model_patch_preflight.preflight_model_patches(_model(), None, {"sampler_object": ORDINARY})
    for name in ("preflight_shift_node", "preflight_lora_quant"):
        monkeypatch.setattr(model_patch_preflight, name, lambda *_a: None)
    with pytest.raises(UnsupportedModelError, match="#160"):
        fleet_mod.DGXMonarchFleetKSampler().fleet(
            [_model()], [None], ["NEG"], [{"samples": None}], ["a"], [1], [1], [1.0], ["euler"], ["simple"])


def test_the_first_use_check_and_fleet_bind_the_node_and_its_settings():
    """The proof's ledger key leaves render-time sampling out by design; its binding does not."""
    plain, model = _model(), DGXMonarchModelSamplingDiscrete().patch(_model(), "v_prediction", True)[0]
    other, = DGXMonarchModelSamplingDiscrete().patch(_model(), "v_prediction", False)
    binding = {"combo_key": request_combo_key(model.request_dict()), "model_request": model.request_dict(),
               "uncond_model_request": None, "artifact_sets": []}
    assert assert_request_artifact_binding(
        {"model": model.request_dict(), "_dgxm_artifact_binding": binding}, [])
    for changed in (plain, other):
        assert request_combo_key(changed.request_dict()) == binding["combo_key"]
        with pytest.raises(ArtifactBindingError, match="full model request changed"):
            assert_request_artifact_binding(
                {"model": changed.request_dict(), "_dgxm_artifact_binding": binding}, [])


def test_a_lora_loader_after_the_node_keeps_it():
    model, = DGXMonarchModelSamplingDiscrete().patch(_model(), "v_prediction", True)
    assert model.with_lora("style.safetensors", 0.5).request_dict()["model_sampling"] == WIRE


@pytest.mark.parametrize("name", ["dgx-monarch-cogvideox-t2v.json", "dgx-monarch-cogvideox-i2v.json"])
def test_the_sweep_converter_keeps_the_node_and_its_settings(name):
    graph = convert.convert(_load(TEMPLATE_DIR / name), convert.repo_widget_names())
    node_id, node = next((key, node) for key, node in graph.items() if node["class_type"] == NODE)
    assert {key: node["inputs"][key] for key in ("sampling", "zsnr")} == {"sampling": "v_prediction", "zsnr": True}
    assert node_id in matrix.render_model_chain(graph)


# --- the shipped templates --------------------------------------------------


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoints(doc: dict) -> set[str]:
    return {node["widgets_values"][0] for node in doc["nodes"] if node["type"] == "DGXMonarchUNETLoader"}


def _cogvideo_checkpoints() -> set[str]:
    """What the templates behind the CogVideoX rows of docs/MODELS.md load."""
    return {name for (_section, row), (family, _status) in _SUPPORT_ROW_CONTRACT.items()
            if family == "cogvideo" and TEMPLATE_FOR_ROW.get(row)
            for name in _checkpoints(_load(TEMPLATE_DIR / TEMPLATE_FOR_ROW[row]))}


def _unfit_model_edges(doc: dict, checkpoints: set[str]) -> list[str]:
    """Each consumer that a listed checkpoint reaches without v_prediction and zsnr."""
    nodes = {node["id"]: node for node in doc["nodes"]}
    found = []
    queue = [node["id"] for node in doc["nodes"]
             if node["type"] == "DGXMonarchUNETLoader" and node["widgets_values"][0] in checkpoints]
    seen = set(queue)
    while queue:
        source = queue.pop()
        for link in doc["links"]:
            target = nodes[link[3]]
            if link[1] != source or link[5] != "DGXM_MODEL" or link[3] in seen:
                continue
            if target["type"] == NODE and target["widgets_values"][:2] == ["v_prediction", True]:
                continue
            if any(output.get("type") == "DGXM_MODEL" for output in target.get("outputs") or []):
                seen.add(link[3])
                queue.append(link[3])
            else:
                found.append(target["type"])
    return found


def test_the_guard_reads_both_cogvideox_checkpoints():
    assert len(_cogvideo_checkpoints()) == 2


@pytest.mark.parametrize("path", EVERY_TEMPLATE, ids=lambda path: path.name)
def test_no_template_samples_cogvideo_without_the_node(path):
    doc = _load(path)
    named = {name for name in _checkpoints(doc) if "cogvideo" in name.lower()}
    assert not _unfit_model_edges(doc, _cogvideo_checkpoints() | named), (
        f"{path.name} renders noise: put Model Sampling Discrete (DGX Monarch), v_prediction with zsnr on, "
        "between the loader and the sampler")


@pytest.mark.parametrize("name", ["dgx-monarch-cogvideox-t2v.json", "dgx-monarch-cogvideox-i2v.json"])
@pytest.mark.parametrize("widgets", [["v_prediction", False], ["eps", True]])
def test_the_guard_sees_a_wrong_setting_and_a_bypass(name, widgets):
    doc = _load(TEMPLATE_DIR / name)
    node = next(node for node in doc["nodes"] if node["type"] == NODE)
    node["widgets_values"] = widgets
    assert _unfit_model_edges(doc, _cogvideo_checkpoints()) == ["DGXMonarchKSampler"]
    loader = next(node for node in doc["nodes"] if node["type"] == "DGXMonarchUNETLoader")
    for link in doc["links"]:
        if link[1] == node["id"]:
            link[1] = loader["id"]
    assert "DGXMonarchKSampler" in _unfit_model_edges(doc, _cogvideo_checkpoints())
