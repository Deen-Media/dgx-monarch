"""What the sweep changes in a template's own graph so a leg can be scored.

A one-step probe shows how the model was split only with a sampler that lets one
model call through, and a compare reads frames, not an encoded video. Both are
read here over every shipped template, converted as the sweep converts it. CPU
only: no driver, no ComfyUI import.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import convert, run  # noqa: E402

TEMPLATES = [*sorted((REPO / "example_workflows").glob("*.json")),
             *sorted((REPO / "tests/fixtures/workflows/generated").glob("*.json"))]
CELL = {"unets": {}, "loras": [], "levers": {}, "attention": "TORCH_FLASH", "mode": "cluster",
        "gpus_per_host": 0, "batch_toggled": False, "batch_node": "", "batch": 1}


@pytest.fixture(scope="module")
def graphs() -> dict[str, dict]:
    names = convert.repo_widget_names()
    return {path.stem: convert.convert(json.loads(path.read_text(encoding="utf-8")), names)
            for path in TEMPLATES}


def _classes(graph: dict) -> list[str]:
    return [node["class_type"] for node in graph.values()]


def _patched(graph: dict, steps: int | None = None) -> dict:
    return run.patch_graph(graph, {**CELL, "loras": [
        {"node": node_id, "name": node["inputs"].get("lora_name", ""), "strength": 1.0}
        for node_id, node in graph.items() if node["class_type"] == "DGXMonarchLoraLoader"]},
        "uly2", "off", 0, "sweep_x", steps)


def test_every_template_leaves_a_frame_the_compare_can_read(graphs):
    # frames_for reads PNG files. The templates that save only a video rendered
    # and then scored nothing, on every cell.
    videos = {name for name, graph in graphs.items() if "SaveImage" not in _classes(graph)}
    assert videos, "no template saves only a video any more: the rewrite has no case left"
    for name, graph in graphs.items():
        patched = _patched(graph)
        saves = [node for node in patched.values() if node["class_type"] == "SaveImage"]
        assert saves, name
        assert all(node["inputs"]["filename_prefix"].startswith("sweep_x") for node in saves), name
        if name in videos:
            assert "SaveVideo" not in _classes(patched), name
            makers = [node["inputs"]["images"] for node in graph.values()
                      if node["class_type"] == "CreateVideo"]
            assert [node["inputs"]["images"] for node in saves] == makers, name
        else:
            assert _classes(patched) == _classes(graph), name


def test_a_video_whose_frames_cannot_be_found_is_its_templates_rejection():
    graph = {"1": {"class_type": "LoadVideo", "inputs": {"file": "a.mp4"}},
             "2": {"class_type": "SaveVideo", "inputs": {"video": ["1", 0], "filename_prefix": "v"}}}
    with pytest.raises(run.GraphRejected, match=r"node 2 \(SaveVideo\).*LoadVideo") as raised:
        _patched(graph)
    assert run.rejection_scope(str(raised.value)) == "template"


def test_no_one_step_probe_samples_with_a_sampler_that_hides_the_model(graphs):
    # One step of these returns the scaled starting noise whatever the model
    # answered, so two legs agree however the model was split.
    blind = {name for name, graph in graphs.items() if convert.blind_samplers(graph)}
    assert blind, "no template samples with one of them any more"
    for name, graph in graphs.items():
        if not convert.probe_support(graph)[0]:
            continue
        probe = _patched(graph, steps=1)
        assert convert.blind_samplers(probe) == [], name
        named = [node["inputs"]["sampler_name"] for node in probe.values() if "sampler_name" in node["inputs"]]
        if name in blind:
            assert convert.PROBE_SAMPLER in named, name
        else:
            assert named == [node["inputs"]["sampler_name"] for node in graph.values()
                             if "sampler_name" in node["inputs"]], name
        # Only the probe leg is changed: the full renders keep the template's sampler.
        assert convert.blind_samplers(_patched(graph)) == convert.blind_samplers(graph), name


def test_a_longer_probe_keeps_the_templates_sampler():
    graph = {"1": {"class_type": "DGXMonarchKSampler", "inputs": {"steps": 20, "sampler_name": "uni_pc"}}}
    two, one = copy.deepcopy(graph), copy.deepcopy(graph)
    convert.set_probe_steps(two, 2)
    convert.set_probe_steps(one, 1)
    assert two["1"]["inputs"] == {"steps": 2, "sampler_name": "uni_pc"}
    assert one["1"]["inputs"] == {"steps": 1, "sampler_name": convert.PROBE_SAMPLER}


@pytest.mark.parametrize("kind", ["COLOR", "CURVE", "RANGE"])
def test_a_widget_the_frontend_draws_in_one_slot_keeps_its_place(kind):
    # Read as a socket, it left every later widget its neighbour's value.
    inputs = {"required": {"image": ["IMAGE", {}], "tint": [kind, {"default": "#ffffff"}],
                           "strength": ["FLOAT", {"default": 1.0}]}}
    names = convert.object_info_widget_names(inputs)
    assert names == ["tint", "strength"]
    ui = {"links": [], "nodes": [{"id": 1, "type": "Tint", "widgets_values": ["#102030", 0.4]}]}
    assert convert.convert(ui, lambda _class: names)["1"]["inputs"] == {"tint": "#102030", "strength": 0.4}
