"""The two Ideogram 4.6 graphs hold the vendor's settings and hand each node what it needs.

The numbers are the vendor's one preset (V4_6_TURBO_12 in its reference code and model card),
which ComfyUI 0.48.0 and later carry in their own two workflows. The wiring checks name the
mistakes that render without an error: a caption encoded through the Magic Prompt LoRA, a
reference that never reaches the model because no VAE is wired, and a size set in one of three places.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.sweep import convert

ROOT = Path(__file__).resolve().parents[1]
T2I, EDIT = "dgx-monarch-ideogram46-t2i", "dgx-monarch-ideogram46-edit"


def _graph(name: str) -> dict:
    return convert.convert(json.loads((ROOT / "example_workflows" / f"{name}.json").read_text(encoding="utf-8")),
                           convert.repo_widget_names(ROOT))


def _one(graph: dict, node_class: str) -> tuple[str, dict]:
    (found,) = [(key, node["inputs"]) for key, node in graph.items() if node["class_type"] == node_class]
    return found


@pytest.mark.parametrize("name", [T2I, EDIT])
def test_the_sampler_runs_the_vendors_preset_without_cfg(name):
    graph = _graph(name)
    _, schedule = _one(graph, "Ideogram4Scheduler")
    assert {k: schedule[k] for k in ("steps", "mu", "std", "alpha")} == {
        "steps": 12, "mu": 1.25, "std": 2.25, "alpha": 0.25}
    assert _one(graph, "KSamplerSelect")[1] == {"sampler_name": "euler"}
    guider, _ = _one(graph, "DGXMonarchBasicGuider")
    assert _one(graph, "DGXMonarchSamplerCustom")[1]["guider"] == [guider, 0]
    # 4.6 is one model: no second, unconditional file as Ideogram 4 needs.
    assert not {"DGXMonarchUncondUNETLoader", "DGXMonarchDualModelGuider"} & {n["class_type"] for n in graph.values()}


@pytest.mark.parametrize("name", [T2I, EDIT])
def test_only_the_text_model_that_writes_the_caption_has_the_lora(name):
    graph = _graph(name)
    clip, loader = _one(graph, "CLIPLoader")
    writer, lora = _one(graph, "LoadLoraTextEncoder")
    assert loader["type"] == "ideogram4" and lora["clip"] == [clip, 0]
    assert lora["loras.0.strength"] == 1.0 and lora["loras.0.enabled"] is True and "loras" not in lora
    assert _one(graph, "Ideogram46MagicPrompt")[1]["clip"] == [writer, 0]
    assert _one(graph, "CLIPTextEncode")[1]["clip"] == [clip, 0]


@pytest.mark.parametrize("name", [T2I, EDIT])
def test_the_switch_sends_the_written_caption_or_the_request_itself(name):
    graph = _graph(name)
    request, held = _one(graph, "PrimitiveStringMultiline")
    magic, writer = _one(graph, "Ideogram46MagicPrompt")
    switch, branches = _one(graph, "ComfySwitchNode")
    assert held["value"].strip() and writer["prompt"] == [request, 0]
    assert branches == {"switch": True, "on_false": [request, 0], "on_true": [magic, 0]}
    assert _one(graph, "CLIPTextEncode")[1]["text"] == [switch, 0]
    assert {k: writer[k] for k in ("max_length", "temperature", "top_k", "top_p")} == {
        "max_length": 8192, "temperature": 0.7, "top_k": 20, "top_p": 0.8}


def test_two_numbers_set_the_size_of_the_latent_the_schedule_and_the_caption():
    graph = _graph(T2I)
    sizes = {key: node["inputs"]["value"] for key, node in graph.items() if node["class_type"] == "PrimitiveInt"}
    for reader in ("EmptyFlux2LatentImage", "Ideogram4Scheduler", "Ideogram46MagicPrompt"):
        inputs = _one(graph, reader)[1]
        assert {inputs["width"][0], inputs["height"][0]} == set(sizes) and inputs["width"] != inputs["height"], reader
    latent = _one(graph, "EmptyFlux2LatentImage")[1]
    width, height = sizes[latent["width"][0]], sizes[latent["height"][0]]
    assert width % 16 == height % 16 == 0 and min(width, height) >= 256 and width * height <= 4096 * 4096
    titles = {node["id"]: node.get("title") for node in
              json.loads((ROOT / "example_workflows" / f"{T2I}.json").read_text())["nodes"]}
    assert titles[int(latent["width"][0])] == "Width" and titles[int(latent["height"][0])] == "Height"


def test_the_edit_hands_the_picture_to_the_writer_the_model_and_snapback():
    graph = _graph(EDIT)
    image, _ = _one(graph, "LoadImage")
    grid, resized = _one(graph, "ResizeImageMaskNode")
    assert resized == {"input": [image, 0], "resize_type": "stretch to multiple", "resize_type.multiple": 32,
                       "scale_method": "lanczos"}
    references, given = _one(graph, "ReferenceMultiLatent")
    encoded, _ = _one(graph, "CLIPTextEncode")
    # Without the VAE the node leaves the pictures out and says nothing.
    vae, _ = _one(graph, "VAELoader")
    assert given == {"positive": [encoded, 0], "vae": [vae, 0], "images.image0": [grid, 0],
                     "resolution": "keep resolution"}
    assert _one(graph, "Ideogram46MagicPrompt")[1]["images.image1"] == [image, 0]
    assert _one(graph, "DGXMonarchBasicGuider")[1]["conditioning"] == [references, 0]
    assert _one(graph, "DGXMonarchSamplerCustom")[1]["latent_image"] == [references, 2]
    size, _ = _one(graph, "GetImageSize")
    schedule = _one(graph, "Ideogram4Scheduler")[1]
    assert (schedule["width"], schedule["height"]) == ([size, 0], [size, 1])
    snapback, kept = _one(graph, "Ideogram46Snapback")
    decoded, _ = _one(graph, "VAEDecode")
    assert kept == {"image": [decoded, 0], "reference": [image, 0], "change_threshold": 15.0, "blur": 8.0,
                    "feather": 60.0, "shade_match": True}
    assert _one(graph, "SaveImage")[1]["images"] == [snapback, 0]
