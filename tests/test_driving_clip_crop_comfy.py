"""The Wan-Animate 2 graphs fit a driving clip and the reference to the canvas without stretching them (real ComfyUI, CPU)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from real_comfy_helpers import real_comfy

GRAPHS = sorted((Path(__file__).resolve().parents[1] / "example_workflows").glob("dgx-monarch-wan-animate2*.json"))


@pytest.fixture(scope="module")
def upscale():
    with real_comfy("driving-clip-crop", "comfy.utils") as (_ops, utils):
        yield utils.common_upscale


def _feeding(path: Path, *names: str) -> dict:
    """The node reached by walking these inputs back from the native conditioner."""
    doc = json.loads(path.read_text())
    nodes = {node["id"]: node for node in doc["nodes"]}
    origin = {link[0]: link[1] for link in doc["links"]}
    (node,) = [node for node in doc["nodes"] if node["type"] == "WanAnimate2ToVideo"]
    for name in names:
        (link,) = [item["link"] for item in node["inputs"] if item["name"] == name]
        node = nodes[origin[link]]
    return node


def _widgets(path: Path) -> list:
    scale = _feeding(path, "pose_video")
    assert scale["type"] == "ImageScale"
    return scale["widgets_values"]


def _disc(height: int, width: int) -> torch.Tensor:
    """One white disc in the middle of a black frame."""
    rows, columns = torch.meshgrid(torch.arange(height) - height / 2, torch.arange(width) - width / 2, indexing="ij")
    return ((rows ** 2 + columns ** 2) < (min(height, width) / 4) ** 2).float().expand(1, 3, height, width)


@pytest.mark.parametrize("path", GRAPHS, ids=lambda path: path.stem)
def test_a_landscape_clip_is_cropped_and_a_clip_of_the_canvas_shape_is_unchanged(path, upscale):
    method, width, height, crop = _widgets(path)
    out = upscale(_disc(720, 1280), width, height, method, crop)[0, 0] > 0.5
    across, down = int(out.any(0).sum()), int(out.any(1).sum())
    assert abs(across - down) <= 4, f"a disc came out {across} wide and {down} high"
    torch.manual_seed(0)
    for size in ((height, width), (height * 2, width * 2)):
        frames = torch.rand(2, 3, *size)
        assert torch.equal(upscale(frames, width, height, method, crop),
                           upscale(frames, width, height, method, "disabled"))


@pytest.mark.parametrize("path", GRAPHS, ids=lambda path: path.stem)
def test_clip_vision_sees_the_cut_of_the_reference_that_the_conditioner_makes(path, upscale):
    scale = _feeding(path, "clip_vision_output", "image")
    assert scale["type"] == "ImageScale", "the raw picture reaches CLIP Vision, which squeezes it to a square"
    method, width, height, crop = scale["widgets_values"]
    assert (method, crop) == ("area", "center")  # WanAnimate2ToVideo's own call for the reference latent
    canvas = _feeding(path, "width")
    assert canvas["type"] == "GetImageSize"
    for name in ("width", "height"):
        assert _feeding(path, "clip_vision_output", "image", name) == canvas
    out = upscale(_disc(1024, 1024), width, height, method, crop)[0, 0] > 0.5
    across, down = int(out.any(0).sum()), int(out.any(1).sum())
    assert abs(across - down) <= 4, f"a disc came out {across} wide and {down} high"
