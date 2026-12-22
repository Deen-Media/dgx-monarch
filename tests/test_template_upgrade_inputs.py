"""An updated SCAIL-2 graph must reach both new masks without replacing old inputs."""

import json
from pathlib import Path

import pytest

from dgx_monarch import demo_inputs

GRAPH = Path(__file__).resolve().parents[1] / "example_workflows" / "dgx-monarch-wan-scail2.json"
OLD_DRIVE = "driving_video_mask.mp4"
OLD_REFERENCE = "reference_character_mask.png"


def _current_masks():
    graph = json.loads(GRAPH.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    links = {link[0]: link for link in graph["links"]}

    def source(node, socket):
        item, = (item for item in node["inputs"] if item["name"] == socket)
        link = links[item["link"]]
        assert link[2] == 0 and link[3] == node["id"]
        return nodes[link[1]]

    scail, = (node for node in nodes.values() if node["type"] == "WanSCAILToVideo")
    components = source(scail, "pose_video_mask")
    assert components["type"] == "GetVideoComponents"
    drive = source(components, "video")
    reference = source(scail, "reference_image_mask")
    assert drive["type"] == "LoadVideo" and reference["type"] == "LoadImage"
    names = drive["widgets_values"][0], reference["widgets_values"][0]
    assert names[0] != names[1]
    for name in names:
        assert name and name == Path(name).name and name != ".." and not name.startswith(".")
    return names


@pytest.mark.parametrize("state", [
    "fresh", "current", "previous-drive", "previous-reference", "both-previous", "edited", "mixed",
])
def test_current_masks_reach_the_graph_without_replacing_inputs(
    tmp_path, monkeypatch, _the_battery_places_no_demo_inputs, state,
):
    package, inputs = tmp_path / "package", tmp_path / "inputs"
    package.mkdir()
    inputs.mkdir()
    monkeypatch.setattr(demo_inputs, "SOURCE", package)
    monkeypatch.delenv("DGXM_DEMO_INPUTS", raising=False)

    drive, reference = _current_masks()
    current = {drive: b"current driving marker", reference: b"current reference marker"}
    for name, marker in current.items():
        (package / name).write_bytes(marker)

    previous = {OLD_DRIVE: b"previous driving marker", OLD_REFERENCE: b"previous reference marker"}
    existing = {
        "fresh": {},
        "current": current,
        "previous-drive": {OLD_DRIVE: previous[OLD_DRIVE]},
        "previous-reference": {OLD_REFERENCE: previous[OLD_REFERENCE]},
        "both-previous": previous,
        "edited": {OLD_DRIVE: b"custom driving input", OLD_REFERENCE: b"custom reference input"},
        "mixed": {OLD_DRIVE: previous[OLD_DRIVE], reference: current[reference]},
    }[state]
    for name, marker in existing.items():
        (inputs / name).write_bytes(marker)
    original = {name: (inputs / name).stat().st_ino for name in existing}

    placed = demo_inputs.place_demo_inputs(inputs)
    # Keep the existing no-replacement contract in test_demo_inputs.py.
    for name, inode in original.items():
        assert (inputs / name).stat().st_ino == inode
        assert (inputs / name).read_bytes() == existing[name]
    assert {name: (inputs / name).read_bytes() for name in current} == current
    assert placed == sorted(current.keys() - existing.keys())
    assert demo_inputs.place_demo_inputs(inputs) == []
    assert {path.name: path.read_bytes() for path in inputs.iterdir()} == existing | current
