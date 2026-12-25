"""Every template opens with no node drawn over another. CPU only.

The frontend draws a node's title bar, 30 high, above its saved pos, and on
load it grows every node to at least the size LGraphNode.computeSize gives
(comfyui_frontend_package 1.58.5, loadGraphData). A node saved smaller than
that is drawn larger than saved, so these checks work from the size the
frontend draws: each node's saved size must be no smaller than computeSize's
(slot rows of 20 on the busier side, at least one; widget rows of 20 and text
boxes of at least 50, each with a gap of 4; 8 under the widgets and 6 at the
foot; a title as wide as 30 + 9.9 + its text at the frontend's own 0.6 em a
character), with room for the preview a loader shows when the graph opens and
a save node shows after a render (the canvas image preview is at least 220
high; a video preview is as wide as the node and as tall as the clip's shape
makes it, so a video node needs the room of a 9:16 portrait clip at its
width). Then no two drawn rectangles may overlap.

The sizes are read from the committed files and the recorded driver schema
(tests/fixtures/studio/object_info_bundled.json), not from the generator, so
the checks hold whatever wrote the files.
"""
from __future__ import annotations

import json
import sys
import textwrap
from itertools import combinations
from pathlib import Path

import pytest

from dgx_monarch.nodes import NODE_DISPLAY_NAME_MAPPINGS

REPO = Path(__file__).resolve().parents[1]
EVERY_TEMPLATE = (sorted((REPO / "example_workflows").glob("*.json"))
                  + sorted((REPO / "tests" / "fixtures" / "workflows" / "generated").glob("*.json")))
SCHEMA = json.loads((REPO / "tests" / "fixtures" / "studio" / "object_info_bundled.json")
                    .read_text(encoding="utf-8"))
TITLE_BAR = 30
UPLOADS = ("image_upload", "video_upload", "audio_upload")
# Output nodes the frontend gives a preview once a render returns, and those
# among them whose preview is a clip.
SHOWS_RESULT = frozenset({"SaveImage", "PreviewImage", "SaveWEBM", "SaveVideo",
                          "SaveAudioAdvanced", "PreviewAny"})
SAVES_VIDEO = frozenset({"SaveWEBM", "SaveVideo"})


def _specs(ntype: str) -> dict:
    declared = SCHEMA.get(ntype, {}).get("input", {})
    return {**(declared.get("required") or {}), **(declared.get("optional") or {})}


def _options(spec) -> dict:
    return spec[1] if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict) else {}


def _text_boxes(ntype: str) -> int:
    if ntype == "Note":
        return 1
    return sum(1 for spec in _specs(ntype).values()
               if isinstance(spec, list) and spec and spec[0] == "STRING" and _options(spec).get("multiline"))


def _previews(ntype: str) -> bool:
    return ntype in SHOWS_RESULT or any(_options(spec).get(flag) for spec in _specs(ntype).values()
                                        for flag in UPLOADS)


def _shows_video(ntype: str) -> bool:
    return ntype in SAVES_VIDEO or any(_options(spec).get("video_upload")
                                       for spec in _specs(ntype).values())


def _preview_room(ntype: str, width: float) -> float:
    """The height a node's preview adds, at the width the node is drawn.

    A video preview takes the node's width and the clip's shape (useNodeVideo:
    the width over the clip's aspect, at least 64), so a video node needs the
    room a 9:16 portrait clip takes at its width. Every other preview needs
    the canvas image preview's 220. Each takes a gap of 4.
    """
    if _shows_video(ntype):
        return width * 16 / 9 + 4
    return 220 + 4 if _previews(ntype) else 0


def _page_sockets(ntype: str, slots: list[dict]) -> int:
    """The socket rows the page adds to a node that the file does not hold.

    Generate Text gets an empty socket for each input that grows (pictures,
    clips, tracks), one more where such an input is wired, and from ComfyUI
    0.49 one for a model state. With these the size below is the one the page
    drew, to the pixel: 516, 476 and 308 for the three shipped nodes (frontend
    1.58.5 on ComfyUI 0.49.1).
    """
    if ntype != "TextGenerateV2":
        return 0
    grows = {name for name, spec in _specs(ntype).items() if spec[0] == "COMFY_AUTOGROW_V3"}
    return len(grows) + 1 + sum(slot["name"].partition(".")[0] in grows for slot in slots)


def _least_size(node: dict) -> tuple[float, float]:
    """The smallest [width, height] the frontend can draw this node at."""
    ntype = node["type"]
    title = node.get("title") or NODE_DISPLAY_NAME_MAPPINGS.get(ntype, ntype)
    slots = [socket for socket in node.get("inputs") or [] if "widget" not in socket]
    outputs = node.get("outputs") or []
    rows = len(node.get("widgets_values") or [])
    width = max(TITLE_BAR * 1.33 + 14 * 0.6 * len(title),
                45 + 12 * 0.6 * (max((len(s["name"]) for s in slots), default=0)
                                 + max((len(o["name"]) for o in outputs), default=0)))
    height = 20 * max(len(slots) + _page_sockets(ntype, slots), len(outputs), 1) + 6
    if rows:
        height += 24 * rows + 30 * _text_boxes(ntype) + 8
    height += _preview_room(ntype, max(width, node["size"][0]))
    return width, height


def _graph(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_every_set_is_checked():
    assert len(EVERY_TEMPLATE) > 100


def test_the_generators_text_boxes_are_the_recorded_schemas():
    # tools/gen_templates.py sizes a stock text box from its own table, since
    # the generator runs without ComfyUI. A class the recording lacks is not
    # checked here.
    sys.path.insert(0, str(REPO / "tools"))
    try:
        import gen_templates
    finally:
        sys.path.remove(str(REPO / "tools"))
    recorded = {ntype: {name for name, spec in _specs(ntype).items()
                        if isinstance(spec, list) and spec and spec[0] == "STRING"
                        and _options(spec).get("multiline")}
                for ntype in gen_templates.STOCK if ntype in SCHEMA}
    assert {ntype: gen_templates.STOCK_MULTILINE.get(ntype, set()) for ntype in recorded} == recorded


@pytest.mark.parametrize("path", EVERY_TEMPLATE, ids=lambda path: path.stem)
def test_no_node_is_saved_smaller_than_the_frontend_draws_it(path):
    small = []
    for node in _graph(path)["nodes"]:
        width, height = _least_size(node)
        if node["size"][0] < width or node["size"][1] < height:
            small.append(f"{node['id']} {node['type']}: saved {node['size']}, "
                         f"drawn at least [{width:.0f}, {height:.0f}]")
    assert not small, f"{path.name}: " + "; ".join(small)


def _note_needs(node: dict) -> float:
    """The height a Note's box needs to show all its text with no scroll bar.

    The frontend's default text box: monospace at 10 px, about 6.02 px a
    character, 15 px a line (line height 1.5); 40 px of the node's width and
    24 px of its height go to margins, padding and a scroll bar; one slot row
    above, and the widget's 4 + 8 + 6 below.
    """
    per_line = int((node["size"][0] - 40) / (10 * 0.602))
    text = node["widgets_values"][0]
    lines = sum(max(1, len(textwrap.wrap(part, per_line))) for part in text.split("\n"))
    return 20 + lines * 15 + 24 + 4 + 8 + 6


@pytest.mark.parametrize("path", EVERY_TEMPLATE, ids=lambda path: path.stem)
def test_every_note_shows_its_whole_text(path):
    # The note explains the graph; a reader should not have to scroll a small
    # box to read it. A note longer than the generator's cap fails here by name.
    short = [f"{node['id']}: saved {node['size'][1]}, needs {_note_needs(node):.0f}"
             for node in _graph(path)["nodes"]
             if node["type"] == "Note" and node["size"][1] < _note_needs(node)]
    assert not short, f"{path.name}: " + "; ".join(short)


@pytest.mark.parametrize("path", EVERY_TEMPLATE, ids=lambda path: path.stem)
def test_no_node_covers_another_when_the_graph_opens(path):
    boxes = []
    for node in _graph(path)["nodes"]:
        width, height = (max(saved, least) for saved, least in zip(node["size"], _least_size(node),
                                                                   strict=True))
        x, y = node["pos"]
        boxes.append((f"{node['id']} {node['type']}", x, y - TITLE_BAR, x + width, y + height))
    covered = [f"{a[0]} and {b[0]}" for a, b in combinations(boxes, 2)
               if a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]]
    assert not covered, f"{path.name}: " + "; ".join(covered)


@pytest.mark.parametrize("path", EVERY_TEMPLATE, ids=lambda path: path.stem)
def test_no_picture_wire_stands_where_the_page_moves_a_generate_text_prompt(path):
    """Frontend 1.61.21 moves a wired prompt to its schema slot, 1, before it adds
    the picture sockets, and logs an error when a wire of one of those is there."""
    for node in _graph(path)["nodes"]:
        if node["type"] == "TextGenerateV2":
            assert "." not in node["inputs"][1]["name"], node["inputs"][1]["name"]
