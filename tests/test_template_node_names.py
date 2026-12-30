"""What the notes call a node is what ComfyUI shows, and build() takes no value that would get lost.

`tests/fixtures/stock_node_names.json` holds the shown name of every stock node a
bundled graph uses or a note names, read from ComfyUI 0.45.0 to 0.50.0, where they
agree. A reader searches the node list by the name in the note, so a class id or a
spelling of our own sends the search nowhere.
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

from dgx_monarch.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = sorted((ROOT / "example_workflows").glob("*.json"))
TESTING = sorted((ROOT / "tests" / "fixtures" / "workflows" / "generated").glob("*.json"))
STOCK_NAMES = json.loads((ROOT / "tests" / "fixtures" / "stock_node_names.json").read_text(encoding="utf-8"))
SHOWN = {**STOCK_NAMES, **NODE_DISPLAY_NAME_MAPPINGS}
LONGEST_NAME = 7  # words
# Left as they are: the first words of the shown name, which still find the node.
SHORT = {"CLIP Text Encode"}


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


# The letters of a class id or of a shown name, and the one way to write it. A loader of ours counts without
# the prefix of its id too, as in "a LoRA loader".
BY_LETTERS = {_letters(form): name for ident, name in SHOWN.items() for form in (
    ident, name, *([ident.removeprefix("DGXMonarch")] if ident.endswith("Loader") else []))}
# Words in lower case that can stand last in a node's name; at any other one the name has ended.
LOWER_CASE = {"to", "from", "with", "as", "loader", "switch"}


def _doc(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _note(doc: dict) -> str:
    return " ".join(" ".join(str(value) for node in doc["nodes"] if node["type"] == "Note"
                             for value in node["widgets_values"]).split())


def misspelled(note: str) -> dict[str, str]:
    """Each phrase of the note that has a node's letters but not its shown name, with that name."""
    for name in sorted(set(SHOWN.values()), key=len, reverse=True):
        note = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " | ", note)
    words, found = note.split(), {}
    for start in range(len(words)):
        if not words[start][:1].isupper():
            continue
        for end in range(start + 1, min(start + LONGEST_NAME, len(words)) + 1):
            phrase = " ".join(words[start:end]).rstrip(".,:;")
            if "|" in phrase or (words[end - 1][:1].islower() and words[end - 1].rstrip(".,:;") not in LOWER_CASE):
                break  # prose, such as "the VAE decode"
            # A single plain word, such as Note or Sampler, is no node name here.
            if (name := BY_LETTERS.get(_letters(phrase))) and re.search(r".[A-Z]| ", phrase):
                found[phrase] = name
    return {phrase: name for phrase, name in found.items() if phrase not in SHORT}


@pytest.mark.parametrize("path", [*SHIPPED, *TESTING], ids=lambda path: path.stem)
def test_a_note_calls_each_node_by_the_name_comfyui_shows(path):
    assert misspelled(_note(_doc(path))) == {}


def test_the_check_sees_a_class_id_and_a_spelling_of_our_own():
    assert misspelled("Wire VAEEncode, then Flux Guidance and the KSampler Select node.") == {
        "VAEEncode": "VAE Encode", "Flux Guidance": "FluxGuidance", "KSampler Select": "KSamplerSelect"}
    assert misspelled("Add a LoRA loader after each UNET loader, or set the If/Else switch.") == {
        "LoRA loader": "Load LoRA (DGX Monarch)", "UNET loader": "Load Diffusion Model (DGX Monarch)",
        "If/Else switch": "If/Else Switch"}
    assert misspelled("Use VAE Decode (Tiled), CLIP Text Encode and FluxGuidance.") == {}


def test_every_stock_node_of_a_bundled_graph_has_its_shown_name():
    used = {node["type"] for path in (*SHIPPED, *TESTING) for node in _doc(path)["nodes"]}
    assert used - set(NODE_CLASS_MAPPINGS) - {"Note"} <= set(STOCK_NAMES)


@pytest.fixture(scope="module")
def generator():
    original = list(sys.path)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import gen_templates
    finally:
        sys.path[:] = original
    return gen_templates


def _spec(generator, key: str, **changes) -> dict:
    spec = copy.deepcopy(generator.TEMPLATES["dgx-monarch-wan-animate2"])
    node = next(node for node in spec["nodes"] if node["key"] == key)
    node["widgets"].update({name: value for name, value in changes.items() if value is not None})
    for name in [name for name, value in changes.items() if value is None]:
        del node["widgets"][name]
    return spec


def test_build_refuses_a_widget_the_node_does_not_have(generator):
    with pytest.raises(KeyError, match="DGXMonarchInit has no widget slab_weigths"):
        generator.build(_spec(generator, "init", slab_weigths="on"))


def test_build_refuses_a_stock_widget_left_without_a_value(generator):
    with pytest.raises(KeyError, match=r"ImageScale\.crop has no default here"):
        generator.build(_spec(generator, "driving_scale", crop=None))


def test_no_testing_graph_repeats_the_shipped_graph_it_starts_from():
    """A leg that differs only in its Note renders a shipped graph a second time."""
    def content(doc: dict) -> str:
        return json.dumps([[node["type"], node.get("widgets_values")] for node in doc["nodes"]
                           if node["type"] != "Note"] + [doc["links"]])
    shipped = {content(_doc(path)): path.stem for path in SHIPPED}
    assert {path.stem: shipped[content(_doc(path))] for path in TESTING if content(_doc(path)) in shipped} == {}
