"""Price an H3 guide against its own latent and the render against live canvases."""
from types import SimpleNamespace

import pytest

from dgx_monarch import driver_footprint, h3_activation, h3_rows
from dgx_monarch.nodes import graph_live, guide_order, h3_context_windows, loader_graph

_FAMILY = h3_activation.H3_FAMILY
_SIZES = {"small": (448, 256), "large": (1344, 768)}


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(graph_live, "output_node", lambda kind: kind == "Result")
    monkeypatch.setattr(guide_order, "named_file_frames", lambda prompt, source: 0)
    monkeypatch.setattr(guide_order, "comfy_returns_pool_after_each_node", lambda: False)
    monkeypatch.setattr(h3_context_windows, "proven_windows", lambda prompt: None)
    monkeypatch.setattr(driver_footprint, "preflight_disabled", lambda: False)
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    monkeypatch.setattr(h3_activation, "declared_guide_frames", lambda: 0)
    return {
        **{key: {"class_type": "EmptyMiniMaxH3LatentAV",
                 "inputs": {"width": width, "height": height, "length": 39}}
           for key, (width, height) in _SIZES.items()},
        "choice": {"class_type": "ComfySwitchNode",
                   "inputs": {"on_true": ["small", 0], "on_false": ["large", 0]}},
        "frames": {"class_type": "UnknownClip", "inputs": {}},
        "guide": {"class_type": "MiniMaxH3AddGuide",
                  "inputs": {"latent": ["choice", 0], "image": ["frames", 0]}},
        "out": {"class_type": "Result", "inputs": {"positive": ["guide", 0]}},
    }


def _check(graph, world, live, guide, *, count=1):
    assert graph_live.live_nodes(graph).intersection(_SIZES) == live
    degree = loader_graph.activation_sp_degree(SimpleNamespace(world=world), family=_FAMILY)
    assert degree == world
    terms = loader_graph.driver_stack_terms(graph, family=_FAMILY, sp_degree=degree)
    # The two literal canvases are independent of the graph walk under test.
    rows = h3_rows.rows_from_prompt_graph({key: graph[key] for key in live})
    activation = h3_activation.activation_bytes_for(rows, world) if live else 0
    assert rows.resolved == bool(live)
    assert terms.resolved and terms.guide_refs == count and not terms.guide_first
    assert terms.activation_bytes == activation
    pixels = 0
    if guide is not None:
        width, height = _SIZES[guide]
        pixels = width * height
    # The target length is known, but the guide clip's length is not.
    encode = h3_activation.guide_encode_bytes(pixels, frames=0)
    assert (terms.guide_bytes, terms.total) == (encode, encode + activation)


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("choice,selected", [(True, "small"), (False, "large")])
def test_only_the_selected_canvas_runs(graph, world, choice, selected):
    graph["choice"]["inputs"]["switch"] = choice
    _check(graph, world, {selected}, selected)


@pytest.mark.parametrize("selector", ["missing", "linked"])
def test_unresolved_choice_keeps_both_canvases(graph, selector):
    if selector == "linked":
        graph["flag"] = {"class_type": "UnknownBoolean", "inputs": {}}
        graph["choice"]["inputs"]["switch"] = ["flag", 0]
    _check(graph, 2, set(_SIZES), "large")


@pytest.mark.parametrize("world", [1, 2])
def test_another_output_uses_the_large_canvas_but_this_guide_does_not(graph, world):
    graph["choice"]["inputs"]["switch"] = True
    graph["other"] = {"class_type": "Result", "inputs": {"latent": ["large", 0]}}
    _check(graph, world, set(_SIZES), "small")


def test_a_second_live_guide_really_encodes_the_larger_canvas(graph):
    graph["choice"]["inputs"]["switch"] = True
    graph["second"] = {"class_type": "MiniMaxH3AddGuide",
                       "inputs": {"latent": ["large", 0], "image": ["frames", 0]}}
    graph["other"] = {"class_type": "Result", "inputs": {"positive": ["second", 0]}}
    _check(graph, 2, set(_SIZES), "large", count=2)


@pytest.mark.parametrize("fallback", [None, "small", "large"])
def test_opaque_selected_latent_uses_only_available_live_geometry(graph, fallback):
    graph["unknown"] = {"class_type": "UnknownLatent", "inputs": {}}
    graph["choice"]["inputs"].update(switch=True, on_true=["unknown", 0])
    if fallback is not None:
        graph["other"] = {"class_type": "Result", "inputs": {"latent": [fallback, 0]}}
    _check(graph, 2, {fallback} if fallback else set(), fallback)
