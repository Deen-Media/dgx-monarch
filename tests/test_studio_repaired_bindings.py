"""Repaired App Mode inputs and scalar edits across workflow instances."""

from copy import deepcopy

import pytest

from dgx_monarch.studio.preview_drafts import prepare_preview
from dgx_monarch.studio.workflows import WorkflowError, compile_workflow, inspect_workflow, rebind_workflow

LEFT = "@instance/main/2:1:mode"
RIGHT = "@instance/main/3:1:mode"
FIRST = "__studio_subgraph__2/1"
SECOND = "__studio_subgraph__3/1"


@pytest.fixture
def pair():
    options = [
        {"key": "plain", "inputs": {"required": {"size": ["INT", {"default": 2}]}}},
        {"key": "number", "inputs": {"required": {"count": ["INT", {"default": 3}]}}},
        {"key": "text", "inputs": {"required": {"label": ["STRING", {"default": "new"}]}}},
    ]
    info = {"Result": {"input": {"required": {"mode": ["COMFY_DYNAMICCOMBO_V3", {"options": options}]}},
                       "output": [], "output_node": True}}
    leaf = {"id": 1, "type": "Result", "widgets_values": ["plain", 7]}
    graph = {
        "id": "main", "revision": 4,
        "nodes": [{"id": 2, "type": "child"}, {"id": 3, "type": "child"}],
        "links": [],
        "definitions": {"subgraphs": [{"id": "child", "nodes": [leaf], "links": []}]},
    }
    return graph, info


@pytest.fixture
def repaired(pair):
    graph, info = pair
    graph["extra"] = {"linearData": {"inputs": [[99, "removed", {"step": 2}]]}}
    original = deepcopy(graph)
    (missing,) = (row for row in inspect_workflow(graph, info)["bindings"] if row.get("requires_resolution"))
    result = rebind_workflow(graph, missing["id"], LEFT + ".size", info)
    assert graph == original
    assert result["extra"]["linearData"] == original["extra"]["linearData"]
    return result, info


def test_repaired_input_leaves_and_returns_with_its_own_choice(repaired):
    graph, info = repaired
    before = deepcopy(graph)
    edits = {LEFT: "number", LEFT + ".count": 8, RIGHT + ".size": 11}
    off = inspect_workflow(graph, info, edits)
    assert off["inactive"] == [LEFT + ".size"]
    assert off["errors"] == []
    assert not any(row["prominent"] or row["id"] == LEFT + ".size" for row in off["bindings"])
    assert off["prompt"] == compile_workflow(graph, info, edits)
    assert off["prompt"][FIRST]["inputs"] == {"mode": "number", "mode.count": 8}
    assert off["prompt"][SECOND]["inputs"] == {"mode": "plain", "mode.size": 11}

    restored = inspect_workflow(graph, info, {LEFT: "plain", RIGHT + ".size": 11})
    assert restored["errors"] == restored["inactive"] == []
    (selected,) = (row for row in restored["bindings"] if row["prominent"])
    assert selected["id"] == LEFT + ".size"
    assert selected["source_identity"] == 99 and selected["config"] == {"step": 2}
    assert restored["prompt"][FIRST]["inputs"]["mode.size"] == 7
    assert restored["prompt"][SECOND]["inputs"]["mode.size"] == 11
    assert graph == before


def test_changing_the_other_instance_keeps_the_repaired_selection(repaired):
    graph, info = repaired
    edits = {RIGHT: "text", RIGHT + ".label": "changed", LEFT + ".size": 9}
    result = inspect_workflow(graph, info, edits)
    assert result["errors"] == []
    assert [row["id"] for row in result["bindings"] if row["prominent"]] == [LEFT + ".size"]
    assert result["prompt"] == compile_workflow(graph, info, edits)
    assert result["prompt"][FIRST]["inputs"]["mode.size"] == 9
    assert result["prompt"][SECOND]["inputs"]["mode.label"] == "changed"


def test_an_unrelated_missing_selection_still_blocks_submission(repaired):
    graph, info = repaired
    graph["extra"]["linearData"]["inputs"].append([100, "other"])
    edits = {LEFT: "number"}
    result = inspect_workflow(graph, info, edits)
    assert result["prompt"] is None
    assert any(row.get("requires_resolution") and row["source_identity"] == 100 for row in result["bindings"])
    with pytest.raises(WorkflowError, match="Resolve App Mode"):
        compile_workflow(graph, info, edits)


@pytest.mark.parametrize("legacy", [False, True])
def test_preview_keeps_only_applicable_edits_without_rewriting_the_request(pair, legacy):
    graph, info = pair
    active = {LEFT: "number", LEFT + ".count": 8}
    if legacy:
        graph["nodes"].pop()
        stale = "child:1:mode.size"
    else:
        active[RIGHT + ".size"] = 11
        stale = LEFT + ".size"
    body = {"workflow": graph, "values": {**active, stale: 6}}
    before = deepcopy(body)
    prompt, effective, _ = prepare_preview(body, info)
    assert body == before
    assert prompt[FIRST]["inputs"] == {"mode": "number", "mode.count": 8}
    if not legacy:
        assert prompt[SECOND]["inputs"] == {"mode": "plain", "mode.size": 11}
    assert effective == active


@pytest.mark.parametrize("choice", ["plain", "number"])
@pytest.mark.parametrize("invalid", [True, "7", None])
def test_preview_validates_a_supplied_size_even_when_the_choice_drops_it(pair, choice, invalid):
    graph, info = pair
    body = {"workflow": graph, "values": {LEFT: choice, LEFT + ".size": invalid}}
    before = deepcopy(body)
    with pytest.raises(WorkflowError, match="Expected an integer"):
        prepare_preview(body, info)
    assert body == before


@pytest.fixture
def wired():
    info = {
        "Source": {"input": {"required": {}}, "output": ["STRING"]},
        "Result": {"input": {"required": {"caption": ["STRING", {"forceInput": True}],
                                         "reference": ["STRING", {"forceInput": True}]}},
                   "output": [], "output_node": True},
    }
    child = {
        "id": "child",
        "nodes": [
            {"id": 1, "type": "Result", "inputs": [{"name": "caption", "link": 1},
                                                   {"name": "reference", "link": 2}]},
            {"id": 4, "type": "PrimitiveNode", "widgets_values": ["saved"]},
            {"id": 5, "type": "Source"},
        ],
        "links": [[1, 4, 0, 1, 0, "STRING"], [2, 5, 0, 1, 1, "STRING"]],
    }
    graph = {"id": "main", "nodes": [{"id": 2, "type": "child"}], "links": [],
             "definitions": {"subgraphs": [child]}}
    return graph, info


@pytest.mark.parametrize("key", ["@instance/main/2:4:value", "child:4:value"])
def test_primitive_text_edit_keeps_the_real_wire(wired, key):
    graph, info = wired
    (row,) = (item for item in inspect_workflow(graph, info)["bindings"] if item["node_id"] == "4")
    assert key in (row["id"], *row["aliases"])
    assert row["resolved"] and row["schema"]["type"] == "STRING"
    prompt = compile_workflow(graph, info, {key: "edited"})
    assert prompt[FIRST]["inputs"] == {"caption": "edited", "reference": ["__studio_subgraph__2/5", 0]}


@pytest.mark.parametrize("key", ["@instance/main/2:4:value", "child:4:value"])
def test_a_primitive_text_edit_cannot_redirect_the_caption_to_another_output(wired, key):
    graph, info = wired
    before = deepcopy(graph)
    edits = {key: ["__studio_subgraph__2/5", 0]}
    with pytest.raises(WorkflowError):
        compile_workflow(graph, info, edits)
    assert graph == before
