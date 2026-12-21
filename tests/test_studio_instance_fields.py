"""Inspection and compilation of dynamic fields in reused workflow definitions."""

from copy import deepcopy

import pytest

from dgx_monarch.studio.workflows import WorkflowError, compile_workflow, inspect_workflow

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
    info = {
        "Result": {
            "input": {"required": {"mode": ["COMFY_DYNAMICCOMBO_V3", {"options": options}]}},
            "output": [],
            "output_node": True,
        },
    }
    leaf = {"id": 1, "type": "Result", "widgets_values": ["plain", 7]}
    graph = {
        "id": "main",
        "nodes": [{"id": 2, "type": "child"}, {"id": 3, "type": "child"}],
        "links": [],
        "definitions": {"subgraphs": [{"id": "child", "nodes": [leaf], "links": []}]},
    }
    return graph, info


def test_selectors_alone_compile_with_independent_defaults(pair):
    graph, info = pair
    edits = {LEFT: "number", RIGHT: "text"}
    prompt = compile_workflow(graph, info, edits)
    assert prompt[FIRST]["inputs"] == {"mode": "number", "mode.count": 3}
    assert prompt[SECOND]["inputs"] == {"mode": "text", "mode.label": "new"}
    assert inspect_workflow(graph, info, edits)["prompt"] == prompt


def test_revealed_fields_belong_only_to_the_selecting_instance(pair):
    graph, info = pair
    edits = {LEFT: "number", RIGHT: "text", LEFT + ".count": 8, RIGHT + ".label": "edited"}
    original = deepcopy((graph, edits))
    inspected = inspect_workflow(graph, info, edits)
    assert inspected["errors"] == []
    rows = {row["id"]: row for row in inspected["bindings"] if row["resolved"]}
    assert set(rows) == {LEFT, LEFT + ".count", RIGHT, RIGHT + ".label"}
    assert rows[LEFT]["value"] == rows[RIGHT]["value"] == "plain"
    assert rows[LEFT + ".count"]["schema"]["type"] == "INT"
    assert rows[RIGHT + ".label"]["schema"]["type"] == "STRING"
    assert all(not row["aliases"] for row in rows.values())
    prompt = compile_workflow(graph, info, edits)
    assert prompt == inspected["prompt"]
    assert prompt[FIRST]["inputs"] == {"mode": "number", "mode.count": 8}
    assert prompt[SECOND]["inputs"] == {"mode": "text", "mode.label": "edited"}
    assert (graph, edits) == original


def test_root_child_edit_remains_available_beside_instances(pair):
    graph, info = pair
    graph["nodes"].append({"id": 1, "type": "Result", "widgets_values": ["plain", 6]})
    edits = {"main:1:mode": "number", "main:1:mode.count": 9}
    prompt = compile_workflow(graph, info, edits)
    assert prompt["1"]["inputs"] == {"mode": "number", "mode.count": 9}
    assert prompt[FIRST]["inputs"] == prompt[SECOND]["inputs"] == {"mode": "plain", "mode.size": 7}
    assert inspect_workflow(graph, info, edits)["prompt"] == prompt


def test_only_the_dropped_child_becomes_inactive(pair):
    graph, info = pair
    edits = {LEFT: "number", LEFT + ".size": 10, RIGHT + ".size": 11}
    inspected = inspect_workflow(graph, info, edits)
    assert inspected["inactive"] == [LEFT + ".size"]
    prompt = compile_workflow(graph, info, edits)
    assert prompt == inspected["prompt"]
    assert prompt[FIRST]["inputs"] == {"mode": "number", "mode.count": 3}
    assert prompt[SECOND]["inputs"] == {"mode": "plain", "mode.size": 11}
    restored = inspect_workflow(graph, info)
    assert restored["inactive"] == []
    assert restored["prompt"][FIRST]["inputs"]["mode.size"] == 7


def test_promoted_choice_and_explicit_override_keep_separate_children(pair):
    graph, info = pair
    for host in graph["nodes"]:
        host.update(properties={"proxyWidgets": [["1", "mode"]]}, widgets_values=["text"])
    edits = {LEFT: "number", LEFT + ".count": 6, RIGHT + ".label": "kept"}
    inspected = inspect_workflow(graph, info, edits)
    rows = {row["id"]: row for row in inspected["bindings"]}
    assert rows[LEFT]["value"] == rows[RIGHT]["value"] == "text"
    assert set(rows) == {LEFT, LEFT + ".count", RIGHT, RIGHT + ".label"}
    prompt = compile_workflow(graph, info, edits)
    assert prompt == inspected["prompt"]
    assert prompt[FIRST]["inputs"] == {"mode": "number", "mode.count": 6}
    assert prompt[SECOND]["inputs"] == {"mode": "text", "mode.label": "kept"}


@pytest.mark.parametrize("key", ["child:1:mode", LEFT + ".label", RIGHT + ".unknown"])
def test_ambiguous_or_undeclared_edits_never_reach_the_prompt(pair, key):
    graph, info = pair
    selectors = {LEFT: "number", RIGHT: "text"}
    edits = {**selectors, key: "plain"}
    inspected = inspect_workflow(graph, info, edits)
    assert inspected["errors"] == []
    assert inspected["prompt"] == compile_workflow(graph, info, selectors)
    assert key not in inspected["inactive"]
    message = "ambiguous" if key == "child:1:mode" else "Unknown, connected, or unresolved"
    with pytest.raises(WorkflowError, match=message):
        compile_workflow(graph, info, edits)


def test_connected_scalar_stays_owned_by_each_graph(pair):
    graph, info = pair
    info["Source"] = {"input": {"required": {}}, "output": ["STRING"]}
    info["Result"]["input"]["required"]["caption"] = ["STRING", {"forceInput": True}]
    child = graph["definitions"]["subgraphs"][0]
    child["nodes"].append({"id": 4, "type": "Source"})
    child["nodes"][0]["inputs"] = [{"name": "caption", "link": 1}]
    child["links"] = [[1, 4, 0, 1, 0, "STRING"]]
    key = "@instance/main/2:1:caption"
    edits = {LEFT: "number", key: "replacement"}
    inspected = inspect_workflow(graph, info, edits)
    assert not next(row for row in inspected["bindings"] if row["id"] == key)["resolved"]
    assert inspected["prompt"] == compile_workflow(graph, info, {LEFT: "number"})
    assert inspected["prompt"][FIRST]["inputs"]["caption"] == ["__studio_subgraph__2/4", 0]
    assert inspected["prompt"][SECOND]["inputs"]["caption"] == ["__studio_subgraph__3/4", 0]
    with pytest.raises(WorkflowError, match="Unknown, connected, or unresolved"):
        compile_workflow(graph, info, edits)


@pytest.mark.parametrize("mode", [2, 4])
def test_skipped_host_leaves_one_unambiguous_instance(pair, mode):
    graph, info = pair
    graph["nodes"][1]["mode"] = mode
    edits = {"child:1:mode": "number", RIGHT: "text"}
    inspected = inspect_workflow(graph, info, edits)
    assert all(row["execution_node_id"] == FIRST for row in inspected["bindings"])
    assert RIGHT not in inspected["inactive"]
    prompt = compile_workflow(graph, info, {"child:1:mode": "number"})
    assert inspected["prompt"] == prompt
    assert set(prompt) == {FIRST}
    assert prompt[FIRST]["inputs"] == {"mode": "number", "mode.count": 3}
    with pytest.raises(WorkflowError, match="Unknown, connected, or unresolved"):
        compile_workflow(graph, info, edits)


def test_revealed_integer_is_validated_instead_of_silently_defaulted(pair):
    graph, info = pair
    edits = {LEFT: "number", LEFT + ".count": True}
    inspected = inspect_workflow(graph, info, edits)
    assert inspected["prompt"] is None
    assert inspected["errors"] == [f"{FIRST}.mode.count: Expected an integer"]
    with pytest.raises(WorkflowError, match="Expected an integer"):
        compile_workflow(graph, info, edits)
