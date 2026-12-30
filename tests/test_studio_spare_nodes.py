"""A node that no save or preview node reaches takes no part in a render, so it is no reason to refuse a workflow.

ComfyUI's ``validate_prompt`` (0.45.0 and 0.50.0) asks for a known type at every node, and checks the inputs only of
the output nodes and of what feeds them.
"""
from __future__ import annotations

import copy
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.store import Store
from dgx_monarch.studio.workflows import WorkflowError, compile_workflow, inspect_workflow

INFO: dict[str, Any] = {
    "Load": {"input": {"required": {"name": [["a", "b"], {}]}}, "output": ["MODEL"], "output_node": False},
    "Sample": {"input": {"required": {"model": ["MODEL"], "cfg": ["FLOAT", {"default": 1.0, "max": 9.0}]},
                         "optional": {"start": ["LATENT"]}}, "output": ["LATENT"], "output_node": False},
    "Save": {"input": {"required": {"image": ["LATENT"]}}, "output": [], "output_node": True},
}
LOAD = {"id": 1, "type": "Load", "widgets_values": ["a"]}
SAMPLE = {"id": 2, "type": "Sample", "inputs": [{"name": "model", "type": "MODEL", "link": 1}], "widgets_values": [2.5]}
SAVE = {"id": 3, "type": "Save", "inputs": [{"name": "image", "type": "LATENT", "link": 2}]}
LINKS = [[1, 1, 0, 2, 0, "MODEL"], [2, 2, 0, 3, 0, "LATENT"]]
SENT = {"1": {"class_type": "Load", "inputs": {"name": "a"}},
        "2": {"class_type": "Sample", "inputs": {"model": ["1", 0], "cfg": 2.5}},
        "3": {"class_type": "Save", "inputs": {"image": ["2", 0]}}}


def sampler(nid: int, link: int | None, **changes: Any) -> dict[str, Any]:
    return {"id": nid, "type": "Sample", "inputs": [{"name": "model", "type": "MODEL", "link": link}],
            "widgets_values": [1.0], **changes}


def workflow(spare: list[dict[str, Any]], links: list[list[Any]] | None = None) -> dict[str, Any]:
    return copy.deepcopy({"id": "main", "nodes": [LOAD, SAMPLE, SAVE, *spare], "links": [*LINKS, *(links or [])]})


SPARE = {
    "nothing wired": ([sampler(9, None)], []),
    "a value out of range": ([sampler(9, 7, widgets_values=[99.0])], [[7, 1, 0, 9, 0, "MODEL"]]),
    "a reroute without a source": (
        [sampler(9, 7), {"id": 8, "type": "Reroute", "inputs": [{"name": "", "type": "*", "link": None}]}],
        [[7, 8, 0, 9, 0, "MODEL"]]),
    "a muted source": ([sampler(9, 7), {**LOAD, "id": 8, "mode": 2}], [[7, 8, 0, 9, 0, "MODEL"]]),
    "a socket the node does not declare": (
        [sampler(9, 7, inputs=[{"name": "model", "type": "MODEL", "link": 7}, {"name": "own", "type": "MODEL", "link": 8}])],
        [[7, 1, 0, 9, 0, "MODEL"], [8, 1, 0, 9, 1, "MODEL"]]),
}


@pytest.mark.parametrize("case", SPARE)
def test_a_spare_node_refuses_nothing_and_stays_in_the_prompt(case: str) -> None:
    graph = workflow(*SPARE[case])
    prompt = compile_workflow(graph, INFO)
    assert {nid: prompt[nid] for nid in SENT} == SENT and set(prompt) == {*SENT, "9"}
    assert inspect_workflow(graph, INFO)["errors"] == []


@pytest.mark.parametrize("case", SPARE)
def test_the_same_node_refuses_once_the_save_node_reads_it(case: str) -> None:
    spare, links = copy.deepcopy(SPARE[case])
    # It takes the sampler's place in front of the save node.
    graph = workflow(spare, [*links, [2, 9, 0, 3, 0, "LATENT"]])
    graph["links"] = [link for link in graph["links"] if link[:2] != [2, 2]]
    with pytest.raises(WorkflowError):
        compile_workflow(graph, INFO)


def test_a_reroute_without_a_source_leaves_an_optional_input_out() -> None:
    graph = workflow([{"id": 8, "type": "Reroute", "inputs": [{"name": "", "type": "*", "link": None}]}],
                     [[7, 8, 0, 2, 1, "LATENT"]])
    graph["nodes"][1]["inputs"].append({"name": "start", "type": "LATENT", "link": 7})
    assert compile_workflow(graph, INFO) == SENT


@pytest.mark.parametrize("group", ["required", "optional"])
@pytest.mark.parametrize("other", [None, {**LOAD, "id": 9, "mode": 2}], ids=["alone", "beside a muted node"])
def test_a_widget_wired_from_a_reroute_without_a_source_keeps_its_own_value(group: str, other: dict[str, Any] | None) -> None:
    """ComfyUI's page sends the widget's value then; the muted node takes Studio's other way through a graph."""
    info = copy.deepcopy(INFO)
    fields = info["Sample"]["input"]
    fields[group]["cfg"] = fields["required"].pop("cfg")
    graph = workflow([{"id": 8, "type": "Reroute", "inputs": [{"name": "", "type": "*", "link": None}]},
                      *([other] if other else [])], [[7, 8, 0, 2, 1, "FLOAT"]])
    graph["nodes"][1]["inputs"].append({"name": "cfg", "type": "FLOAT", "link": 7, "widget": {"name": "cfg"}})
    assert compile_workflow(graph, info) == SENT


def test_a_spare_node_wired_to_a_node_that_is_not_there_does_not_stop_the_review(tmp_path: Path) -> None:
    prompt = {**copy.deepcopy(SENT), "9": {"class_type": "Sample", "inputs": {"model": ["99", 0], "cfg": 1.0}}}
    with closing(Store(tmp_path / "state")) as store:
        review = Jobs(store, None).build_preview({"workflow": prompt}, schema=INFO, runtime={}, persist=False)
    assert review["prompt"] == prompt


def test_an_api_prompt_is_judged_by_the_nodes_that_would_run() -> None:
    """The prompt ComfyUI just rendered, which gate.last takes from its history."""
    spare = {"8": {"class_type": "Sample", "inputs": {"cfg": 1.0}},
             "9": {"class_type": "Sample", "inputs": {"model": ["10", 0], "cfg": 1.0, "start": ["9", 0]}}}
    prompt = {**copy.deepcopy(SENT), **spare}
    assert compile_workflow(copy.deepcopy(prompt), INFO) == prompt
    prompt["2"]["inputs"]["start"] = ["8", 0]
    with pytest.raises(WorkflowError, match=r"Required input is missing: 8\.model"):
        compile_workflow(prompt, INFO)


def test_a_spare_node_of_an_unknown_type_still_refuses() -> None:
    """ComfyUI refuses it too: it asks for the type of every node before it looks at any input."""
    with pytest.raises(WorkflowError, match="Node type unavailable: Gone"):
        compile_workflow(workflow([{"id": 9, "type": "Gone"}]), INFO)
    with pytest.raises(WorkflowError, match="no available output node"):
        compile_workflow({"1": SENT["1"]}, INFO)


def _nameless(graph: dict[str, Any]) -> None:
    graph["nodes"][1]["inputs"].append({"type": "LATENT", "link": None})


def _strings_under_a_primitive(graph: dict[str, Any]) -> None:
    graph["nodes"].append({"id": 5, "type": "PrimitiveNode", "widgets_values": [4.0, "fixed"]})
    graph["links"].append([7, 5, 0, 2, 0, "FLOAT"])
    graph["nodes"][1]["inputs"] = ["cfg"]


def _array_as_a_name(graph: dict[str, Any]) -> None:
    graph["nodes"][1].update(mode=4)
    graph["nodes"][1]["inputs"].append({"name": [], "type": "LATENT", "link": None})


def _array_as_a_subgraph(graph: dict[str, Any]) -> None:
    graph["nodes"][1].update(subgraph=[1])
    graph["extra"] = {"linearData": {"inputs": [["2:1", "cfg"]], "outputs": ["3"]}}


MALFORMED = {
    "a socket's name is an array": (_array_as_a_name, "inputs must have a string as the name"),
    "a subgraph is an array": (_array_as_a_subgraph, "Resolve App Mode bindings before submission"),
    "links are null": (lambda graph: graph.update(links=None), "links must be an array"),
    "links are a number": (lambda graph: graph.update(links=5), "links must be an array"),
    "a mode is an array": (lambda graph: graph["nodes"][1].update(mode=[4]), "mode must be a number"),
    "a socket has no name": (_nameless, "malformed input sockets"),
    "sockets are strings": (_strings_under_a_primitive, "inputs must be objects in an array"),
    "outputs are strings": (lambda graph: graph["nodes"][1].update(outputs=["x"]), "outputs must be objects in an array"),
    "a subgraph's end is a number": (lambda graph: graph.update(outputNode=5), "must be objects"),
}


@pytest.mark.parametrize("case", MALFORMED)
def test_a_malformed_shape_is_refused_by_name(case: str) -> None:
    change, words = MALFORMED[case]
    graph = workflow([])
    change(graph)
    with pytest.raises(WorkflowError, match=words):
        compile_workflow(graph, INFO)


def _instance(**changes: Any) -> dict[str, Any]:
    """The sampler of ``workflow`` inside a subgraph, whose interface has its model and its cfg."""
    graph = workflow([])
    graph["nodes"][1] = {"id": 2, "type": "sub", "widgets_values": {"cfg": 3.0}, "inputs": [
        {"name": "model", "type": "MODEL", "link": 1}, {"name": "cfg", "type": "FLOAT", "link": None, "widget": {"name": "cfg"}}],
        "outputs": [{"name": "LATENT", "type": "LATENT"}], **changes}
    inner = sampler(9, 1)
    inner["inputs"].append({"name": "cfg", "type": "FLOAT", "link": 2, "widget": {"name": "cfg"}})
    graph["definitions"] = {"subgraphs": [{
        "id": "sub", "name": "sub", "nodes": [inner], "inputNode": {"id": -10}, "outputNode": {"id": -20},
        "links": [[1, -10, 0, 9, 0, "MODEL"], [2, -10, 1, 9, 1, "FLOAT"], [3, 9, 0, -20, 0, "LATENT"]],
        "inputs": [{"name": "model", "type": "MODEL"}, {"name": "cfg", "type": "FLOAT"}],
        "outputs": [{"name": "LATENT", "type": "LATENT"}]}]}
    return graph


@pytest.mark.parametrize("read", [inspect_workflow, compile_workflow])
@pytest.mark.parametrize(("side", "value", "words"), [
    ("inputs", [], "inputs must have a string as the name"), ("inputs", {}, "inputs must have a string as the name"),
    ("outputs", 5, "outputs must be objects in an array"), ("outputs", "x", "outputs must be objects in an array"),
    ("outputs", [1], "outputs must be objects in an array")])
def test_a_malformed_interface_of_a_subgraph_is_refused_by_name(read, side: str, value: Any, words: str) -> None:
    graph = _instance(**({"mode": 4} if side == "outputs" else {}))
    [definition] = graph["definitions"]["subgraphs"]
    if side == "inputs":
        assert any(node["inputs"].get("cfg") == 3.0 for node in compile_workflow(graph, INFO).values())
        definition["inputs"][1]["name"] = value
    else:
        definition["outputs"] = value
    try:
        said = str(read(graph, INFO)["errors"])
    except WorkflowError as exc:
        said = str(exc)
    assert "Subgraph interface " + words in said
