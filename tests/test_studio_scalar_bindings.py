"""Keep draft text edits distinct from workflow connections and saved defaults."""

from copy import deepcopy

import pytest

from dgx_monarch.studio.preview_drafts import prepare_preview
from dgx_monarch.studio.workflows import WorkflowError, compile_workflow, inspect_workflow

STABLE = "@instance/main/2:4:value"
LEGACY = "child:4:value"


@pytest.fixture
def info():
    return {
        "Source": {"input": {"required": {}}, "output": ["STRING"]},
        "Result": {
            "input": {"required": {
                "caption": ["STRING"],
                "reference": ["STRING", {"forceInput": True}],
                "copies": ["INT", {"min": 1, "max": 5}],
            }},
            "output": [],
            "output_node": True,
        },
    }


@pytest.mark.parametrize("target", [STABLE, LEGACY])
@pytest.mark.parametrize("edit", [None, STABLE, LEGACY])
def test_primitive_style_uses_the_draft_text_for_either_binding(info, target, edit):
    info["Result"]["input"]["required"]["caption"] = ["STRING", {"forceInput": True}]
    child = {
        "id": "child",
        "nodes": [
            {"id": 1, "type": "Result", "widgets_values": [2],
             "inputs": [{"name": "caption", "link": 1}, {"name": "reference", "link": 2}]},
            {"id": 4, "type": "PrimitiveNode", "widgets_values": ["saved"]},
            {"id": 5, "type": "Source"},
        ],
        "links": [[1, 4, 0, 1, 0, "STRING"], [2, 5, 0, 1, 1, "STRING"]],
    }
    graph = {"id": "main", "revision": 3, "nodes": [{"id": 2, "type": "child"}],
             "links": [], "definitions": {"subgraphs": [child]}}
    values = {} if edit is None else {edit: "edited"}
    body = {"workflow": graph, "values": values, "style_bindings": {"prompt": target},
            "styles": [{"id": "frame", "prompt": "frame {prompt}"}, {"id": "ink", "prompt": "ink"}]}
    before = deepcopy(body)
    inspection = inspect_workflow(graph, info, values)
    assert inspection["errors"] == []
    rows = {row["node_id"]: row for row in inspection["bindings"] if row["input_name"] in {"caption", "value"}}
    assert rows["4"]["id"] == STABLE and rows["4"]["aliases"] == [LEGACY]
    assert rows["4"]["resolved"] and rows["4"]["value"] == "saved"
    assert not rows["1"]["resolved"]
    result = rows["1"]["execution_node_id"]
    original = "saved" if edit is None else "edited"
    plain = compile_workflow(graph, info, values)
    assert plain == inspection["prompt"]
    assert plain[result]["inputs"] == {"caption": original, "reference": ["__studio_subgraph__2/5", 0], "copies": 2}

    prompt, effective, changes = prepare_preview(body, info)
    assert body == before
    assert changes["style_bindings"] == {"prompt": STABLE}
    assert changes["styles"]["style_order"] == ["frame", "ink"]
    assert changes["styles"]["unexpanded"]["prompt"] == original
    expanded = f"frame {original}, ink"
    assert changes["styles"]["prompt"] == expanded
    assert effective == {STABLE: expanded}
    expected = deepcopy(plain)
    expected[result]["inputs"]["caption"] = expanded
    assert prompt == expected == compile_workflow(graph, info, effective)

    restored, _, _ = prepare_preview({**body, "styles": []}, info)
    assert restored == plain and body == before


@pytest.fixture(params=["ui", "api"])
def scalar(request, info):
    if request.param == "api":
        graph = {
            "5": {"class_type": "Source", "inputs": {}},
            "1": {"class_type": "Result", "inputs": {"caption": "saved", "reference": ["5", 0], "copies": 2}},
        }
    else:
        graph = {
            "id": "main",
            "nodes": [
                {"id": 5, "type": "Source"},
                {"id": 1, "type": "Result", "widgets_values": ["saved", 2],
                 "inputs": [{"name": "reference", "link": 1}]},
            ],
            "links": [[1, 5, 0, 1, 0, "STRING"]],
        }
    before = deepcopy(graph)
    inspection = inspect_workflow(graph, info)
    assert inspection["errors"] == []
    rows = {row["input_name"]: row for row in inspection["bindings"] if row["node_id"] == "1"}
    assert rows["caption"]["resolved"] and rows["caption"]["schema"]["type"] == "STRING"
    assert rows["copies"]["resolved"] and rows["copies"]["schema"]["type"] == "INT"
    assert not rows["reference"]["resolved"]
    plain = compile_workflow(graph, info)
    assert graph == before and inspection["prompt"] == plain
    assert plain["1"]["inputs"] == {"caption": "saved", "reference": ["5", 0], "copies": 2}
    return graph, {name: row["id"] for name, row in rows.items()}, plain


@pytest.mark.parametrize("caller", ["inspect", "compile", "preview"])
def test_a_scalar_edit_cannot_copy_a_compatible_wire(scalar, info, caller):
    graph, keys, plain = scalar
    wire = deepcopy(plain["1"]["inputs"]["reference"])
    edits = {keys["caption"]: wire, keys["copies"]: 3}
    before = deepcopy((graph, edits))
    if caller == "inspect":
        inspection = inspect_workflow(graph, info, edits)
        assert inspection["prompt"] is None
        assert inspection["errors"]
    elif caller == "compile":
        with pytest.raises(WorkflowError):
            compile_workflow(graph, info, edits)
    else:
        with pytest.raises(WorkflowError):
            prepare_preview({"workflow": graph, "values": edits}, info)
    assert (graph, edits) == before


@pytest.mark.parametrize("value", [[], ["5"], ["5", False], {"text": "draft"}, None],
                         ids=["empty", "short", "boolean-slot", "object", "null"])
def test_malformed_scalar_edits_are_refused(scalar, info, value):
    graph, keys, _ = scalar
    with pytest.raises(WorkflowError):
        compile_workflow(graph, info, {keys["caption"]: value})


def test_typed_edits_leave_the_existing_wire_intact(scalar, info):
    graph, keys, plain = scalar
    edits = {keys["caption"]: "edited", keys["copies"]: 4}
    body = {"workflow": graph, "values": edits}
    before = deepcopy(body)
    expected = deepcopy(plain)
    expected["1"]["inputs"].update(caption="edited", copies=4)
    prompt, effective, _ = prepare_preview(body, info)
    assert prompt == expected == compile_workflow(graph, info, edits)
    assert body == before and effective == edits
    assert prepare_preview({"workflow": graph}, info)[:2] == (plain, {})


def test_connected_inputs_and_integer_validation_stay_strict(scalar, info):
    graph, keys, _ = scalar
    with pytest.raises(WorkflowError, match="connected"):
        compile_workflow(graph, info, {keys["reference"]: "replacement"})
    with pytest.raises(WorkflowError, match="Expected an integer"):
        compile_workflow(graph, info, {keys["caption"]: "edited", keys["copies"]: True})
