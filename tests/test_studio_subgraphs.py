"""Serialized virtual interfaces, separate instances and typed bypass behavior."""
import copy
import json
from pathlib import Path

import pytest

from dgx_monarch.studio.workflows import WorkflowError, compile_workflow, inspect_workflow

INFO = {
    "Text": {"input": {"required": {"text": ["STRING", {"default": ""}]}}, "output": ["STRING"]},
    "Pass": {"input": {"required": {"value": ["STRING", {"forceInput": True}]}}, "output": ["STRING"]},
    "Save": {"input": {"required": {"value": ["STRING", {"forceInput": True}]}}, "output": [], "output_node": True},
}


def workflow():
    child = {"id": "child", "inputNode": {"id": -10}, "outputNode": {"id": -20},
             "inputs": [{"name": "value", "type": "STRING"}], "outputs": [{"name": "value", "type": "STRING"}],
             "nodes": [{"id": 1, "type": "Pass", "inputs": [{"name": "value", "link": 1}]}],
             "links": [{"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 1, "target_slot": 0},
                       {"id": 2, "origin_id": 1, "origin_slot": 0, "target_id": -20, "target_slot": 0}]}
    return {"id": "main", "nodes": [
        {"id": 1, "type": "Text", "widgets_values": ["source"]},
        {"id": 2, "type": "child", "inputs": [{"name": "value", "link": 1}]},
        {"id": 3, "type": "Save", "inputs": [{"name": "value", "link": 2}]},
    ], "links": [[1, 1, 0, 2, 0, "STRING"], [2, 2, 0, 3, 0, "STRING"]],
        "definitions": {"subgraphs": [child]}, "extra": {"frontendVersion": "1.41.13"}}


def test_subgraph_virtual_links_compile_without_mutating_serialization():
    source = workflow()
    before = copy.deepcopy(source)
    prompt = compile_workflow(source, INFO, {"main:1:text": "edited"})
    child_id = prompt["3"]["inputs"]["value"][0]
    assert prompt[child_id] == {"class_type": "Pass", "inputs": {"value": ["1", 0]}}
    assert prompt["1"]["inputs"]["text"] == "edited"
    assert source == before
    assert inspect_workflow(source, INFO)["errors"] == []


def test_nested_and_shared_instances_keep_separate_execution_identities():
    source = workflow()
    child = source["definitions"]["subgraphs"][0]
    # ComfyUI marks an inner socket that is a widget; only such an input saves a value on its instance.
    child["nodes"][0]["inputs"][0]["widget"] = {"name": "value"}
    nested = copy.deepcopy(child)
    nested["id"] = "nested"
    child["nodes"][0]["type"] = "nested"
    source["definitions"]["subgraphs"].append(nested)
    source["nodes"].extend([
        {"id": 4, "type": "child", "inputs": [], "widgets_values": ["other"]},
        {"id": 5, "type": "Save", "inputs": [{"name": "value", "link": 3}]},
    ])
    source["links"].append([3, 4, 0, 5, 0, "STRING"])
    prompt = compile_workflow(source, INFO)
    first, second = prompt["3"]["inputs"]["value"][0], prompt["5"]["inputs"]["value"][0]
    assert first != second
    assert prompt[first]["inputs"]["value"] == ["1", 0]
    assert prompt[second]["inputs"]["value"] == "other"


@pytest.mark.parametrize("wired", [(1,), (0,), (0, 1), ()])
def test_two_inputs_of_one_name_each_take_their_own_wire(wired):
    """A wire on the second socket went to both inner inputs, and one on the first too."""
    info = {**INFO, "Two": {"input": {"required": {}, "optional": {
        name: ["STRING", {"forceInput": True}] for name in ("a", "b")}}, "output": ["STRING"]}}
    source = workflow()
    child = source["definitions"]["subgraphs"][0]
    child["inputs"].append({"name": "value", "type": "STRING"})
    child["nodes"] = [{"id": 1, "type": "Two", "inputs": [{"name": "a", "link": 1}, {"name": "b", "link": 3}]}]
    child["links"].append({"id": 3, "origin_id": -10, "origin_slot": 1, "target_id": 1, "target_slot": 1})
    source["nodes"].insert(1, {"id": 4, "type": "Text", "widgets_values": ["second"]})
    source["nodes"][2]["inputs"] = [{"name": "value", "link": [1, 3][slot] if slot in wired else None} for slot in (0, 1)]
    source["links"] = [[2, 2, 0, 3, 0, "STRING"],
                       *([[1, 1, 0, 2, 0, "STRING"], [3, 4, 0, 2, 1, "STRING"]][slot] for slot in wired)]
    prompt = compile_workflow(source, info)
    inner = prompt[prompt["3"]["inputs"]["value"][0]]
    assert inner["inputs"] == {"ab"[slot]: [["1", "4"][slot], 0] for slot in wired}


@pytest.mark.parametrize("names", [("x", "y"), ("x", "x")])
@pytest.mark.parametrize("mode", [0, 4])
def test_a_subgraph_with_two_inputs_hands_each_output_its_own_wire(names, mode):
    """Bypassed, both outputs took the wire of the first input when the two had one name."""
    info = {**INFO, "Two": {"input": {"required": {name: ["STRING", {"forceInput": True}] for name in ("a", "b")}},
                            "output": [], "output_node": True}}
    sockets = [{"name": name, "type": "STRING"} for name in names]
    outputs = [{"name": name, "type": "STRING"} for name in ("o", "p")]
    prompt = compile_workflow({
        "id": "main",
        "nodes": [{"id": 1, "type": "Text", "widgets_values": ["one"]}, {"id": 2, "type": "Text", "widgets_values": ["two"]},
                  {"id": 3, "type": "child", "mode": mode, "outputs": outputs,
                   "inputs": [{**socket, "link": link} for link, socket in enumerate(sockets, 1)]},
                  {"id": 4, "type": "Two", "inputs": [{"name": "a", "link": 3}, {"name": "b", "link": 4}]}],
        "links": [[1, 1, 0, 3, 0, "STRING"], [2, 2, 0, 3, 1, "STRING"], [3, 3, 0, 4, 0, "STRING"], [4, 3, 1, 4, 1, "STRING"]],
        "definitions": {"subgraphs": [{
            "id": "child", "nodes": [], "inputNode": {"id": -10}, "outputNode": {"id": -20}, "inputs": sockets, "outputs": outputs,
            "links": [{"id": slot + 1, "origin_id": -10, "origin_slot": slot, "target_id": -20, "target_slot": slot}
                      for slot in (0, 1)]}]},
    }, info)
    assert prompt["4"]["inputs"] == {"a": ["1", 0], "b": ["2", 0]}


def test_missing_output_and_recursive_definition_refuse():
    source = workflow()
    source["definitions"]["subgraphs"][0]["links"].pop()
    with pytest.raises(WorkflowError, match="exactly one source"):
        compile_workflow(source, INFO)
    source = workflow()
    source["definitions"]["subgraphs"][0]["nodes"][0]["type"] = "child"
    with pytest.raises(WorkflowError, match="Recursive"):
        compile_workflow(source, INFO)


def test_promoted_typed_value_and_shared_definition_edit_refusal():
    source = workflow()
    child = source["definitions"]["subgraphs"][0]
    child["nodes"][0] = {"id": 1, "type": "Text", "widgets_values": ["default"]}
    child["links"].pop(0)
    source["nodes"][1].update(properties={"proxyWidgets": [["1", "text"]]}, widgets_values=["promoted"])
    assert compile_workflow(source, INFO)["__studio_subgraph__2/1"]["inputs"]["text"] == "promoted"
    source["nodes"].append({"id": 4, "type": "child"})
    with pytest.raises(WorkflowError, match="ambiguous"):
        compile_workflow(source, INFO, {"child:1:text": "both?"})
    child["id"] = "child:encoded"
    for node in source["nodes"]:
        if node["type"] == "child":
            node["type"] = child["id"]
    with pytest.raises(WorkflowError, match="ambiguous"):
        compile_workflow(source, INFO, {"child:encoded:1:text": "both?"})


def test_unambiguous_bypass_resolves_while_muted_dependency_refuses():
    source = workflow()
    source["definitions"]["subgraphs"][0]["nodes"].append(
        {"id": 9, "type": "Save", "inputs": [{"name": "value", "link": 3}]})
    source["definitions"]["subgraphs"][0]["links"].append([3, 1, 0, 9, 0, "STRING"])
    source["nodes"][1].update(mode=4, outputs=[{"type": "STRING"}])
    source["nodes"][1]["inputs"][0]["type"] = "STRING"
    prompt = compile_workflow(source, INFO)
    assert prompt["3"]["inputs"]["value"] == ["1", 0]
    assert not any(key.startswith("__studio_subgraph__") for key in prompt)
    source["nodes"][1]["mode"] = 2
    with pytest.raises(WorkflowError, match="muted"):
        compile_workflow(source, INFO)


def promoted_workflow():
    source = workflow()
    child = source["definitions"]["subgraphs"][0]
    child["nodes"][0] = {"id": 1, "type": "Text", "widgets_values": ["default"]}
    child["links"].pop(0)
    source["nodes"][1].update(properties={"proxyWidgets": [["1", "text"]]}, widgets_values=["first"])
    source["nodes"].extend([
        {"id": "4/a:b", "type": "child", "properties": {"proxyWidgets": [["1", "text"]]}, "widgets_values": ["second"]},
        {"id": 5, "type": "Save", "inputs": [{"name": "value", "link": 3}]},
    ])
    source["links"].append([3, "4/a:b", 0, 5, 0, "STRING"])
    return source


def test_shared_instances_project_distinct_editable_binding_ids_and_preserve_source():
    source = promoted_workflow()
    before = copy.deepcopy(source)
    inspected = inspect_workflow(source, INFO)
    rows = {tuple(row["instance_path"]): row for row in inspected["bindings"] if row["graph_id"] == "child"}
    first, second = rows[("2",)], rows[("4/a:b",)]
    assert first["id"] != second["id"] and not first["aliases"] and not second["aliases"]
    assert second["id"] == "@instance/main/4%2Fa%3Ab:1:text"
    assert (first["value"], second["value"]) == ("first", "second")
    prompt = compile_workflow(source, INFO, {second["id"]: "changed"})
    assert prompt[first["execution_node_id"]]["inputs"]["text"] == "first"
    assert prompt[second["execution_node_id"]]["inputs"]["text"] == "changed"
    source["extra"]["linearData"] = {"inputs": [[second["id"], "text"]]}
    assert not inspect_workflow(source, INFO)["errors"]
    source["extra"].pop("linearData")
    assert source == before


def test_nested_promoted_values_follow_explicit_widget_mapping_per_instance():
    source = promoted_workflow()
    child = source["definitions"]["subgraphs"][0]
    leaf = copy.deepcopy(child)
    leaf["id"] = "leaf"
    child["nodes"][0] = {"id": 1, "type": "leaf", "properties": {"proxyWidgets": [["1", "text"]]},
                         "widgets_values": ["inner default"]}
    source["definitions"]["subgraphs"].append(leaf)
    inspection = inspect_workflow(source, INFO)
    assert not inspection["errors"]
    rows = {tuple(row["instance_path"]): row for row in inspection["bindings"] if row["graph_id"] == "leaf"}
    first, second = rows[("2", "1")], rows[("4/a:b", "1")]
    assert (first["value"], second["value"]) == ("first", "second")
    prompt = compile_workflow(source, INFO, {first["id"]: "explicit"})
    assert prompt[first["execution_node_id"]]["inputs"]["text"] == "explicit"
    assert prompt[second["execution_node_id"]]["inputs"]["text"] == "second"
    source["extra"]["linearData"] = {"inputs": [["2:1:1", "text"]]}
    assert next(row for row in inspect_workflow(source, INFO)["bindings"] if row["id"] == first["id"])["prominent"]
    child["nodes"][0]["properties"]["proxyWidgets"].append(["9", "text"])
    child["nodes"][0]["widgets_values"].append("ambiguous")
    with pytest.raises(WorkflowError, match=r"missing node|matching widget"):
        compile_workflow(source, INFO)


def test_unique_legacy_alias_still_works_and_duplicate_alias_edits_refuse():
    source = promoted_workflow()
    source["nodes"] = source["nodes"][:3]
    source["links"].pop()
    row = next(row for row in inspect_workflow(source, INFO)["bindings"] if row["graph_id"] == "child")
    assert row["aliases"] == ["child:1:text"]
    assert compile_workflow(source, INFO, {"child:1:text": "legacy"})[row["execution_node_id"]]["inputs"]["text"] == "legacy"
    with pytest.raises(WorkflowError, match="Both instance and legacy"):
        compile_workflow(source, INFO, {"child:1:text": "one", row["id"]: "two"})


def test_styles_apply_to_one_nested_instance_after_legacy_alias_edits():
    from dgx_monarch.studio.preview_drafts import prepare_preview

    source = promoted_workflow()
    source["nodes"] = source["nodes"][:3]
    source["links"].pop()
    row = next(row for row in inspect_workflow(source, INFO)["bindings"] if row["graph_id"] == "child")
    prompt, values, effective = prepare_preview({"workflow": source, "values": {"child:1:text": "draft"},
                                                "styles": [{"id": "paint", "prompt": "painted {prompt}"}],
                                                "style_bindings": {"prompt": row["id"]}}, INFO)
    assert prompt[row["execution_node_id"]]["inputs"]["text"] == "painted draft"
    assert values[row["id"]] == "painted draft" and "child:1:text" not in values
    assert effective["styles"]["unexpanded"]["prompt"] == "draft"


def test_duplicate_promoted_targets_refuse_instead_of_last_write_wins():
    source = promoted_workflow()
    source["nodes"][1]["properties"]["proxyWidgets"].append(["1", "text"])
    source["nodes"][1]["widgets_values"].append("different")
    with pytest.raises(WorkflowError, match="more than one value"):
        compile_workflow(source, INFO)


def test_style_roles_cannot_alias_the_same_subgraph_input():
    from dgx_monarch.studio.contracts import StudioError
    from dgx_monarch.studio.preview_drafts import prepare_preview

    source = promoted_workflow()
    source["nodes"] = source["nodes"][:3]
    source["links"].pop()
    row = next(row for row in inspect_workflow(source, INFO)["bindings"] if row["graph_id"] == "child")
    with pytest.raises(StudioError, match="distinct input bindings"):
        prepare_preview({"workflow": source, "styles": [
            {"id": "paint", "prompt": "painted {prompt}", "negative_prompt": "blur"}],
            "style_bindings": {"prompt": row["id"], "negative_prompt": row["aliases"][0]}}, INFO)


def test_distinct_legacy_style_targets_normalize_without_losing_edits():
    from dgx_monarch.studio.preview_drafts import prepare_preview

    source = promoted_workflow()
    source["nodes"] = source["nodes"][:3]
    source["links"].pop()
    child = source["definitions"]["subgraphs"][0]
    child["nodes"].append({"id": 2, "type": "Text", "widgets_values": ["negative"]})
    rows = {row["node_id"]: row for row in inspect_workflow(source, INFO)["bindings"] if row["graph_id"] == "child"}
    prompt, values, effective = prepare_preview({"workflow": source,
        "values": {rows["1"]["id"]: "draft", rows["2"]["aliases"][0]: "noise"},
        "styles": [{"id": "paint", "prompt": "painted {prompt}", "negative_prompt": "blur"}],
        "style_bindings": {"prompt": rows["1"]["aliases"][0], "negative_prompt": rows["2"]["aliases"][0]}}, INFO)
    assert prompt[rows["1"]["execution_node_id"]]["inputs"]["text"] == "painted draft"
    assert prompt[rows["2"]["execution_node_id"]]["inputs"]["text"] == "noise, blur"
    assert values == {rows["1"]["id"]: "painted draft", rows["2"]["id"]: "noise, blur"}
    assert effective["style_bindings"] == {"prompt": rows["1"]["id"], "negative_prompt": rows["2"]["id"]}


def _recorded_media_workflow():
    """A subgraph holding an upload loader and a SaveVideo, as frontend 1.55 saves them."""
    upload = {"name": "upload", "type": "IMAGEUPLOAD", "widget": {"name": "upload"}, "link": None}
    child = {"id": "media", "inputNode": {"id": -10}, "outputNode": {"id": -20}, "inputs": [],
             "outputs": [{"name": "IMAGE", "type": "IMAGE"}],
             "nodes": [{"id": 1, "type": "LoadImage", "widgets_values": ["example.png", "image"], "inputs": [upload]},
                       {"id": 2, "type": "LoadVideo", "widgets_values": ["wan_animate2_driving.mp4", "image"]},
                       {"id": 3, "type": "SaveVideo", "widgets_values": ["clip", "mp4", "h264"],
                        "inputs": [{"name": "video", "type": "VIDEO", "link": 2}]}],
             "links": [{"id": 1, "origin_id": 1, "origin_slot": 0, "target_id": -20, "target_slot": 0},
                       {"id": 2, "origin_id": 2, "origin_slot": 0, "target_id": 3, "target_slot": 0}]}
    return {"id": "main", "nodes": [
        {"id": 2, "type": "media", "inputs": [], "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [1]}]},
        {"id": 3, "type": "SaveImage", "widgets_values": ["out"], "inputs": [{"name": "images", "link": 1}]},
    ], "links": [[1, 2, 0, 3, 0, "IMAGE"]], "definitions": {"subgraphs": [child]}, "extra": {}}


def test_subgraph_upload_slots_and_dynamic_combos_follow_the_recorded_schema():
    info = json.loads((Path(__file__).parent / "fixtures/studio/object_info_bundled.json").read_text())
    source = _recorded_media_workflow()
    prompt = compile_workflow(source, info)
    image, save = prompt["__studio_subgraph__2/1"], prompt["__studio_subgraph__2/3"]
    assert image == {"class_type": "LoadImage", "inputs": {"image": "example.png"}}
    assert prompt["3"]["inputs"]["images"] == ["__studio_subgraph__2/1", 0]
    assert (save["inputs"]["format"], save["inputs"]["format.codec"], save["inputs"]["format.codec.encoding"]) == (
        "mp4", "h264", "auto")
    edited = compile_workflow(source, info, {"media:3:format": "webm", "media:3:format.codec": "av1"})
    assert {key: value for key, value in edited["__studio_subgraph__2/3"]["inputs"].items()
            if key.startswith("format")} == {"format": "webm", "format.codec": "av1", "format.codec.encoding": "auto"}
    source["definitions"]["subgraphs"][0]["nodes"][0]["inputs"].append(
        {"name": "extension_only", "type": "IMAGE", "link": 3})
    source["definitions"]["subgraphs"][0]["links"].append(
        {"id": 3, "origin_id": 1, "origin_slot": 0, "target_id": 1, "target_slot": 1})
    with pytest.raises(WorkflowError, match="unsupported subgraph input sockets"):
        compile_workflow(source, info)


OPTIONS = [{"key": "plain", "inputs": {}}, {"key": "spaced", "inputs": {"required": {"gap": ["INT", {"default": 1}]}}},
           {"key": "masked", "inputs": {"optional": {"mask": ["MASK", {}]}}},
           {"key": "wide", "inputs": {"required": {"gap": ["INT", {"default": 9}]}}}]
WIDE = {
    "Encode": {"input": {"required": {"prompt": ["STRING", {}], "negative": ["STRING", {}]},
                         "optional": {"system_prompt": ["STRING", {"forceInput": True}]}}, "output": ["STRING"]},
    "Size": {"input": {"required": {"width": ["INT", {"default": 64}], "height": ["INT", {"default": 64}]},
                       "optional": {"count": ["INT", {"forceInput": True}]}}, "output": ["STRING"]},
    "Boxed": {"input": {"required": {"width": ["INT", {}]},
                        "optional": {"box": ["BOUNDING_BOX", {"forceInput": True, "default": {"x": 0}}]}},
              "output": ["STRING"]},
    "Choice": {"input": {"required": {"mode": ["COMFY_DYNAMICCOMBO_V3", {"options": OPTIONS}], "text": ["STRING", {}]}},
               "output": ["STRING"]},
    "Seeded": {"input": {"required": {"text": ["STRING", {}], "seed": ["INT", {}], "model": [["a", "b"]]}},
               "output": ["STRING"]},
    "Number": {"input": {"required": {"value": ["INT", {}]}}, "output": ["INT"]},
    "Shape": {"input": {"required": {"ratio": [["16:9", "1:1"]]}}, "output": ["STRING"]},
    **INFO,
}
WIDGETS = {"Encode": ("prompt", "negative"), "Size": ("width", "height"), "Choice": ("mode", "text"),
           "Seeded": ("text", "seed", "model"), "Text": ("text",), "Shape": ("ratio",), "Boxed": ("width",),
           "ResizeImageMaskNode": ("resize_type", "resize_type.width", "resize_type.height")}
INSIDE = "__studio_subgraph__2/1"


def instance(kind, interface, saved, **host):
    """A workflow with one instance, node 2, whose interface inputs feed the same inputs of inner node 1.

    The sockets are marked as ComfyUI saves them: ``widget`` on a widget, nothing on a plain socket.
    """
    sockets = [{"name": name, "link": 10 + slot, **({"widget": {"name": name}} if name in WIDGETS[kind] else {})}
               for slot, name in enumerate(interface)]
    child = {"id": "child", "inputNode": {"id": -10}, "outputNode": {"id": -20},
             "inputs": [{"name": name, "type": "STRING"} for name in interface],
             "outputs": [{"name": "out", "type": "STRING"}],
             "nodes": [{"id": 1, "type": kind, "inputs": sockets, "widgets_values": saved}],
             "links": [*([10 + slot, -10, slot, 1, slot, "STRING"] for slot in range(len(interface))),
                       [50, 1, 0, -20, 0, "STRING"]]}
    return {"id": "main", "nodes": [{"id": 2, "type": "child", "inputs": [], **host},
                                    {"id": 3, "type": "Save", "inputs": [{"name": "value", "link": 2}]}],
            "links": [[2, 2, 0, 3, 0, "STRING"]], "definitions": {"subgraphs": [child]}}


def test_a_socket_only_input_ahead_of_the_widgets_shifts_no_saved_value():
    source = instance("Encode", ["system_prompt", "prompt", "negative"], ["old prompt", "old negative"],
                      widgets_values=["my prompt", "my negative"])
    assert inspect_workflow(source, WIDE)["errors"] == []
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"prompt": "my prompt", "negative": "my negative"}


def test_a_wired_socket_only_input_shifts_no_saved_value():
    source = instance("Size", ["count", "width", "height"], [512, 512], widgets_values=[1280, 720])
    source["nodes"].append({"id": 4, "type": "Number", "widgets_values": [9]})
    source["nodes"][0]["inputs"] = [{"name": "count", "link": 3}]
    source["links"].append([3, 4, 0, 2, 0, "INT"])
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"width": 1280, "height": 720, "count": ["4", 0]}


@pytest.mark.parametrize(("saved", "mode", "inputs"), [
    (["plain", "inner"], "plain", {"mode": "plain", "text": "host"}),
    (["spaced", 7, "inner"], "spaced", {"mode": "spaced", "mode.gap": 7, "text": "host"}),
    (["spaced", 7, "inner"], "plain", {"mode": "plain", "text": "host"}),
    (["spaced", 7, "inner"], "wide", {"mode": "wide", "mode.gap": 7, "text": "host"}),
    (["spaced"], "wide", {"mode": "wide", "mode.gap": 1, "text": "host"})])
def test_a_dynamic_choice_on_the_interface_holds_a_value_and_selects_its_inputs(saved, mode, inputs):
    source = instance("Choice", ["mode", "text"], saved, widgets_values=[mode, "host"])
    source["definitions"]["subgraphs"][0]["inputs"][0]["type"] = "COMFY_DYNAMICCOMBO_V3"
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == inputs


@pytest.mark.parametrize("saved", [["plain", "inner"], []])
def test_a_choice_held_by_an_instance_adds_no_default_to_the_inner_node(saved):
    """The inner node keeps the inputs of its own choice, so ComfyUI refuses the prompt for the missing one."""
    source = instance("Choice", ["mode", "text"], saved, widgets_values=["spaced", "host"])
    missing = f"Required input is missing: {INSIDE}.mode.gap"
    with pytest.raises(WorkflowError, match=missing):
        compile_workflow(source, WIDE)
    assert inspect_workflow(source, WIDE)["errors"] == [missing]


def test_an_inner_node_without_saved_values_has_the_defaults_of_its_first_choice():
    info = {**WIDE, "Choice": copy.deepcopy(WIDE["Choice"])}
    info["Choice"]["input"]["required"]["mode"][1]["options"].reverse()
    source = instance("Choice", ["mode", "text"], [], widgets_values=["wide", "host"])
    assert compile_workflow(source, info)[INSIDE]["inputs"] == {"mode": "wide", "mode.gap": 9, "text": "host"}


def test_an_edited_choice_on_the_inner_node_gets_the_default_of_its_new_input():
    source = instance("Choice", ["text"], ["plain", "inner"], widgets_values=["host"])
    prompt = compile_workflow(source, WIDE, {"child:1:mode": "spaced"})
    assert prompt[INSIDE]["inputs"] == {"mode": "spaced", "mode.gap": 1, "text": "host"}


def resize_instance(choice):
    """Resize Image/Mask saved as "scale dimensions" inside, with that choice's width and height on the interface."""
    info = json.loads((Path(__file__).parent / "fixtures/studio/object_info_bundled.json").read_text())
    source = instance("ResizeImageMaskNode", ["input", "resize_type", "resize_type.width", "resize_type.height"],
                      ["scale dimensions", 512, 512, "center", "area"], widgets_values=[choice, 800, 600],
                      inputs=[{"name": "input", "link": 3}])
    source["nodes"].append({"id": 4, "type": "LoadImage", "widgets_values": ["example.png", "image"]})
    source["links"].append([3, 4, 0, 2, 0, "IMAGE"])
    return source, {**info, "Save": INFO["Save"], "Number": WIDE["Number"], "Text": INFO["Text"]}


@pytest.mark.parametrize(("choice", "sizes"), [
    ("scale width", {"resize_type.width": 800}), ("scale height", {"resize_type.height": 600}),
    ("scale dimensions", {"resize_type.width": 800, "resize_type.height": 600, "resize_type.crop": "center"})])
def test_a_shown_input_the_new_choice_does_not_have_is_left_out(choice, sizes):
    """The page sends the value anyway, and ComfyUI drops a plain value that the chosen option does not declare."""
    source, info = resize_instance(choice)
    assert inspect_workflow(source, info)["errors"] == []
    assert compile_workflow(source, info)[INSIDE]["inputs"] == {
        "input": ["4", 0], "resize_type": choice, **sizes, "scale_method": "area"}


def resize_inside(wired=False, **host):
    """Resize Image/Mask as stock blueprints hold it: its width and height come from outside the node, its choice does not.

    They come from the interface, or with ``wired`` from another node of the subgraph.
    """
    source, info = resize_instance("scale dimensions")
    child = instance("ResizeImageMaskNode", ["input", "resize_type.width", "resize_type.height"],
                     ["scale dimensions", 512, 512, "center", "area"])["definitions"]["subgraphs"][0]
    source["definitions"]["subgraphs"][0] = child
    source["nodes"][0].update(widgets_values=[800, 600], **host)
    if wired:
        del child["inputs"][1:]
        child["nodes"].append({"id": 5, "type": "Number", "widgets_values": [640]})
        child["links"][1:3] = [[11, 5, 0, 1, 1, "INT"], [12, 5, 0, 1, 2, "INT"]]
        source["nodes"][0]["widgets_values"] = []
    return source, info


@pytest.mark.parametrize(("choice", "sizes"), [
    ("scale width", {"resize_type.width": 800}), ("scale height", {"resize_type.height": 600}),
    ("scale by multiplier", {"resize_type.multiplier": 1.0})])
@pytest.mark.parametrize("wired", [False, True])
def test_another_choice_picked_in_studio_drops_the_inputs_of_the_saved_one(choice, sizes, wired):
    """Picked on the node inside, another choice takes the old one's inputs off, and in ComfyUI their wires go too."""
    source, info = resize_inside(wired)
    if wired:
        sizes = {name: ["__studio_subgraph__2/5", 0] if value in (800, 600) else value for name, value in sizes.items()}
    before = copy.deepcopy(source)
    edits = {"child:1:resize_type": choice}
    inspected = inspect_workflow(source, info, edits)
    assert inspected["errors"] == []
    shown = {row["input_name"]: row["resolved"] for row in inspected["bindings"] if row["node_id"] == "1"}
    assert shown == {"resize_type": True, "scale_method": True, **{name: name.endswith("multiplier") for name in sizes}}
    assert compile_workflow(source, info, edits)[INSIDE]["inputs"] == {
        "input": ["4", 0], "resize_type": choice, **sizes, "scale_method": "area"}
    assert source == before


@pytest.mark.parametrize("edits", [{}, {"child:1:scale_method": "lanczos"}])
def test_an_older_list_with_another_choice_still_refuses_the_inputs_of_the_saved_one(edits):
    """The list changes no socket of the node inside, so ComfyUI would miss the new choice's input. Only an edit of the choice does."""
    source, info = resize_inside(properties={"proxyWidgets": [["1", "resize_type"]]})
    source["nodes"][0]["widgets_values"] = ["scale by multiplier"]
    with pytest.raises(WorkflowError, match=f"unsupported subgraph input sockets: {INSIDE}.resize_type.width"):
        compile_workflow(source, info, edits)
    prompt = compile_workflow(source, info, {**edits, "child:1:resize_type": "scale width"})
    assert prompt[INSIDE]["inputs"]["resize_type.width"] == 512


SUB = ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": key, "inputs": {"required": dict(inputs)}} for key, inputs in (
    ("x", {"k": ["INT", {}]}), ("y", {"k": ["INT", {}]}), ("z", {}))]}]
NESTED = {**WIDE, "Choice": {"input": {"required": {"mode": ["COMFY_DYNAMICCOMBO_V3", {"options": [
    {"key": "a", "inputs": {"required": {"sub": SUB}}}, {"key": "b", "inputs": {}}]}]}}, "output": ["STRING"]}}


@pytest.mark.parametrize(("edits", "inputs"), [
    ({}, {"mode": "a", "mode.sub": "x", "mode.sub.k": ["4", 0]}),
    ({"child:1:mode.sub": "y"}, {"mode": "a", "mode.sub": "y", "mode.sub.k": ["4", 0]}),
    ({"child:1:mode.sub": "z"}, {"mode": "a", "mode.sub": "z"}),
    ({"child:1:mode": "b"}, {"mode": "b"})])
def test_an_edit_of_either_of_two_nested_choices_drops_only_what_belongs_to_it(edits, inputs):
    source = instance("Choice", ["mode.sub.k"], ["a", "x", 7], inputs=[{"name": "mode.sub.k", "link": 3}])
    source["nodes"].append({"id": 4, "type": "Number", "widgets_values": [9]})
    source["links"].append([3, 4, 0, 2, 0, "INT"])
    assert compile_workflow(source, NESTED, edits)[INSIDE]["inputs"] == inputs


def test_a_new_choice_names_its_missing_input_when_inputs_of_the_old_one_are_shown():
    source, info = resize_instance("scale by multiplier")
    with pytest.raises(WorkflowError, match=f"Required input is missing: {INSIDE}.resize_type.multiplier"):
        compile_workflow(source, info)


def test_a_shown_socket_the_new_choice_does_not_have_may_stay_empty():
    source = instance("Choice", ["mode", "text", "mode.mask"], ["masked", "inner"], widgets_values=["plain", "host"])
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"mode": "plain", "text": "host"}


@pytest.mark.parametrize(("wired", "kind"), [("resize_type.height", "Number"), ("resize_type", "Text")])
def test_a_wire_on_an_input_the_choice_does_not_have_refuses_and_names_it(wired, kind):
    """ComfyUI hands a wire to the node even when its choice has no such input, and Resize Image/Mask fails on it."""
    source, info = resize_instance("scale width")
    source["nodes"].append({"id": 5, "type": kind, "widgets_values": [640 if kind == "Number" else "scale width"]})
    source["nodes"][0]["inputs"].append({"name": wired, "link": 4})
    source["links"].append([4, 5, 0, 2, 1, "INT"])
    with pytest.raises(WorkflowError, match=f"unsupported subgraph input sockets: {INSIDE}.resize_type"):
        compile_workflow(source, info)


def test_a_wired_choice_inside_another_choice_keeps_its_inputs_from_being_dropped():
    """Only the wire decides which inputs the inner choice has, so a value for one of them is never left out."""
    inner = [{"key": "p", "inputs": {"required": {"x": ["INT", {"default": 1}]}}}, {"key": "q", "inputs": {}}]
    options = [{"key": "a", "inputs": {"required": {"sub": ["COMFY_DYNAMICCOMBO_V3", {"options": inner}]}}},
               {"key": "b", "inputs": {}}]
    info = {**WIDE, "Choice": {"input": {"required": {
        "mode": ["COMFY_DYNAMICCOMBO_V3", {"options": options}], "text": ["STRING", {}]}}, "output": ["STRING"]}}
    source = instance("Choice", ["mode.sub", "mode.sub.x"], ["a", "p", 5, "inner"], widgets_values=["q", 7],
                      inputs=[{"name": "mode.sub", "link": 4}])
    for socket in source["definitions"]["subgraphs"][0]["nodes"][0]["inputs"]:
        socket["widget"] = {"name": socket["name"]}
    source["nodes"].append({"id": 5, "type": "Text", "widgets_values": ["q"]})
    source["links"].append([4, 5, 0, 2, 0, "STRING"])
    with pytest.raises(WorkflowError, match=f"unsupported subgraph input sockets: .*{INSIDE}.mode.sub.x"):
        compile_workflow(source, info)


def nested_instance(**host):
    """Instance 2 of an outer graph passes its three inputs to instance 1 of ``child``, which feeds an Encode."""
    source = instance("Encode", ["system_prompt", "prompt", "negative"], ["old prompt", "old negative"], **host)
    child = source["definitions"]["subgraphs"][0]
    outer = copy.deepcopy(child)
    outer["id"] = source["nodes"][0]["type"] = "outer"
    outer["nodes"][0].update(type="child", widgets_values=["middle prompt", "middle negative"])
    for socket in outer["nodes"][0]["inputs"]:
        socket.pop("widget", None)  # Many saved instances leave the mark out on their own sockets.
    source["definitions"]["subgraphs"].append(outer)
    return source


def test_the_widget_count_follows_nested_instances():
    leaf = INSIDE + "/1"
    prompt = compile_workflow(nested_instance(widgets_values=["my prompt", "my negative"]), WIDE)
    assert prompt[leaf]["inputs"] == {"prompt": "my prompt", "negative": "my negative"}
    prompt = compile_workflow(nested_instance(), WIDE)
    assert prompt[leaf]["inputs"] == {"prompt": "middle prompt", "negative": "middle negative"}


@pytest.mark.parametrize("values", [["one"], ["one", "two", "three"]])
def test_saved_values_that_do_not_fit_the_widgets_refuse_and_name_the_instance(values):
    source = instance("Encode", ["system_prompt", "prompt", "negative"], ["a", "b"], widgets_values=values)
    message = f"Subgraph node 2: {len(values)} saved widget values do not match its 2 widgets"
    with pytest.raises(WorkflowError, match=message):
        compile_workflow(source, WIDE)
    assert inspect_workflow(source, WIDE)["errors"][0].startswith(message)


def test_values_saved_by_name_reach_the_widget_they_name():
    source = instance("Encode", ["system_prompt", "prompt", "negative"], ["a", "b"], widgets_values={"negative": "named"})
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"prompt": "a", "negative": "named"}
    source["nodes"][0]["widgets_values"] = {"system_prompt": "no widget holds this"}
    with pytest.raises(WorkflowError, match=r"Subgraph node 2: Unknown named widgets: \['system_prompt'\]"):
        compile_workflow(source, WIDE)


def test_a_saved_list_cannot_forge_a_wire_through_an_instance():
    source = instance("Text", ["text"], ["inner"], widgets_values=[["4", 0]])
    source["nodes"].append({"id": 4, "type": "Text", "widgets_values": ["elsewhere"]})
    with pytest.raises(WorkflowError, match="cannot supply a link"):
        compile_workflow(source, WIDE)


@pytest.mark.parametrize("values", [[], None, [None]])
def test_an_instance_without_a_saved_value_keeps_the_inner_one(values):
    source = promoted_workflow()
    source["nodes"][1]["widgets_values"] = values
    inspected = inspect_workflow(source, INFO)
    assert inspected["errors"] == []
    rows = {tuple(row["instance_path"]): row for row in inspected["bindings"] if row["graph_id"] == "child"}
    assert (rows[("2",)]["value"], rows[("4/a:b",)]["value"]) == ("default", "second")
    assert compile_workflow(source, INFO)[INSIDE]["inputs"]["text"] == "default"


# The order and the gaps of a stock blueprint: its values follow this list, and null marks a widget whose value is inside.
PROXIES = [["-1", "text"], ["1", "seed"], ["1", "control_after_generate"], ["7", "$$canvas-image-preview"], ["-1", "model"]]


@pytest.mark.parametrize(("values", "expected"), [
    (["host", None, None, None, "b"], {"text": "host", "seed": 5, "model": "b"}),
    (["host", 8, "fixed"], {"text": "host", "seed": 8, "model": "a"}),
    (["host", 8, "fixed", "preview", "b"], {"text": "host", "seed": 8, "model": "b"}),
    ([], {"text": "inner", "seed": 5, "model": "a"}),
])
def test_values_of_the_older_widget_list_follow_its_order(values, expected):
    source = instance("Seeded", ["model", "text"], ["inner", 5, "randomize", "a"],
                      properties={"proxyWidgets": PROXIES}, widgets_values=values)
    assert inspect_workflow(source, WIDE)["errors"] == []
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == expected


def test_the_older_list_may_name_the_inner_widget_an_interface_input_feeds():
    host = {"properties": {"proxyWidgets": [["1", "negative"], ["1", "prompt"]]}, "widgets_values": ["no", "yes"]}
    source = instance("Encode", ["prompt", "negative"], ["old prompt", "old negative"], **host)
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"prompt": "yes", "negative": "no"}
    source["nodes"][0]["properties"]["proxyWidgets"][0] = ["-1", "prompt"]
    with pytest.raises(WorkflowError, match="Subgraph node 2: Promoted widgets map more than one value"):
        compile_workflow(source, WIDE)
    nested = nested_instance(properties={"proxyWidgets": [["1", "prompt"]]}, widgets_values=["outer"])
    assert compile_workflow(nested, WIDE)[INSIDE + "/1"]["inputs"] == {"prompt": "outer", "negative": "middle negative"}


def test_the_older_list_may_name_a_widget_of_a_nested_instance():
    source = nested_instance(properties={"proxyWidgets": [["1", "prompt"]]}, widgets_values=["outer"])
    outer = source["definitions"]["subgraphs"][1]
    outer["nodes"][0]["inputs"][1]["link"] = None
    outer["links"] = [link for link in outer["links"] if link[0] != 11]
    assert compile_workflow(source, WIDE)[INSIDE + "/1"]["inputs"] == {"prompt": "outer", "negative": "middle negative"}
    source["nodes"][0]["properties"]["proxyWidgets"] = [["1", "prompt", "1"]]
    with pytest.raises(WorkflowError, match="Subgraph node 2: Nested promoted widget requires one explicit"):
        compile_workflow(source, WIDE)


def test_a_value_the_older_list_gives_a_muted_node_is_not_read():
    source = instance("Encode", ["negative"], ["old prompt", "old negative"],
                      properties={"proxyWidgets": [["4", "anything"], ["1", "prompt"]]}, widgets_values=["unread", "mine"])
    source["definitions"]["subgraphs"][0]["nodes"].append({"id": 4, "type": "NotInstalled", "mode": 2})
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"prompt": "mine", "negative": "old negative"}


@pytest.mark.parametrize(("proxies", "values", "reason"), [
    ([["1", "prompt"]], ["one", "two"], "explicit, ordered typed mapping; open and save the workflow again"),
    ([["-1", "gone"]], ["one"], "missing subgraph input"),
    ([["9", "prompt"]], ["one"], "missing node"),
    ([["1"]], [], "Malformed promoted widget identity"),
])
def test_an_older_list_that_cannot_be_read_names_the_instance(proxies, values, reason):
    source = instance("Encode", ["prompt", "negative"], ["a", "b"], properties={"proxyWidgets": proxies},
                      widgets_values=values)
    with pytest.raises(WorkflowError, match="Subgraph node 2: .*" + reason):
        compile_workflow(source, WIDE)


def test_one_shown_value_reaches_everything_its_input_feeds():
    """ComfyUI draws one widget for the input, from the first inner widget, and sends its value to every target."""
    source = instance("Text", ["text"], ["first"])
    child = source["definitions"]["subgraphs"][0]
    child["nodes"].extend([
        {"id": 5, "type": "Text", "widgets_values": ["stale"],
         "inputs": [{"name": "text", "link": 20, "widget": {"name": "text"}}]},
        {"id": 6, "type": "Save", "inputs": [{"name": "value", "link": 21}]}])
    child["links"][:0] = [[20, -10, 0, 5, 0, "STRING"], [21, -10, 0, 6, 0, "STRING"]]
    child["inputs"][0]["linkIds"] = [21, 10, 20]
    prompt = compile_workflow(source, WIDE)
    assert [prompt[f"__studio_subgraph__2/{nid}"]["inputs"] for nid in (1, 5, 6)] == [
        {"text": "first"}, {"text": "first"}, {"value": "first"}]
    source["nodes"][0]["widgets_values"] = ["host"]
    prompt = compile_workflow(source, WIDE)
    assert {value for nid in (1, 5, 6) for value in prompt[f"__studio_subgraph__2/{nid}"]["inputs"].values()} == {"host"}


def test_the_shown_value_of_a_nested_instance_reaches_everything_its_input_feeds():
    source = nested_instance()
    outer = source["definitions"]["subgraphs"][1]
    outer["nodes"].append({"id": 5, "type": "Text", "widgets_values": ["stale"],
                           "inputs": [{"name": "text", "link": 20, "widget": {"name": "text"}}]})
    outer["links"].append([20, -10, 1, 5, 0, "STRING"])
    prompt = compile_workflow(source, WIDE)
    assert prompt[INSIDE + "/1"]["inputs"] == {"prompt": "middle prompt", "negative": "middle negative"}
    assert prompt["__studio_subgraph__2/5"]["inputs"] == {"text": "middle prompt"}


def test_the_shown_default_of_the_first_widget_reaches_everything_its_input_feeds():
    source = instance("Size", ["width", "height"], [])
    child = source["definitions"]["subgraphs"][0]
    child["nodes"].append({"id": 5, "type": "Size", "widgets_values": [512, 512],
                           "inputs": [{"name": "width", "link": 20, "widget": {"name": "width"}}]})
    child["links"].append([20, -10, 0, 5, 0, "INT"])
    prompt = compile_workflow(source, WIDE)
    assert prompt[INSIDE]["inputs"] == {"width": 64, "height": 64}
    assert prompt["__studio_subgraph__2/5"]["inputs"] == {"width": 64, "height": 512}


def test_a_bare_socket_inside_a_subgraph_receives_no_schema_default():
    source = instance("Boxed", ["width"], [512])
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"width": 512}


@pytest.mark.parametrize("saved", [["16:9", "fixed", ""], ["16:9", "increment-wrap", "/9/"], ["16:9", "randomize"], ["16:9"]])
def test_a_primitive_on_a_combo_inside_a_subgraph_sends_its_value(saved):
    source = instance("Shape", ["ratio"], ["1:1"])
    child = source["definitions"]["subgraphs"][0]
    child["inputs"] = []
    child["nodes"].append({"id": 4, "type": "PrimitiveNode", "widgets_values": saved})
    child["links"][0] = [10, 4, 0, 1, 0, "COMBO"]
    assert inspect_workflow(source, WIDE)["errors"] == []
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"ratio": "16:9"}
    source["nodes"][0].update(properties={"proxyWidgets": [["4", "value"]]}, widgets_values=["1:1"])
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"ratio": "1:1"}
    child["nodes"][1]["widgets_values"] = [*saved, "", "", ""]
    with pytest.raises(WorkflowError, match="explicit widget adapter required"):
        compile_workflow(source, WIDE)


def test_a_primitive_on_an_instance_input_sends_its_value():
    source = instance("Shape", ["ratio"], ["1:1"], widgets_values=["1:1"])
    source["nodes"][0]["inputs"] = [{"name": "ratio", "link": 3}]
    source["nodes"].append({"id": 4, "type": "PrimitiveNode", "widgets_values": ["16:9", "fixed", ""]})
    source["links"].append([3, 4, 0, 2, 0, "COMBO"])
    assert compile_workflow(source, WIDE)[INSIDE]["inputs"] == {"ratio": "16:9"}
    source["nodes"][-1]["widgets_values"] = ["16:9", "fixed", "", "more"]
    with pytest.raises(WorkflowError, match="Custom primitive widgets require an explicit adapter"):
        compile_workflow(source, WIDE)


# How ComfyUI's page exports a graph with muted and bypassed nodes, checked against comfyui_frontend_package 1.62.3
# (ExecutableNodeDTO.resolveOutput, bypassInputIndex and graphToPrompt) by running that code on random graphs.
SKIPPED = {
    "Encode": {"input": {"required": {"text": ["STRING", {}]}}, "output": ["CONDITIONING"]},
    "Load": {"input": {"required": {"name": ["STRING", {}]}}, "output": ["IMAGE", "MASK"]},
    # Two sockets of the outputs' type, as ControlNetApplyAdvanced has.
    "Apply": {"input": {"required": {"positive": ["CONDITIONING"], "negative": ["CONDITIONING"],
                                     "strength": ["FLOAT", {"default": 1.0}]}},
              "output": ["CONDITIONING", "CONDITIONING"]},
    "Blend": {"input": {"required": {}, "optional": {"first": ["IMAGE"], "second": ["IMAGE"]}}, "output": ["IMAGE"]},
    # An input of another type stands at the output's place.
    "Tint": {"input": {"required": {"mask": ["MASK"], "image": ["IMAGE"]}}, "output": ["IMAGE"]},
    # The text widget stands before the socket, and a saved file leaves an unwired widget's socket out.
    "Caption": {"input": {"required": {"text": ["STRING", {}], "extra": ["STRING", {"forceInput": True}]}},
                "output": ["STRING"]},
    "Words": {"input": {"required": {"text": ["STRING", {}]}}, "output": ["STRING"]},
    "Out": {"input": {"required": {"positive": ["CONDITIONING"], "negative": ["CONDITIONING"], "label": ["STRING", {}]},
                      "optional": {"image": ["IMAGE"]}}, "output": [], "output_node": True},
}


def skipped_workflow(middle, wires, *, inside):
    """Two encoders, a loader, a text node, the middle nodes, and the output node; ``wires`` are (from, slot, to, input)."""
    nodes = [{"id": 1, "type": "Encode", "widgets_values": ["cat"]}, {"id": 2, "type": "Encode", "widgets_values": ["dog"]},
             {"id": 3, "type": "Load", "widgets_values": ["a.png"]}, {"id": 4, "type": "Words", "widgets_values": ["wired"]},
             *copy.deepcopy(middle), {"id": 9, "type": "Out", "widgets_values": ["own"]}]
    links = []
    for number, (source, slot, target, name) in enumerate(wires, 1):
        node = next(node for node in nodes if node["id"] == target)
        fields = SKIPPED[node["type"]]["input"]
        kind, *options = {**fields["required"], **fields.get("optional", {})}[name]
        socket = {"name": name, "type": kind, "link": number}
        if kind == "STRING" and not (options and options[0].get("forceInput")):
            socket["widget"] = {"name": name}
        sockets = node.setdefault("inputs", [])
        links.append([number, source, slot, target, len(sockets), kind])
        sockets.append(socket)
    graph = {"id": "main", "nodes": nodes, "links": links}
    if not inside:
        return graph, ""
    return {"id": "main", "nodes": [{"id": 2, "type": "child"}], "links": [],
            "definitions": {"subgraphs": [{**graph, "id": "child", "inputs": [], "outputs": []}]}}, "__studio_subgraph__2/"


BOTH = [(1, 0, 5, "positive"), (2, 0, 5, "negative"), (5, 0, 9, "positive"), (5, 1, 9, "negative")]
WIRED = [(1, 0, 9, "positive"), (2, 0, 9, "negative")]


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("middle, wires, sent", [
    # Two wired inputs of the output's type: each output hands on the input at its own place.
    ([{"id": 5, "type": "Apply", "mode": 4, "widgets_values": [1.0]}], BOTH, {"positive": (1, 0), "negative": (2, 0)}),
    # The same through two bypassed nodes in a row.
    ([{"id": 5, "type": "Apply", "mode": 4, "widgets_values": [1.0]},
      {"id": 6, "type": "Apply", "mode": 4, "widgets_values": [1.0]}],
     [*BOTH[:2], (5, 0, 6, "positive"), (5, 1, 6, "negative"), (6, 0, 9, "positive"), (6, 1, 9, "negative")],
     {"positive": (1, 0), "negative": (2, 0)}),
    # A muted node that feeds an optional input: the input is left out.
    ([{"id": 5, "type": "Blend", "mode": 2}], [*WIRED, (3, 0, 5, "first"), (5, 0, 9, "image")],
     {"positive": (1, 0), "negative": (2, 0)}),
    # The input at the output's place has no wire: nothing is handed on, although a second input of the type has one.
    ([{"id": 5, "type": "Blend", "mode": 4, "inputs": [{"name": "first", "type": "IMAGE", "link": None}]}],
     [*WIRED, (3, 0, 5, "second"), (5, 0, 9, "image")], {"positive": (1, 0), "negative": (2, 0)}),
    # No input of the type at the output's place: the first one of the type, wherever it stands.
    ([{"id": 5, "type": "Tint", "mode": 4}], [*WIRED, (3, 1, 5, "mask"), (3, 0, 5, "image"), (5, 0, 9, "image")],
     {"positive": (1, 0), "negative": (2, 0), "image": (3, 0)}),
    # The first input is a widget that no wire feeds, so the file has no socket for it, and it is the one handed on.
    ([{"id": 5, "type": "Caption", "mode": 4, "widgets_values": ["saved"]}],
     [*WIRED, (4, 0, 5, "extra"), (5, 0, 9, "label")], {"positive": (1, 0), "negative": (2, 0)}),
    # A muted node that feeds a widget: the widget's own value goes out.
    ([{"id": 5, "type": "Words", "mode": 2, "widgets_values": ["muted"]}], [*WIRED, (5, 0, 9, "label")],
     {"positive": (1, 0), "negative": (2, 0)}),
])
def test_muted_and_bypassed_nodes_leave_the_graph_that_comfyui_sends(middle, wires, sent, inside):
    source, prefix = skipped_workflow(middle, wires, inside=inside)
    prompt = compile_workflow(source, SKIPPED)
    assert prompt[f"{prefix}9"]["inputs"] == {
        "label": "own", **{name: [f"{prefix}{nid}", slot] for name, (nid, slot) in sent.items()}}
    assert not {f"{prefix}5", f"{prefix}6"} & prompt.keys()


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("middle, wires, reason", [
    ([{"id": 5, "type": "Apply", "mode": 2, "widgets_values": [1.0]}], BOTH, r"node {}5 \(Apply\) is muted"),
    ([{"id": 5, "type": "Apply", "mode": 4, "widgets_values": [1.0]}], [BOTH[1], (1, 0, 9, "negative"), BOTH[2]],
     r"node {}5 \(Apply\) is bypassed and hands on its input positive, which has no wire"),
    ([{"id": 5, "type": "Load", "mode": 4, "widgets_values": ["b.png"]}], [(2, 0, 9, "negative"), (5, 0, 9, "positive")],
     r"node {}5 \(Load\) is bypassed and has no input of that type to hand on"),
])
def test_a_required_input_left_without_a_source_is_refused_by_name_with_the_repair(middle, wires, reason, inside):
    source, _ = skipped_workflow(middle, wires, inside=inside)
    path = "2/" if inside else ""
    with pytest.raises(WorkflowError, match=rf"^node {path}9 \(Out\) needs its input positive, but {reason.format(path)}\. "
                                            "In ComfyUI, make that node active again, wire another source or mute this"):
        compile_workflow(source, SKIPPED)


def test_a_bypassed_instance_hands_on_the_input_at_the_outputs_place():
    source = workflow()
    child = source["definitions"]["subgraphs"][0]
    child["inputs"].insert(0, {"name": "other", "type": "STRING"})
    source["nodes"][1].update(mode=4, inputs=[{"name": "other", "type": "STRING", "link": None},
                                              {"name": "value", "type": "STRING", "link": 1}])
    source["links"][0] = [1, 1, 0, 2, 1, "STRING"]
    with pytest.raises(WorkflowError, match=r"node 2 \(a subgraph\) is bypassed and hands on its input other, which has"):
        compile_workflow(source, INFO)


@pytest.mark.parametrize("mode", [2, 4])
def test_a_skipped_primitive_keeps_its_value_in_the_widget_it_feeds_and_passes_no_bypassed_node(mode):
    source, _ = skipped_workflow([{"id": 5, "type": "Words", "mode": 4, "widgets_values": ["saved"]}],
                                 [*WIRED, (6, 0, 9, "label")], inside=False)
    source["nodes"].append({"id": 6, "type": "PrimitiveNode", "mode": mode, "widgets_values": ["typed"]})
    assert compile_workflow(source, SKIPPED)["9"]["inputs"]["label"] == "typed"
    source, _ = skipped_workflow([{"id": 5, "type": "Words", "mode": 4, "widgets_values": ["saved"]}],
                                 [*WIRED, (6, 0, 5, "text"), (5, 0, 9, "label")], inside=False)
    source["nodes"].append({"id": 6, "type": "PrimitiveNode", "widgets_values": ["typed"]})
    assert compile_workflow(source, SKIPPED)["9"]["inputs"]["label"] == "own"
