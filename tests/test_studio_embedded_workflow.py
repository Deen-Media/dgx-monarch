"""A file a Studio job saved opens in ComfyUI with the settings that ran."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
from copy import deepcopy
from pathlib import Path

import pytest

from dgx_monarch.studio import jobs as jobs_module
from dgx_monarch.studio.contracts import digest
from dgx_monarch.studio.embedded_workflow import ran_workflow
from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.store import Store
from dgx_monarch.studio.workflows import compile_workflow, inspect_workflow

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {
    "Render": {"input": {"required": {
        "text": ["STRING", {}], "seed": ["INT", {"min": 0, "max": 2**32, "control_after_generate": True}],
        "scale": ["FLOAT", {"default": 1.0}]}}, "output": [], "output_node": True},
    "Text": {"input": {"required": {"text": ["STRING", {}]}}, "output": ["STRING"]},
    "Show": {"input": {"required": {"text": ["STRING", {"forceInput": True}]}}, "output": [], "output_node": True},
    "Picture": {"input": {"required": {"image": [["a.png"], {"image_upload": True}]}}, "output": [], "output_node": True},
    "Model": {"input": {"required": {}}, "output": ["MODEL"]},
    "LoraLoaderModelOnly": {"input": {"required": {
        "model": ["MODEL"], "lora_name": [["a.safetensors", "b.safetensors"]],
        "strength_model": ["FLOAT", {"default": 1.0}]}}, "output": ["MODEL"]},
    "Sample": {"input": {"required": {"model": ["MODEL"]}}, "output": [], "output_node": True}}
GRAPH = {"nodes": [{"id": 1, "type": "Render", "pos": [40, 80], "widgets_values": ["as drawn", 5, "randomize", 2.0]},
                   {"id": 2, "type": "Note", "pos": [0, 0], "widgets_values": ["kept"]}],
         "links": [], "groups": [{"title": "Main"}]}
PROMPT = {"1": {"class_type": "Render", "inputs": {"text": "as drawn", "seed": 5, "scale": 2.0}}}
STYLE = {"id": "ink", "prompt": "{prompt}, ink"}


@pytest.fixture
def store(tmp_path):
    value = Store(tmp_path / "state")
    yield value
    value.close()


class Driver:
    def __init__(self):
        self.sent = []

    async def request(self, method, path, data=None):
        self.sent.append(json.loads(json.dumps(data)))
        return {"prompt_id": data["prompt_id"]}


def page_values(graph, schema, edits=None):
    """The values the page sends: one for every field it shows, edited or not (bindingValues, workflowInspector.ts)."""
    values = {}
    for binding in inspect_workflow(graph, schema)["bindings"]:
        value = binding["schema"].get("default") if binding["value"] is None else binding["value"]
        if binding["resolved"] and value is not None:
            # A browser writes the number 2.0 as 2.
            values[binding["id"]] = int(value) if isinstance(value, float) and value.is_integer() else value
    return {**values, **(edits or {})}


def dispatched(store, graph, *, edits=None, schema=SCHEMA, **draft):
    """The body the driver receives for one draft of the page."""
    driver = Driver()
    jobs = Jobs(store, driver)
    jobs.schema = schema
    preview = jobs.build_preview({"workflow": graph, "values": page_values(graph, schema, edits),
                                  "seed_policy": "fixed", **draft})
    store.create("jobs", {"id": preview["id"], "state": "submitting", "prompt_id": None, "client_prompt_id": "client",
                          "created_at": 1, "submission": jobs.reviewed_snapshot(preview["id"])})
    asyncio.run(jobs.dispatch(store.get("jobs", preview["id"])))
    assert store.get("jobs", preview["id"])["state"] == "queued"
    [body] = driver.sent
    return body


def layout(graph):
    """A graph without its widget values, as a list or by name."""
    return {**graph, "nodes": [{key: value for key, value in node.items()
                                if key not in {"widgets_values", "dgxm_widgets", "widgets_values_named"}}
                               for node in graph["nodes"]]}


@pytest.mark.parametrize("policy", ["fixed", "random"])
def test_a_packaged_workflow_stays_the_workflow_of_its_files_with_the_seeds_that_ran(store, policy):
    schema = json.loads((ROOT / "tests/fixtures/studio/object_info_bundled.json").read_text())
    rows = json.loads((ROOT / "src/dgx_monarch/studio/data/workflows.json").read_text())["workflows"]
    names = ("dgx-monarch-anima-t2i", "dgx-monarch-fleet", "dgx-monarch-hunyuan-image", "dgx-monarch-ltx25-t2v",
             "dgx-monarch-minimax-h3-t2va", "dgx-monarch-quickstart")
    graphs = {row["name"]: row["workflow"] for row in rows}
    for name in names:
        body = dispatched(store, graphs[name], schema=schema, seed_policy=policy)
        carried = body["extra_data"]["extra_pnginfo"]["workflow"]
        if policy == "fixed":
            assert carried == graphs[name], name
        assert layout(carried) == layout(graphs[name]), name
        assert compile_workflow(carried, schema) == body["prompt"], name


# Opens each saved node as ComfyUI's page does: the list goes into the widgets by
# position, and then this pack's extension runs on the node.
OPENER = r"""
import { readFileSync } from 'node:fs';
await import('./widgets.js');
const types = {};
const { classes, nodes } = JSON.parse(readFileSync('case.json', 'utf8'));
for (const nodeData of classes) {
    types[nodeData.name] = class { onConfigure() {} };
    globalThis.extension.beforeRegisterNodeDef(types[nodeData.name], nodeData);
}
console.log(JSON.stringify(nodes.map(({ saved, names }) => {
    const node = Object.assign(new types[saved.type](), { type: saved.type, id: saved.id });
    node.widgets = names.map((name, index) => ({ name, value: saved.widgets_values[index], options: {} }));
    node.onConfigure(saved);
    return Object.fromEntries(node.widgets.map((widget) => [widget.name, widget.value]));
})));
"""


def opened(tmp_path, nodes, schema):
    """What the page shows for each (saved node, its widget names in order), by the shipped extension."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required to run the shipped extension")
    source = (ROOT / "web/js/dgx_monarch_widgets.js").read_text()
    (tmp_path / "package.json").write_text('{"type":"module"}')
    (tmp_path / "widgets.js").write_text(source.replace('"../../scripts/app.js"', '"./app.js"'))
    (tmp_path / "app.js").write_text("export const app = { registerExtension(e) { globalThis.extension = e; } };\n")
    (tmp_path / "opener.js").write_text(OPENER)
    classes = [{**schema[name], "name": name, "category": "DGX Monarch" if name.startswith("DGXMonarch") else "stock"}
               for name in sorted({saved["type"] for saved, _names in nodes})]
    (tmp_path / "case.json").write_text(json.dumps({
        "classes": classes, "nodes": [{"saved": saved, "names": names} for saved, names in nodes]}))
    result = subprocess.run([node, "opener.js"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def another(row):
    """A valid value for this field that is not the one it holds."""
    value, field = row["value"], row["schema"]
    if field["type"] == "COMBO":
        return next((choice for choice in field["choices"] if choice != value), value)
    if field["type"] == "BOOLEAN":
        return not value
    if field["type"] in {"INT", "FLOAT"}:
        step = field.get("step") or 1
        return value + step if value + step <= field.get("max", 2**32) else value - step
    return f"{value} edited"


def test_every_packaged_workflow_opens_in_comfyui_with_the_settings_that_ran(tmp_path):
    """This pack's extension puts its nodes' values back by name, over the list that Studio wrote."""
    schema = json.loads((ROOT / "tests/fixtures/studio/object_info_bundled.json").read_text())
    rows = json.loads((ROOT / "src/dgx_monarch/studio/data/workflows.json").read_text())["workflows"]
    cases, changed = [], set()
    for row in rows:
        graph = row["workflow"]
        named = {str(node["id"]): list(node["dgxm_widgets"]) for node in graph["nodes"] if "dgxm_widgets" in node}
        edits = {}
        for field in inspect_workflow(graph, schema)["bindings"]:
            if field["resolved"] and field["node_id"] in named and field["value"] is not None:
                edits[field["id"]] = another(field)
                if edits[field["id"]] != field["value"]:
                    changed.add(field["input_name"])
        prompt = compile_workflow(graph, schema, edits)
        carried = ran_workflow({"workflow": graph, "prompt": prompt, "effective": {"values": edits}}, schema)
        assert carried is not None, row["name"]
        cases += [(row["name"], node, named[str(node["id"])], prompt[str(node["id"])]["inputs"])
                  for node in carried["nodes"] if str(node["id"]) in named and str(node["id"]) in prompt]
    assert {"seed", "noise_seed", "steps", "cfg", "unet_name", "lora_name"} <= changed
    shown = opened(tmp_path, [(node, names) for _name, node, names, _inputs in cases], schema)
    for (name, node, _names, inputs), widgets in zip(cases, shown, strict=True):
        ran = {key: value for key, value in inputs.items() if not isinstance(value, list)}
        assert {key: widgets[key] for key in ran if key in widgets} == ran, (name, node["type"], node["id"])
        assert set(ran) <= set(widgets), (name, node["type"], node["id"])


@pytest.mark.parametrize(("draft", "text"), [
    ({}, "as drawn"), ({"edits": {"root:1:text": "edited"}}, "edited"), ({"seed_policy": "random"}, "as drawn"),
    ({"styles": [{**STYLE, "enabled": False}]}, "as drawn"),
    ({"styles": [STYLE], "style_bindings": {"prompt": "root:1:text"}}, "as drawn, ink"),
], ids=["as-loaded", "edited", "random", "style-off", "style"])
def test_the_workflow_of_a_file_shows_the_settings_that_ran(store, draft, text):
    """ComfyUI's page opens a file's `workflow` before its `prompt`, and custom nodes read it while they run."""
    source = deepcopy(GRAPH)
    body = dispatched(store, source, **draft)
    inputs = body["prompt"]["1"]["inputs"]
    assert inputs["text"] == text and (inputs["seed"] == 5) == (draft.get("seed_policy") != "random")
    expected = deepcopy(GRAPH)
    expected["nodes"][0]["widgets_values"] = [text, inputs["seed"], "randomize", 2.0]
    assert body["extra_data"]["extra_pnginfo"] == {"workflow": expected}
    assert "workflow" not in body["extra_data"]["studio"]
    # The job's own record keeps the graph as it was loaded.
    [job] = store.all("jobs")
    assert source == GRAPH and job["submission"]["workflow"] == GRAPH


def test_named_widget_values_and_a_primitive_nodes_value_are_set_too(store):
    graph = {"nodes": [
        {"id": 1, "type": "Render", "widgets_values": {"text": "as drawn", "seed": 5}},
        {"id": 2, "type": "PrimitiveNode", "outputs": [{"links": [1]}], "widgets_values": ["first", "fixed"]},
        {"id": 3, "type": "Text", "inputs": [{"name": "text", "link": 1, "widget": {"name": "text"}}],
         "widgets_values": ["behind the link"]},
        {"id": 4, "type": "Show", "inputs": [{"name": "text", "link": 2}]}],
        "links": [[1, 2, 0, 3, 0, "STRING"], [2, 3, 0, 4, 0, "STRING"]]}
    body = dispatched(store, graph, edits={"root:1:text": "edited", "root:2:value": "second"})
    assert body["prompt"]["3"]["inputs"]["text"] == "second"
    nodes = body["extra_data"]["extra_pnginfo"]["workflow"]["nodes"]
    assert nodes[0]["widgets_values"] == {"text": "edited", "seed": 5}
    assert nodes[1]["widgets_values"] == ["second", "fixed"]


def test_an_uploaded_picture_is_named_in_the_workflow(store):
    store.create("artifacts", {"id": "upload", "kind": "input", "job_id": None, "binding_value": "studio/mine.png"})
    graph = {"nodes": [{"id": 1, "type": "Picture", "widgets_values": ["a.png", "image"]}], "links": []}
    body = dispatched(store, graph, edits={"root:1:image": "studio/mine.png"})
    assert body["extra_data"]["extra_pnginfo"]["workflow"]["nodes"][0]["widgets_values"] == ["studio/mine.png", "image"]


LORAS = {"nodes": [
    {"id": 1, "type": "Model"},
    {"id": 2, "type": "LoraLoaderModelOnly", "inputs": [{"name": "model", "link": 1}], "widgets_values": ["a.safetensors", 1.0]},
    {"id": 3, "type": "Sample", "inputs": [{"name": "model", "link": 2}]}],
    "links": [[1, 1, 0, 2, 0, "MODEL"], [2, 2, 0, 3, 0, "MODEL"]]}
UNLOADED = {"nodes": [LORAS["nodes"][0], {"id": 3, "type": "Sample", "inputs": [{"name": "model", "link": 1}]}],
            "links": [[1, 1, 0, 3, 0, "MODEL"]]}
STACK = [{"id": "b.safetensors", "enabled": True, "model_strength": 0.5}]


def test_a_lora_stack_shows_in_the_loaders_the_workflow_has(store):
    carried = dispatched(store, LORAS, lora_stack=STACK)["extra_data"]["extra_pnginfo"]["workflow"]
    assert carried["nodes"][1]["widgets_values"] == ["b.safetensors", 0.5]


def shared_subgraph():
    """Two instances of one subgraph, whose text each instance can set for itself."""
    child = {"id": "child", "inputNode": {"id": -10}, "outputNode": {"id": -20}, "inputs": [],
             "outputs": [{"name": "text", "type": "STRING"}],
             "nodes": [{"id": 1, "type": "Text", "widgets_values": ["as drawn"]}],
             "links": [{"id": 1, "origin_id": 1, "origin_slot": 0, "target_id": -20, "target_slot": 0}]}
    return {"id": "main", "nodes": [
        {"id": 1, "type": "child"}, {"id": 2, "type": "child"},
        {"id": 3, "type": "Show", "inputs": [{"name": "text", "link": 1}]},
        {"id": 4, "type": "Show", "inputs": [{"name": "text", "link": 2}]}],
        "links": [[1, 1, 0, 3, 0, "STRING"], [2, 2, 0, 4, 0, "STRING"]], "definitions": {"subgraphs": [child]}}


def one_instance():
    graph = shared_subgraph()
    return {**graph, "nodes": [graph["nodes"][0], graph["nodes"][2]], "links": graph["links"][:1]}


INNER_EDIT = {"@instance/main/1:1:text": "edited"}


def test_an_edit_inside_a_subgraph_is_set_in_its_definition(store):
    carried = dispatched(store, one_instance(), edits=INNER_EDIT)["extra_data"]["extra_pnginfo"]["workflow"]
    assert carried["definitions"]["subgraphs"][0]["nodes"][0]["widgets_values"] == ["edited"]


def seeds_outside(*instances, older=False, inside=1):
    """A subgraph whose instances show its scale and then its seed, with the values that each instance saved."""
    sockets = [{"name": name, "link": link, "widget": {"name": name}} for link, name in enumerate(("scale", "seed"), 10)]
    child = {"id": "child", "inputNode": {"id": -10}, "outputNode": {"id": -20}, "outputs": [],
             "inputs": [] if older else [{"name": "scale", "type": "FLOAT"}, {"name": "seed", "type": "INT"}],
             "nodes": [{"id": 1, "type": "Render", "inputs": [] if older else sockets,
                        "widgets_values": ["as drawn", inside, "randomize", inside]}],
             "links": [] if older else [[10, -10, 0, 1, 0, "FLOAT"], [11, -10, 1, 1, 1, "INT"]]}
    shown = {"proxyWidgets": [["1", "scale"], ["1", "seed"]]} if older else {}
    return {"id": "main", "nodes": [{"id": node_id, "type": "child", "properties": shown, "widgets_values": list(saved)}
                                    for node_id, saved in enumerate(instances, 1)],
            "links": [], "definitions": {"subgraphs": [child]}}


def seeds_from_primitives(*targets):
    """Render nodes with these ids, which take their scale from one primitive node and their seed from another."""
    return {"nodes": [{"id": 8, "type": "PrimitiveNode", "widgets_values": [5, "fixed"]},
                      {"id": 9, "type": "PrimitiveNode", "widgets_values": [5, "randomize"]},
                      *({"id": node_id, "type": "Render", "widgets_values": ["as drawn", 5, "randomize", 5],
                         "inputs": [{"name": "scale", "link": 10 * node_id}, {"name": "seed", "link": 10 * node_id + 1}]}
                        for node_id in targets)],
            "links": [link for node_id in targets for link in (
                [10 * node_id, 8, 0, node_id, 0, "FLOAT"], [10 * node_id + 1, 9, 0, node_id, 1, "INT"])]}


def outer(graph):
    return graph["nodes"]


def inner(graph):
    return graph["definitions"]["subgraphs"][0]["nodes"]


BY_NAME = {"text": "as drawn", "seed": 5, "control_after_generate": "randomize", "scale": 5}


@pytest.mark.parametrize("copy", ["dgxm_widgets", "widgets_values_named"])
@pytest.mark.parametrize("saved", [BY_NAME, {"text": "as drawn"}], ids=["whole", "without-the-seed"])
def test_a_nodes_values_by_name_follow_its_list(store, copy, saved):
    """Also inside a subgraph, and for a name the copy lacks: the page would show that widget's default."""
    root = {"nodes": [{"id": 1, "type": "Render", "widgets_values": ["as drawn", 5, "randomize", 5], copy: saved}],
            "links": []}
    inside = seeds_outside([], inside=5)
    inner(inside)[0][copy] = saved
    for graph, nodes in ((root, outer), (inside, inner)):
        body = dispatched(store, graph, seed_policy="random")
        [ran] = body["prompt"].values()
        [node] = nodes(body["extra_data"]["extra_pnginfo"]["workflow"])
        assert node["widgets_values"][1] == ran["inputs"]["seed"] != 5
        assert node[copy] == {**saved, **ran["inputs"]}
        assert nodes(graph)[0][copy] == saved


@pytest.mark.parametrize(("graph", "changed", "kept"), [
    (seeds_from_primitives(1), 1, 0), (seeds_outside([5, 5], [5, 5]), 0, None)], ids=["primitive", "instance"])
def test_a_page_reads_the_list_where_only_it_knows_the_names(store, graph, changed, kept):
    for node in outer(graph)[:2]:
        node["widgets_values_named"] = {"value": 5}
    nodes = outer(dispatched(store, graph, seed_policy="random")["extra_data"]["extra_pnginfo"]["workflow"])
    assert nodes[changed]["widgets_values"] != outer(graph)[changed]["widgets_values"]
    assert "widgets_values_named" not in nodes[changed]
    if kept is not None:
        assert nodes[kept] == outer(graph)[kept]


@pytest.mark.parametrize(("graph", "places"), [
    (seeds_outside([5, 5]), [(outer, 0)]),
    (seeds_outside([5, 5], [5, 5]), [(outer, 0), (outer, 1)]),
    (seeds_outside([5, 5], older=True), [(outer, 0)]),
    (seeds_outside([], inside=5), [(inner, 0)]),
    (seeds_from_primitives(1), [(outer, 1)]),
], ids=["instance", "two-instances", "older-instance", "instance-without-values", "primitive"])
def test_a_new_seed_is_set_where_the_graph_holds_it_outside_its_node(store, graph, places):
    """Another value that equals the old seed, here the scale, stays as it was."""
    body = dispatched(store, graph, seed_policy="random")
    carried = body["extra_data"]["extra_pnginfo"]["workflow"]
    ran = [node["inputs"] for node in body["prompt"].values()]
    assert all(inputs["seed"] != 5 and inputs["scale"] == 5 for inputs in ran)
    assert compile_workflow(carried, SCHEMA) == body["prompt"]
    for (nodes, index), inputs in zip(places, ran, strict=True):
        saved, drawn = nodes(carried)[index]["widgets_values"], nodes(graph)[index]["widgets_values"]
        assert [new for new, old in zip(saved, drawn, strict=True) if new != old] == [inputs["seed"]]


def test_a_missing_file_replaced_on_a_subgraphs_outside_is_set_there(store):
    """The graph compiles only with the new file, and only then tells which seed the primitive node gives."""
    child = {"id": "child", "inputs": [], "outputs": [], "links": [],
             "nodes": [{"id": 1, "type": "Picture", "widgets_values": ["a.png", "image"]}]}
    graph = {"id": "main", **seeds_from_primitives(1), "definitions": {"subgraphs": [child]}}
    graph["nodes"].append({"id": 2, "type": "child", "properties": {"proxyWidgets": [["1", "image"]]},
                           "widgets_values": ["gone.png"]})
    body = dispatched(store, graph, edits={"@instance/main/2:1:image": "a.png"}, seed_policy="random")
    nodes = body["extra_data"]["extra_pnginfo"]["workflow"]["nodes"]
    assert nodes[1]["widgets_values"] == [body["prompt"]["1"]["inputs"]["seed"], "randomize"]
    assert nodes[3]["widgets_values"] == ["a.png"]


@pytest.mark.parametrize(("graph", "draft"), [
    # Reuse settings loads a recorded prompt, which ComfyUI's page cannot open as a workflow.
    (PROMPT, {}),
    (UNLOADED, {"lora_stack": STACK, "lora_insertion": {
        "loader": "LoraLoaderModelOnly", "model_targets": [{"node_id": "3", "input_name": "model"}]}}),
    (shared_subgraph(), {"edits": INNER_EDIT}),
    # Each seed input gets a new value of its own, and the primitive node holds only one.
    (seeds_from_primitives(1, 2), {"seed_policy": "random"}),
], ids=["api-prompt", "added-lora-loader", "one-of-two-instances", "one-primitive-for-two-seeds"])
def test_a_job_its_graph_cannot_show_sends_no_workflow_at_all(store, graph, draft):
    """ComfyUI's page then opens the prompt, and a node that can do without a workflow sees that there is none.

    Such a node asks whether `extra_pnginfo` is there and then reads its `workflow`, so an
    `extra_pnginfo` without one would stop it. The driver's record still holds the graph as loaded.
    """
    body = dispatched(store, graph, **draft)
    assert "extra_pnginfo" not in body["extra_data"]
    assert body["extra_data"]["studio"]["workflow"] == graph


def test_a_graph_that_needed_an_edit_to_run_is_carried_with_that_edit(store):
    graph = {"nodes": [{"id": 1, "type": "Picture", "widgets_values": ["gone.png", "image"]}], "links": []}
    body = dispatched(store, graph, edits={"root:1:image": "a.png"})
    assert body["extra_data"]["extra_pnginfo"]["workflow"]["nodes"][0]["widgets_values"] == ["a.png", "image"]


@pytest.mark.parametrize("place", ["extra_pnginfo", "studio"])
def test_a_prompt_studio_no_longer_knows_keeps_its_workflow(store, place):
    """A new state folder imports the driver's own record of an earlier Studio's job."""
    extra = {"studio": {"job_id": "gone", "digest": digest(PROMPT)}}
    extra.setdefault(place, {})["workflow"] = GRAPH

    class Queue:
        history_limit = 200

        async def request(self, method, path, data=None):
            if path == "/queue":
                return {"queue_running": [], "queue_pending": [[1, "earlier", PROMPT, extra]]}
            return {}

    asyncio.run(Jobs(store, Queue()).reconcile())
    [job] = store.all("jobs")
    assert job["external"] and job["submission"]["workflow"] == GRAPH


def test_the_companion_answers_while_it_looks_for_the_workflow_of_a_file(store, monkeypatch):
    """The search inspects the graph once a copy of a value, seconds on a large graph with many equal subgraphs."""
    answered, seen = threading.Event(), []

    def slow(*_args):
        seen.append(answered.wait(5))
        return None

    class Answering(Jobs):
        async def _dispatch(self, job, runtime):
            asyncio.get_running_loop().call_later(0.05, answered.set)
            await super()._dispatch(job, runtime)

    monkeypatch.setattr(jobs_module, "ran_workflow", slow)
    monkeypatch.setitem(globals(), "Jobs", Answering)
    dispatched(store, GRAPH)
    assert seen == [True]
