"""Master-shaped stock widgets on an older ComfyUI (dgx_monarch/stock_widget_drift.py).

The templates follow ComfyUI master. A widget that ComfyUI puts between two others
shifts every value after it on a release without it. Each reader that maps
widgets_values by a running ComfyUI's own order must read the later values in their
own slots there, and leave a graph saved on the older ComfyUI as it was. No row of
the table has such a widget at the moment, so the example is Create Video's
chroma_subsampling, which ComfyUI 0.44.0 put between color_space and codec: every
supported ComfyUI has it, and ``middle_row`` puts its row back for these tests.

* the sweep converter (benchmark/sweep/convert.py),
* Studio's widget layout (studio/widget_values.py), checked against the
  Create Video schema of the 2026-10-20 driver recording (ComfyUI 0.42),
  which predates the widget and is pinned below, and against the recorded
  driver schema of 2026-11-15 (ComfyUI 0.45.0), which declares it,
* the frontend heal (web/js/dgx_monarch_widgets.js), driven under node.

The real-ComfyUI half is the comfy canary (tests/canary/template_widget_canary.py).
"""
from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from benchmark.sweep.convert import convert, object_info_widget_names, repo_widget_names

from dgx_monarch import stock_widget_drift
from dgx_monarch.studio.widget_values import layout_values
from dgx_monarch.studio.workflows import WorkflowError

REPO = Path(__file__).resolve().parents[1]
# Create Video as the 2026-10-20 driver recording declared it (ComfyUI v0.42.0-14), before
# chroma_subsampling: the older side, pinned here since the recorded schema now comes from 0.45.0.
OLDER_INFO = {
    "input": {
        "required": {
            "images": ["IMAGE", {}],
            "fps": ["FLOAT", {"default": 30.0, "min": 1.0, "max": 120.0, "step": 1.0}],
        },
        "optional": {
            "audio": ["AUDIO", {}],
            "bit_depth": ["COMBO", {"default": "auto", "multiselect": False, "options": ["auto", 8, 10]}],
            "color_space": ["COMBO", {"default": "sRGB", "multiselect": False,
                                      "options": ["sRGB", "HDR", "HDR PQ"]}],
            "codec": ["COMBO", {"advanced": True, "default": "none", "multiselect": False,
                                "options": ["none", "auto", "h264", "av1"]}],
        },
    },
    "input_order": {"required": ["images", "fps"], "optional": ["audio", "bit_depth", "color_space", "codec"]},
    "output": ["VIDEO"], "output_is_list": [False], "output_name": ["VIDEO"], "output_node": False,
    "name": "CreateVideo", "python_module": "comfy_extras.nodes_video",
}
RECORDED_INFO = json.loads((REPO / "tests/fixtures/studio/object_info_bundled.json").read_text())["CreateVideo"]
TEMPLATE = REPO / "example_workflows/dgx-monarch-minimax-h3-mp4.json"
OLDER = ["fps", "bit_depth", "color_space", "codec"]
MASTER = ["fps", "bit_depth", "color_space", "chroma_subsampling", "codec"]


@pytest.fixture
def middle_row(monkeypatch):
    monkeypatch.setitem(stock_widget_drift.NEWER, "CreateVideo", (("chroma_subsampling", "color_space", "auto"),))


def _master_info() -> dict:
    """The recorded schema with master's widget added where master declares it."""
    info = copy.deepcopy(OLDER_INFO)
    optional = info["input"]["optional"]
    chroma = ["COMBO", {"default": "auto", "multiselect": False, "options": ["auto", "444", "422", "420"]}]
    order = ["audio", "bit_depth", "color_space", "chroma_subsampling", "codec"]
    info["input"]["optional"] = {name: optional.get(name, chroma) for name in order}
    info["input_order"]["optional"] = order
    return info


def _create_video(graph: dict) -> dict:
    return next(node for node in graph["nodes"] if node["type"] == "CreateVideo")


def _names(order: list[str]):
    return lambda node_class: order if node_class == "CreateVideo" else repo_widget_names()(node_class)


def test_the_table_puts_a_missing_widget_back_after_its_anchor(middle_row):
    assert object_info_widget_names(OLDER_INFO["input"]) == OLDER
    assert object_info_widget_names(_master_info()["input"]) == MASTER
    # The recorded driver schema (ComfyUI 0.45.0) declares the widget where master does.
    assert object_info_widget_names(RECORDED_INFO["input"]) == MASTER
    assert stock_widget_drift.missing("CreateVideo", OLDER) == {"chroma_subsampling": "auto"}
    assert stock_widget_drift.with_newer("CreateVideo", OLDER) == MASTER
    assert stock_widget_drift.missing("CreateVideo", MASTER) == {}
    assert stock_widget_drift.with_newer("CreateVideo", MASTER) == MASTER
    # No anchor, no guess: a reordered node keeps its own order.
    assert stock_widget_drift.missing("CreateVideo", ["fps", "codec"]) == {}
    assert stock_widget_drift.with_newer("SaveVideo", OLDER) == OLDER


def test_every_shipped_create_video_holds_the_default_in_each_slot():
    generated = repo_widget_names()("CreateVideo")
    assert generated == MASTER
    seen = 0
    for path in [*(REPO / "example_workflows").glob("*.json"),
                 *(REPO / "tests/fixtures/workflows/generated").glob("*.json")]:
        for node in json.loads(path.read_text()).get("nodes", []):
            if node["type"] != "CreateVideo":
                continue
            seen += 1
            values = dict(zip(generated, node["widgets_values"], strict=True))
            assert values["chroma_subsampling"] == "auto", path.name
            assert "dgxm_widgets" not in node, "every supported ComfyUI has these widgets in this order"
    assert seen >= 8


def test_the_sweep_converter_reads_codec_in_its_own_slot_on_both_lines(middle_row):
    ui = json.loads(TEMPLATE.read_text())
    on_older = _create_video_inputs(convert(ui, _names(OLDER)))
    on_master = _create_video_inputs(convert(ui, _names(MASTER)))
    assert on_older == {"fps": 24.0, "bit_depth": 8, "color_space": "sRGB", "codec": "none"}
    assert on_master == {**on_older, "chroma_subsampling": "auto"}
    # A graph saved on the older ComfyUI keeps reading as it did.
    saved = copy.deepcopy(ui)
    _create_video(saved)["widgets_values"] = [24.0, 8, "sRGB", "h264"]
    assert _create_video_inputs(convert(saved, _names(OLDER)))["codec"] == "h264"
    # A choice the older ComfyUI cannot honor stays in the prompt, so the canary reports it.
    _create_video(saved)["widgets_values"] = [24.0, 8, "sRGB", "444", "none"]
    inputs = _create_video_inputs(convert(saved, _names(OLDER)))
    assert inputs["chroma_subsampling"] == "444" and inputs["codec"] == "none"


def _create_video_inputs(graph: dict) -> dict:
    node = next(node for node in graph.values() if node["class_type"] == "CreateVideo")
    return {name: value for name, value in node["inputs"].items() if name not in ("images", "audio")}


def test_studio_lays_out_master_shaped_values_against_the_recorded_older_schema(middle_row):
    node = _create_video(json.loads(TEMPLATE.read_text()))
    assert layout_values(node, OLDER_INFO) == {"fps": 24.0, "bit_depth": 8, "color_space": "sRGB",
                                                 "codec": "none"}
    assert layout_values(node, _master_info()) == {"fps": 24.0, "bit_depth": 8, "color_space": "sRGB",
                                                   "chroma_subsampling": "auto", "codec": "none"}
    assert layout_values(node, RECORDED_INFO) == layout_values(node, _master_info())
    saved = {**node, "widgets_values": [24.0, 8, "sRGB", "av1"]}
    assert layout_values(saved, OLDER_INFO)["codec"] == "av1"
    with pytest.raises(WorkflowError, match="chroma_subsampling holds '420'"):
        layout_values({**node, "widgets_values": [24.0, 8, "sRGB", "420", "none"]}, OLDER_INFO)
    with pytest.raises(WorkflowError, match="unsupported extra values"):
        layout_values({**node, "widgets_values": [24.0, 8, "sRGB", "auto", "none", "x"]}, OLDER_INFO)


# Ideogram 4 Scheduler as the recorded driver schema (ComfyUI 0.50.0) declares it, and
# as ComfyUI 0.45.0 did, before 0.48.0 appended alpha.
IDEOGRAM_MASTER = json.loads(
    (REPO / "tests/fixtures/studio/object_info_bundled.json").read_text())["Ideogram4Scheduler"]
IDEOGRAM_INFO = copy.deepcopy(IDEOGRAM_MASTER)
del IDEOGRAM_INFO["input"]["optional"], IDEOGRAM_INFO["input_order"]["optional"]
IDEOGRAM_TEMPLATE = REPO / "example_workflows/dgx-monarch-ideogram4-t2i.json"
IDEOGRAM_OLDER = ["steps", "width", "height", "mu", "std"]


def _ideogram_master_info() -> dict:
    assert list(IDEOGRAM_MASTER["input"]["optional"]) == ["alpha"]
    assert IDEOGRAM_MASTER["input"]["optional"]["alpha"][1]["default"] == 0.5
    return copy.deepcopy(IDEOGRAM_MASTER)


def test_the_ideogram4_scheduler_alpha_holds_its_default_and_older_readers_skip_it():
    """The templates hold alpha at 0.5, the constant it replaced, so the schedule
    is the same on both lines; 0.45.0, which lacks the widget, reads the other
    five values in their slots, and a value only 0.48 and later can honor is named."""
    master = [*IDEOGRAM_OLDER, "alpha"]
    assert object_info_widget_names(IDEOGRAM_INFO["input"]) == IDEOGRAM_OLDER
    assert object_info_widget_names(_ideogram_master_info()["input"]) == master
    assert repo_widget_names()("Ideogram4Scheduler") == master
    assert stock_widget_drift.missing("Ideogram4Scheduler", IDEOGRAM_OLDER) == {"alpha": 0.5}
    assert stock_widget_drift.with_newer("Ideogram4Scheduler", IDEOGRAM_OLDER) == master
    ui = json.loads(IDEOGRAM_TEMPLATE.read_text())
    node = next(node for node in ui["nodes"] if node["type"] == "Ideogram4Scheduler")
    assert node["widgets_values"] == [20, 1024, 1024, 0.0, 1.75, 0.5]
    assert node["dgxm_widgets"] == dict(zip(master, node["widgets_values"], strict=True))
    settings = {"steps": 20, "width": 1024, "height": 1024, "mu": 0.0, "std": 1.75}
    assert layout_values(node, IDEOGRAM_INFO) == settings
    assert layout_values(node, _ideogram_master_info()) == {**settings, "alpha": 0.5}
    with pytest.raises(WorkflowError, match=r"alpha holds 0\.25"):
        layout_values({**node, "widgets_values": [12, 1024, 1024, 1.25, 2.25, 0.25]}, IDEOGRAM_INFO)

    def names(order):
        return lambda node_class: (order if node_class == "Ideogram4Scheduler"
                                   else repo_widget_names()(node_class))

    def scheduler(graph):
        return next(node["inputs"] for node in graph.values()
                    if node["class_type"] == "Ideogram4Scheduler")

    assert scheduler(convert(ui, names(IDEOGRAM_OLDER))) == settings
    assert scheduler(convert(ui, names(master))) == {**settings, "alpha": 0.5}


# Text Encode Qwen Image 2.1 as the recorded driver schema (ComfyUI 0.45.0) declares
# it. ComfyUI's main branch of 2026-12-23 appended targets; no release has it yet.
QWEN21_INFO = json.loads(
    (REPO / "tests/fixtures/studio/object_info_bundled.json").read_text())["TextEncodeQwenImage21"]
QWEN21_TEMPLATES = sorted((REPO / "example_workflows").glob("dgx-monarch-qwen-image21-*.json"))
QWEN21_OLDER = ["prompt", "negative_prompt", "resolution"]


def _qwen21_master_info() -> dict:
    info = copy.deepcopy(QWEN21_INFO)
    info["input"]["optional"]["targets"] = ["INT", {"default": 1, "min": 1, "max": 16, "advanced": True}]
    info["input_order"]["optional"].append("targets")
    return info


def _qwen21_node(graph: dict) -> dict:
    return next(node for node in graph["nodes"] if node["type"] == "TextEncodeQwenImage21")


def _qwen21_converted(graph: dict, order: list[str]) -> dict:
    """The node's widget inputs in the API prompt, for a ComfyUI with this widget order."""
    prompt = convert(graph, lambda node_class: (order if node_class == "TextEncodeQwenImage21"
                                                else repo_widget_names()(node_class)))
    inputs = next(node["inputs"] for node in prompt.values() if node["class_type"] == "TextEncodeQwenImage21")
    return {name: value for name, value in inputs.items() if not isinstance(value, list)}


@pytest.mark.parametrize("path", QWEN21_TEMPLATES, ids=lambda path: path.stem)
def test_the_qwen_image21_targets_hold_the_default_and_older_readers_skip_it(path):
    """The templates hold targets at 1, the one picture 0.45.0 to 0.50.0 make. Those
    lack the widget and read the other three values in their slots, and a count
    only a newer ComfyUI can honor is named."""
    master = [*QWEN21_OLDER, "targets"]
    assert object_info_widget_names(QWEN21_INFO["input"]) == QWEN21_OLDER
    assert object_info_widget_names(_qwen21_master_info()["input"]) == master
    ui = json.loads(path.read_text())
    node = _qwen21_node(ui)
    settings = dict(zip(QWEN21_OLDER, node["widgets_values"], strict=False))
    assert settings["resolution"] == 1024
    assert node["dgxm_widgets"] == {**settings, "targets": 1}
    assert layout_values(node, QWEN21_INFO) == _qwen21_converted(ui, QWEN21_OLDER) == settings
    assert layout_values(node, _qwen21_master_info()) == _qwen21_converted(ui, master) == {
        **settings, "targets": 1}
    four = {**node, "widgets_values": [*settings.values(), 4]}
    with pytest.raises(WorkflowError, match="targets holds 4"):
        layout_values(four, QWEN21_INFO)


def test_a_qwen_image21_graph_saved_without_targets_keeps_its_values_everywhere(tmp_path):
    """A workflow saved before the widget holds three values and no fourth."""
    saved = {"prompt": "a red kite", "negative_prompt": "blur", "resolution": 1536}
    ui = json.loads(QWEN21_TEMPLATES[0].read_text())
    node = _qwen21_node(ui)
    node["widgets_values"] = list(saved.values())
    del node["dgxm_widgets"]
    for info, order in ((QWEN21_INFO, QWEN21_OLDER), (_qwen21_master_info(), [*QWEN21_OLDER, "targets"])):
        # targets is left out, so a ComfyUI that has it runs the node at its default, 1.
        assert layout_values(node, info) == _qwen21_converted(ui, order) == saved
    # The browser: the widget past the saved values keeps its default, 1.
    inputs = {name: ["STRING", {}] for name in QWEN21_OLDER[:2]}
    inputs |= {"resolution": ["INT", {"default": 1024}], "targets": ["INT", {"default": 1}]}
    (tmp_path / "case.json").write_text(json.dumps({
        "nodeData": {"name": "TextEncodeQwenImage21", "category": "model/conditioning/qwen image",
                     "input": {"required": inputs}},
        "positional": list(saved.values())}))
    held = json.loads(_run_extension(tmp_path, _SAVED_DRIVER))
    assert held == {"widgets": {**saved, "targets": 1}, "resaved": {**saved, "targets": 1}, "toasts": 0}


def test_the_frontend_heal_lists_the_table_and_restores_a_shifted_node_by_name(tmp_path):
    source = (REPO / "web/js/dgx_monarch_widgets.js").read_text()
    listed = re.search(r"const NAMED_STOCK = \[([^\]]*)\];", source)
    assert listed, "NAMED_STOCK literal not found in dgx_monarch_widgets.js"
    assert sorted(json.loads(f"[{listed.group(1)}]")) == sorted(stock_widget_drift.NEWER)
    saved = _create_video(json.loads(TEMPLATE.read_text()))
    saved["dgxm_widgets"] = dict(zip(MASTER, saved["widgets_values"], strict=True))
    (tmp_path / "saved.json").write_text(json.dumps(saved))
    (tmp_path / "older.json").write_text(json.dumps({"name": "CreateVideo", "category": "video", **OLDER_INFO}))
    (tmp_path / "master.json").write_text(json.dumps({"name": "CreateVideo", "category": "video", **_master_info()}))
    source = source.replace(listed.group(0), 'const NAMED_STOCK = ["CreateVideo"];')
    assert _run_extension(tmp_path, _DRIVER, source) == "heal green"


def _run_extension(tmp_path: Path, driver: str, source: str | None = None) -> str:
    """Run ``driver`` under node beside the shipped extension, its app import replaced by a mock."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for the frontend heal check")
    source = source or (REPO / "web/js/dgx_monarch_widgets.js").read_text()
    (tmp_path / "package.json").write_text('{"type":"module"}')
    (tmp_path / "widgets.js").write_text(source.replace('"../../scripts/app.js"', '"./mocks.js"'))
    (tmp_path / "mocks.js").write_text(
        "globalThis.toasts = [];\n"
        "export const app = { registerExtension(e) { globalThis.extension = e; },\n"
        "    extensionManager: { toast: { add: (t) => globalThis.toasts.push(t) } } };\n")
    (tmp_path / "driver.js").write_text(driver)
    result = subprocess.run([node, "driver.js"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip().splitlines()[-1]


def _choices(*names: str, **config) -> list:
    return [list(names), config]


@pytest.mark.parametrize(("node_class", "inputs", "saved"), [
    # A LoRA renamed since the save, or a template's placeholder name.
    ("DGXMonarchLoraLoader", {"lora_name": _choices("a.safetensors", "b.safetensors")},
     {"lora_name": "gone.safetensors"}),
    # The same with an empty folder.
    ("DGXMonarchLoraLoader", {"lora_name": _choices()}, {"lora_name": "gone.safetensors"}),
    ("DGXMonarchUNETLoader", {"unet_name": _choices("first.safetensors"),
                              "weight_dtype": _choices("default", "bf16", default="default")},
     {"unet_name": "sub/gone.safetensors", "weight_dtype": "bf16"}),
    # A sampler and a scheduler of a node pack that is not installed.
    ("DGXMonarchKSampler", {"sampler_name": _choices("euler", "heun"), "scheduler": _choices("simple", "normal")},
     {"sampler_name": "pack_sampler", "scheduler": "pack_scheduler"}),
    # A choice another version offers, on a list that declares a default: the
    # default is a different setting, so it is no stand-in either.
    ("DGXMonarchUNETLoader", {"unet_name": _choices("first.safetensors"),
                              "weight_dtype": _choices("default", "bf16", default="default")},
     {"unet_name": "first.safetensors", "weight_dtype": "a_newer_dtype"}),
], ids=["lora", "empty-folder", "checkpoint", "sampler", "declared-default"])
def test_a_saved_choice_this_comfyui_does_not_list_stays_as_saved(tmp_path, node_class, inputs, saved):
    """Loading a workflow keeps the name it holds, and so does the next save.

    ComfyUI then reports the missing name and refuses the prompt. Another file or
    sampler in its place would render a different image with no message.
    """
    (tmp_path / "case.json").write_text(json.dumps({
        "nodeData": {"name": node_class, "category": "DGX Monarch", "input": {"required": inputs}},
        "saved": saved}))
    held = json.loads(_run_extension(tmp_path, _SAVED_DRIVER))
    assert held == {"widgets": saved, "resaved": saved, "toasts": 0}


def test_a_value_placed_by_position_still_falls_back_to_the_default(tmp_path):
    """An older Init save holds no names, so a value its widget does not offer may
    belong to another widget: the default replaces it, and a toast says so."""
    inputs = {"topology": _choices("auto", "uly2", default="auto"), "mode": _choices("auto", "local", default="auto"),
              "attention": _choices("TORCH_FLASH", default="TORCH_FLASH")}
    (tmp_path / "case.json").write_text(json.dumps({
        "nodeData": {"name": "DGXMonarchInit", "category": "DGX Monarch", "input": {"required": inputs}},
        "positional": ["uly2", "local", "not_a_kernel", "", 1, 0, False]}))
    held = json.loads(_run_extension(tmp_path, _SAVED_DRIVER))
    assert held["widgets"] == {"topology": "uly2", "mode": "local", "attention": "TORCH_FLASH"}
    assert held["toasts"] == 1


# Loads one saved node as the frontend does: every widget first takes its saved
# value, listed or not, and then onConfigure runs.
_SAVED_DRIVER = r"""
import { readFileSync } from 'node:fs';
await import('./widgets.js');
const { nodeData, saved, positional } = JSON.parse(readFileSync('case.json', 'utf8'));
function NodeType() {}
globalThis.extension.beforeRegisterNodeDef(NodeType, nodeData);
const node = Object.assign(new NodeType(), { type: nodeData.name, id: 1 });
const values = positional ?? Object.values(saved);
node.widgets = Object.entries(nodeData.input.required).map(([name, [choices, config]], index) => (
    { name, value: index < values.length ? values[index] : config?.default, options: { values: choices } }));
node.onConfigure({ widgets_values: values, ...(saved ? { dgxm_widgets: saved } : {}) });
const out = {};
node.onSerialize(out);
console.log(JSON.stringify({
    widgets: Object.fromEntries(node.widgets.map((w) => [w.name, w.value])),
    resaved: out.dgxm_widgets,
    toasts: globalThis.toasts.length,
}));
"""


# Mirrors the frontend: build the widgets a schema declares, restore the saved
# array by position (frontend 1.57.4 with "Restore widget values by name" off,
# its default), then run the extension's onConfigure.
_DRIVER = r"""
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
await import('./widgets.js');
const load = name => JSON.parse(readFileSync(name, 'utf8'));
const saved = load('saved.json');

function configured(nodeData) {
    function NodeType() {}
    NodeType.prototype = {};
    globalThis.extension.beforeRegisterNodeDef(NodeType, nodeData);
    const node = new NodeType();
    node.type = nodeData.name;
    node.id = saved.id;
    node.widgets = [];
    for (const group of ['required', 'optional']) {
        for (const name of nodeData.input_order[group]) {
            const [kind, config] = nodeData.input[group][name];
            if (!['FLOAT', 'COMBO'].includes(kind)) continue;
            node.widgets.push({ name, value: config.default, options: kind === 'COMBO' ? { values: config.options } : {} });
        }
    }
    saved.widgets_values.forEach((value, index) => { if (node.widgets[index]) node.widgets[index].value = value; });
    node.onConfigure(saved);
    return node;
}
const values = node => Object.fromEntries(node.widgets.map(w => [w.name, w.value]));

const older = configured(load('older.json'));
assert.deepEqual(values(older), { fps: 24, bit_depth: 8, color_space: 'sRGB', codec: 'none' });
const master = configured(load('master.json'));
assert.deepEqual(values(master), { fps: 24, bit_depth: 8, color_space: 'sRGB', chroma_subsampling: 'auto', codec: 'none' });
const out = {};
master.widgets.find(w => w.name === 'codec').value = 'h264';
master.onSerialize(out);
assert.deepEqual(out.dgxm_widgets, { fps: 24, bit_depth: 8, color_space: 'sRGB', chroma_subsampling: 'auto', codec: 'h264' });

// A stock node outside the list keeps the frontend's own restore.
function Other() {}
Other.prototype = {};
globalThis.extension.beforeRegisterNodeDef(Other, { name: 'SaveVideo', category: 'image/video', input: {} });
assert.equal(Other.prototype.onConfigure, undefined);

// Own-key handling keeps __proto__ and Object.prototype keys inert across
// schema defaults, onConfigure restoration and onSerialize output.
const hostileSchema = JSON.parse(
    '{"name":"DGXMonarchProbe","category":"DGX Monarch/test","input":{"required":'
    + '{"__proto__":["COMBO",{"default":"trap","options":["trap"]}],'
    + '"toString":["FLOAT",{"default":7}],"codec":["COMBO",{"default":"none","options":["none","h264"]}]}'
    + ',"optional":{}},"input_order":{"required":["toString","codec"],"optional":[]}}'
);
function Hostile() {}
Hostile.prototype = {};
globalThis.extension.beforeRegisterNodeDef(Hostile, hostileSchema);
const hostile = new Hostile();
hostile.type = 'DGXMonarchProbe';
hostile.id = 99;
hostile.widgets = [
    { name: 'toString', value: 1, options: {} },
    { name: 'codec', value: 'none', options: { values: ['none', 'h264'] } },
    { name: 'constructor', value: 'keep', options: {} },
];
const hostileSave = JSON.parse(
    '{"dgxm_widgets":{"__proto__":{"polluted":true},"codec":"h264","hasOwnProperty":"bogus"}}'
);
hostile.onConfigure(hostileSave);
assert.equal(({}).polluted, undefined);
assert.equal(Object.prototype.polluted, undefined);
assert.deepEqual(values(hostile), { toString: 7, codec: 'h264', constructor: 'keep' });

// Serializing a widget named __proto__ writes an own data property without mutating Object.prototype.
hostile.widgets.push({ name: '__proto__', value: { tainted: true }, options: {} });
const hostileOut = {};
hostile.onSerialize(hostileOut);
assert.equal(Object.prototype.tainted, undefined);
assert.equal(Object.getPrototypeOf(hostileOut.dgxm_widgets), Object.prototype);
assert.equal(Object.hasOwn(hostileOut.dgxm_widgets, '__proto__'), true);
assert.deepEqual(hostileOut.dgxm_widgets['__proto__'], { tainted: true });
assert.equal(hostileOut.dgxm_widgets.codec, 'h264');

// Round-trip the serialized hostile map through JSON into a fresh node's onConfigure.
const restored = new Hostile();
restored.type = 'DGXMonarchProbe';
restored.id = 100;
restored.widgets = [
    { name: 'toString', value: 1, options: {} },
    { name: 'codec', value: 'none', options: { values: ['none', 'h264'] } },
    { name: 'constructor', value: 'keep', options: {} },
    { name: '__proto__', value: 'initial', options: {} },
];
restored.onConfigure(JSON.parse(JSON.stringify(hostileOut)));
assert.equal(Object.prototype.tainted, undefined);
assert.deepEqual(values(restored), {
    toString: 7,
    codec: 'h264',
    constructor: 'keep',
    ['__proto__']: { tainted: true },
});
console.log('heal green');
"""
