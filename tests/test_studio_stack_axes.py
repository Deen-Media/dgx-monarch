"""Studio's page and companion hold the same grid axes back while a draft has a LoRA stack.

The companion refuses an axis on an input that the stack writes over
(lora_graph.stack_inputs), and Grids says so at the axis before the check
(studio/src/stackAxis.ts). Both read the same bindings here, from every workflow
of the repository that holds a LoRA loader and from small graphs of other shapes.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from dgx_monarch.studio.lora_graph import LORA_NODES, stack_inputs
from dgx_monarch.studio.workflows import inspect_workflow
from typescript_helpers import typescript_node

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "studio/src/stackAxis.ts"
OBJECT_INFO = json.loads((ROOT / "tests/fixtures/studio/object_info_bundled.json").read_text())
WORKFLOWS = sorted(path for folder in ("example_workflows", "tests/fixtures/workflows")
                   for path in (ROOT / folder).rglob("*.json")
                   if any(f'"{kind}"' in path.read_text() for kind in LORA_NODES))
LOADER = {"input": {"required": {"model": ["MODEL"], "lora_name": [["a", "b"], {}],
                                 "strength_model": ["FLOAT", {"default": 1.0}]}}, "output": ["MODEL"]}
SMALL_INFO = {"LoraLoaderModelOnly": LOADER,
              "Render": {"input": {"required": {"model": ["MODEL"], "strength_model": ["FLOAT", {"default": 1.0}],
                                                "steps": ["INT", {"default": 4}]}}, "output": []}}


def loader(nid: int, link: int | None = None, mode: int = 0) -> dict:
    return {"id": nid, "type": "LoraLoaderModelOnly", "mode": mode, "widgets_values": ["a", 1.0], "outputs": [],
            "inputs": [{"name": "strength_model", "type": "FLOAT", "link": link, "widget": {"name": "strength_model"}}]}


def primitive(nid: int, mode: int = 0) -> dict:
    return {"id": nid, "type": "PrimitiveNode", "mode": mode, "widgets_values": [0.5], "inputs": [],
            "outputs": [{"name": "FLOAT", "type": "FLOAT"}]}


def graph(nodes: list[dict], links: list[list], **more: object) -> dict:
    return {"id": "root", "nodes": nodes, "links": links, **more}


def subgraph(nodes: list[dict], links: list[list], inputs: list[dict]) -> dict:
    return {"id": "sub", "name": "sub", "nodes": nodes, "links": links, "inputs": inputs, "outputs": [],
            "inputNode": {"id": -10}, "outputNode": {"id": -20}}


def instance(nid: int, link: int | None = None, mode: int = 0) -> dict:
    return {"id": nid, "type": "sub", "mode": mode, "outputs": [], "widgets_values": [],
            "inputs": [] if link is None else [{"name": "strength", "type": "FLOAT", "link": link}]}


REROUTE = {"id": 7, "type": "Reroute", "inputs": [{"name": "", "type": "*", "link": 1}],
           "outputs": [{"name": "", "type": "FLOAT"}]}
RENDER = {"id": 3, "type": "Render", "widgets_values": [1.0, 4], "outputs": [],
          "inputs": [{"name": "strength_model", "type": "FLOAT", "link": 2, "widget": {"name": "strength_model"}}]}
INNER = {"definitions": {"subgraphs": [subgraph([loader(9)], [], [])]}}
FED = {"definitions": {"subgraphs": [subgraph([loader(9, 5)], [[5, -10, 0, 9, 0, "FLOAT"]],
                                              [{"name": "strength", "type": "FLOAT"}])]}}
SHAPES = {
    "an API prompt": ({"2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "a", "strength_model": 1.0}},
                       "3": {"class_type": "Render", "inputs": {"strength_model": 1.0, "steps": 4}}}, 2),
    "a muted loader": (graph([loader(2, mode=2), loader(4)], []), 2),
    "a bypassed loader": (graph([loader(2, mode=4)], []), 0),
    "a primitive that feeds a loader": (graph([primitive(1), loader(2, 1)], [[1, 1, 0, 2, 0, "FLOAT"]]), 3),
    "a primitive through a reroute": (graph([primitive(1), REROUTE, loader(2, 2)],
                                            [[1, 1, 0, 7, 0, "FLOAT"], [2, 7, 0, 2, 0, "FLOAT"]]), 3),
    "a primitive that feeds another node": (graph([primitive(1), RENDER, loader(2)], [[2, 1, 0, 3, 0, "FLOAT"]]), 2),
    "a primitive that feeds both": (graph([primitive(1), RENDER, loader(2, 1)],
                                          [[1, 1, 0, 2, 0, "FLOAT"], [2, 1, 0, 3, 0, "FLOAT"]]), 3),
    "two instances of a subgraph": (graph([instance(5), instance(6)], [], **INNER), 4),
    "a muted instance beside a live one": (graph([instance(5), instance(6, mode=2)], [], **INNER), 2),
    "a primitive outside the subgraph it feeds": (graph([primitive(1), instance(5, 1)], [[1, 1, 0, 5, 0, "FLOAT"]], **FED), 2),
}


def page(cases: list[dict]) -> list[dict[str, str]]:
    """What the page holds back in each workflow, by binding, with the loader input it names."""
    program = (f"import {{ readFileSync }} from 'node:fs';\nimport {{ stackedInputs }} from {json.dumps(MODULE.as_uri())};\n"
               "const cases = JSON.parse(readFileSync(0, 'utf8'));\nconst stack = [{ id: 'a', name: 'a', enabled: true, "
               "model_strength: 1 }];\nprocess.stdout.write(JSON.stringify(cases.map(({ workflow, bindings }) => "
               "Object.fromEntries(stackedInputs({ workflow, lora_stack: stack }, bindings)))));")
    result = subprocess.run([typescript_node("run Studio's axis rule"), "--input-type=module", "-e", program],
                            input=json.dumps(cases), capture_output=True, text=True, timeout=60, check=True)
    return json.loads(result.stdout)


def both(workflow: dict, info: dict) -> tuple[dict[str, str], dict[str, str]]:
    bindings = inspect_workflow(workflow, info)["bindings"]
    [shown] = page([{"workflow": workflow, "bindings": bindings}])
    return shown, stack_inputs(workflow, bindings)


def test_every_workflow_with_a_lora_loader_holds_the_same_axes_on_both_sides():
    assert len(WORKFLOWS) >= 20
    cases = []
    for path in WORKFLOWS:
        workflow = json.loads(path.read_text())
        cases.append({"workflow": workflow, "bindings": inspect_workflow(workflow, OBJECT_INFO)["bindings"]})
    for path, case, shown in zip(WORKFLOWS, cases, page(cases), strict=True):
        refused = stack_inputs(case["workflow"], case["bindings"])
        assert refused, path.name
        assert shown == refused, path.name


@pytest.mark.parametrize("shape", SHAPES)
def test_a_graph_of_each_shape_holds_the_same_axes_on_both_sides(shape):
    workflow, count = SHAPES[shape]
    shown, refused = both(workflow, SMALL_INFO)
    assert shown == refused
    assert len(refused) == count
