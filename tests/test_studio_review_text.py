"""Review settings shows every prompt a job sends, with the companion's own bindings and prompt.

The page reads the texts from the compiled prompt by the bindings of the inspection, so both come
from the companion here and studio/src/reviewSummary.ts runs on them under Node.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from dgx_monarch.studio.workflows import compile_workflow, inspect_workflow
from typescript_helpers import typescript_node

MODULE = Path(__file__).resolve().parents[1] / "studio/src/reviewSummary.ts"
PROMPT = "a {red|blue} fox // note"
INFO = {
    "Encode": {"input": {"required": {"text": ["STRING", {"multiline": True, "dynamicPrompts": True}]}},
               "output": ["CONDITIONING"]},
    "Save": {"input": {"required": {"value": ["CONDITIONING"], "filename_prefix": ["STRING", {"default": "out"}]}},
             "output": [], "output_node": True},
}


def _review(workflow: dict) -> list[dict]:
    node = typescript_node("run Studio's review summary")
    inspected = inspect_workflow(workflow, INFO)
    assert inspected["errors"] == []
    preview = {"id": "review", "prompt": compile_workflow(workflow, INFO)}
    program = (f"import {{ reviewSummary }} from {json.dumps(MODULE.as_uri())};\n"
               f"const texts = reviewSummary({json.dumps(preview)}, {json.dumps(inspected['bindings'])}, false, false).texts;\n"
               "process.stdout.write(JSON.stringify(texts));")
    result = subprocess.run([node, "--input-type=module", "-e", program],
                            capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _held(depth: int) -> dict:
    """A workflow whose prompt sits on the outermost of ``depth`` nested subgraph nodes."""
    graphs = []
    for level in range(depth):
        inner = "Encode" if level == depth - 1 else f"level-{level + 1}"
        graphs.append({
            "id": f"level-{level}", "inputNode": {"id": -10}, "outputNode": {"id": -20},
            "inputs": [{"name": "text", "type": "STRING"}], "outputs": [{"name": "out", "type": "CONDITIONING"}],
            "nodes": [{"id": 5, "type": inner, "widgets_values": ["left inside"],
                       "inputs": [{"name": "text", "link": 1, "widget": {"name": "text"}}]}],
            "links": [{"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 5, "target_slot": 0},
                      {"id": 2, "origin_id": 5, "origin_slot": 0, "target_id": -20, "target_slot": 0}]})
    return {"id": "main", "nodes": [
        {"id": 2, "type": "level-0" if depth else "Encode", "widgets_values": [PROMPT]},
        {"id": 3, "type": "Save", "widgets_values": ["out"], "inputs": [{"name": "value", "link": 1}]},
    ], "links": [[1, 2, 0, 3, 0, "CONDITIONING"]], "definitions": {"subgraphs": graphs},
        "extra": {"frontendVersion": "1.62.3"}}


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_a_prompt_is_shown_however_deep_the_node_that_sends_it_lies(depth):
    row, = _review(_held(depth))
    assert row["text"] == PROMPT
    assert "draft" not in row
    # ComfyUI's page rewrites only a prompt typed on the text node itself.
    assert ("would pick one choice" in row["note"]) == (depth == 0)
    assert "as typed" in row["note"]
