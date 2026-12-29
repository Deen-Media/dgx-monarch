"""A seed above 2**53 keeps every digit from a workflow file to the stored job.

ComfyUI seeds reach 2**64 - 1, while JavaScript's own numbers hold whole numbers
exactly only up to 2**53 - 1. These tests run the page's own modules under Node
against the real companion routes: the file is read, inspected, checked field by
field and sent as Create does, and an in-process driver takes the prompt.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from test_studio_integration import companion
from typescript_helpers import typescript_node

ROOT = Path(__file__).resolve().parents[1]
MAX_SEED = 2**64 - 1
# What Create does with an imported file up to Generate, in the page's own functions.
PAGE = """
import { StudioClient } from 'SOURCE/api.ts';
import { readExactFile, readExactJSON, writeExactJSON } from 'SOURCE/exactJson.ts';
import { fieldIssues, issueText } from 'SOURCE/fieldIssues.ts';
import { emptyDraft } from 'SOURCE/model.ts';
import { inspectDraft } from 'SOURCE/workflowInspector.ts';
let text = '';
for await (const part of process.stdin) text += part;
const { base, token, file } = JSON.parse(text);
const send = globalThis.fetch;
globalThis.fetch = (path, options) => send(base + path, options);
const client = new StudioClient(token);
const { bindings, patch } = await inspectDraft(client, readExactFile(file), 'Graph');
const draft = { ...emptyDraft(), ...patch, seed_policy: 'fixed' };
const refused = fieldIssues(bindings, draft.values, draft.workflow).map(issueText);
const answer = { refused, exported: writeExactJSON(draft.workflow) };
if (!refused.length) {
  const preview = await client.request('/jobs/preview', draft, 'POST', readExactJSON);
  answer.reviewed = writeExactJSON(preview.prompt);
  const request = { preview_id: preview.id, idempotency_key: 'one-large-seed' };
  answer.job = (await client.request('/jobs', request, 'POST', readExactJSON)).id;
}
process.stdout.write(JSON.stringify(answer));
""".replace("SOURCE", (ROOT / "studio/src").as_uri())


def workflow_with(seed: int) -> dict:
    workflow = json.loads((ROOT / "tests/fixtures/studio/app_mode_canonical.json").read_text())
    workflow["nodes"][1]["widgets_values"][0] = seed
    return workflow


async def generate(system, workflow: dict) -> dict:
    """Import the workflow's text on the page and press Generate; the companion answers in this process."""
    node = typescript_node("run Create's import")
    page = await asyncio.create_subprocess_exec(
        node, "--input-type=module", "-e", PAGE, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    given = {"base": str(system.browser.make_url("/")).rstrip("/"), "file": json.dumps(workflow),
             "token": system.headers["Authorization"].removeprefix("Bearer ")}
    out, err = await asyncio.wait_for(page.communicate(json.dumps(given).encode()), timeout=60)
    assert page.returncode == 0, err.decode()
    return json.loads(out)


def test_the_largest_seed_reaches_the_driver_and_the_record_digit_for_digit(tmp_path, monkeypatch):
    workflow = workflow_with(MAX_SEED)

    async def scenario():
        async with companion(tmp_path, monkeypatch) as system:
            answer = await generate(system, workflow)
            assert answer["refused"] == []
            assert json.loads(answer["exported"]) == workflow
            assert json.loads(answer["reviewed"])["2"]["inputs"]["seed"] == MAX_SEED
            stored = await system.store.wait_state("jobs", answer["job"], "queued")
            record = await system.browser.get(f"/api/v1/jobs/{answer['job']}", headers=system.headers)
            record = json.loads(await record.text())
            return system.protocol.submissions, stored, record

    submissions, stored, record = asyncio.run(scenario())
    assert [body["prompt"]["2"]["inputs"]["seed"] for body in submissions] == [MAX_SEED]
    for job in (stored, record):
        frozen = job["submission"]
        assert frozen["prompt"]["2"]["inputs"]["seed"] == MAX_SEED
        assert frozen["effective"]["seeds"] == {"2.seed": MAX_SEED}
        assert frozen["requested"]["values"]["main:2:seed"] == MAX_SEED
        assert frozen["requested"]["workflow"] == frozen["workflow"] == workflow


def test_a_seed_above_the_inputs_own_maximum_is_refused_by_name(tmp_path, monkeypatch):
    async def scenario():
        async with companion(tmp_path, monkeypatch) as system:
            answer = await generate(system, workflow_with(MAX_SEED + 1))
            return answer, system.protocol.submissions, system.store.list("jobs")

    answer, submissions, jobs = asyncio.run(scenario())
    assert answer["refused"] == [f"seed on node 2 (Duplicate label): Maximum {MAX_SEED}."]
    assert "job" not in answer and submissions == [] and jobs == []
