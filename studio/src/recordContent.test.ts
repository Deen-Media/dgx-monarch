import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { missingContent, recordContent, savedWorkflow } from './recordContent.ts';
import { componentFunctions } from './renderHarness.js';
import { emptyDraft } from './model.ts';
import type { RecordData, RecordKind } from './contracts.ts';

const originalDraft = {
  ...emptyDraft(),
  workflow: { '1': { class_type: 'Render', inputs: { seed: 7 } } },
  values: { 'root:1:seed': 7 },
};
const otherWorkspace = {
  draft: {
    ...emptyDraft(),
    workflow: { '2': { class_type: 'Other', inputs: { seed: 99 } } },
    values: { 'root:2:seed': 99 },
  },
  selectedArtifactId: 'new-output',
  activeJobIds: ['new-job'],
  layout: { width: 500, showTelemetry: false, showConsole: true },
};

for (const kind of ['presets', 'sessions', 'workflows'] as RecordKind[]) {
  test(`renaming a saved ${kind} record preserves its captured content across workspace changes`, () => {
    const saved: RecordData = {
      name: 'Original',
      draft: originalDraft,
      workflow: originalDraft.workflow,
      selected_artifact_id: 'old-output',
      active_job_ids: ['old-job'],
      layout: { width: 300, showTelemetry: true, showConsole: false },
      notes: 'Retained notes',
      extension: { future: true },
    };
    const before = structuredClone(saved);
    const updated = {
      ...recordContent(kind, saved, otherWorkspace),
      name: 'Renamed',
      project_ids: ['new-project'],
    };
    assert.deepEqual(updated, { ...before, name: 'Renamed', project_ids: ['new-project'] });
    assert.deepEqual(saved, before);
  });
}

test('new presets, sessions and workflows capture the current workspace', () => {
  assert.deepEqual(recordContent('presets', null, otherWorkspace), { draft: otherWorkspace.draft });
  assert.deepEqual(recordContent('sessions', null, otherWorkspace), {
    draft: otherWorkspace.draft,
    selected_artifact_id: 'new-output',
    active_job_ids: ['new-job'],
    layout: otherWorkspace.layout,
  });
  assert.deepEqual(recordContent('workflows', null, otherWorkspace), {
    workflow: otherWorkspace.draft.workflow,
  });
});

test('editing metadata on saved records preserves BigInt seeds above 2**53 - 1', () => {
  const bigSeed = 9007199254740993n;
  const saved: RecordData = {
    name: 'Exact workflow',
    workflow: { '1': { class_type: 'KSampler', inputs: { seed: bigSeed } } },
    grid_request: {
      draft: { workflow: { '1': { inputs: { seed: bigSeed } } }, values: { 'root:1:seed': bigSeed } },
      axes: [{ name: 'root:1:seed', values: [bigSeed] }],
    },
  };
  const updated = { ...recordContent('workflows', saved, otherWorkspace), name: 'Renamed' };
  assert.equal(
    (updated.workflow as Record<string, { inputs: { seed: unknown } }>)['1'].inputs.seed,
    bigSeed,
  );
  const expUpdated = { ...recordContent('experiments', saved, otherWorkspace), name: 'Renamed exp' };
  assert.equal(
    (expUpdated.grid_request as { axes: Array<{ values: unknown[] }> }).axes[0].values[0],
    bigSeed,
  );
});

test('a workflows record needs a workflow, and an older one without it says so when loaded', async () => {
  const empty = { ...otherWorkspace, draft: emptyDraft() };
  assert.match(missingContent('workflows', empty.draft), /^Load a workflow in Create first\./);
  assert.equal(missingContent('workflows', otherWorkspace.draft), '');
  // A preset or a session keeps the draft's other fields, so neither needs one.
  for (const kind of ['presets', 'sessions', 'styles', 'projects'] as RecordKind[])
    assert.equal(missingContent(kind, empty.draft), '');
  assert.equal(savedWorkflow({ workflow: originalDraft.workflow }), originalDraft.workflow);
  assert.throws(
    () => savedWorkflow({ name: 'Plan' }),
    /^Error: The record Plan was saved without a workflow, so there is nothing to load\./,
  );
  // The shipped loader takes that path: it reports the reason and inspects nothing.
  const code = await componentFunctions('./App.svelte', ['applyRecord']);
  const inspected: unknown[] = [],
    failed: unknown[] = [];
  const applyRecord = new Function(
    'savedWorkflow',
    'inspect',
    'fail',
    `'use strict'; ${code} return applyRecord;`,
  )(
    savedWorkflow,
    async (workflow: unknown) => inspected.push(workflow),
    (cause: Error) => failed.push(cause.message),
  );
  await applyRecord({ id: 'r', data: { name: 'Plan' } }, 'workflows');
  assert.deepEqual(inspected, []);
  assert.match(String(failed[0]), /saved without a workflow/);
  await applyRecord({ id: 'r', data: { workflow: originalDraft.workflow } }, 'workflows');
  assert.deepEqual(inspected, [originalDraft.workflow]);
});

test('Library says that a workflow is missing where Save workflows would be pressed', async () => {
  const source = await readFile(
    new URL('./views/WorkspaceRecords.svelte', import.meta.url),
    'utf8',
  );
  assert.match(
    source,
    /const missing = \$derived\(selectedRecord \? '' : missingContent\(recordKind, draft\)\)/,
  );
  assert.match(source, /\{#if missing\}<p id="record-missing"[^>]*>\{missing\}<\/p>/);
  assert.match(source, /disabled=\{busy \|\| !recordName\.trim\(\) \|\| !!missing\}/);
});
