import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as artifactDraft from './artifactDraft.ts';
import type { Artifact } from './contracts.ts';
import { InspectionGuard, droppedInspection } from './inspectionGuard.ts';
import { exactJob } from './jobProvenance.ts';
import { emptyDraft, type Draft } from './model.ts';
import { componentFunctions } from './renderHarness.js';
import { freshGraphNotice, inspectDraft, rebuildBindings } from './workflowInspector.ts';
import { typedJSON } from './workflowLayout.ts';

// Run the shipped App handlers on one tab's draft: connecting, editing, Undo and Reuse settings.
const code = await componentFunctions('./App.svelte', [
  'withBusy',
  'connect',
  'importDraft',
  'setNotice',
  'fail',
  'changeDraft',
  'undo',
  'inspect',
  'loadArtifact',
  'applyRecord',
]);
const graph = { nodes: [{ id: 6, type: 'CLIPTextEncode' }] };
const kept: Draft = {
  ...emptyDraft(),
  workflow: graph,
  workflowName: 'kroma',
  values: { 'main:6:text': 'a red fox' },
};
interface Page {
  answer: (path: string, body?: { workflow?: unknown }) => unknown;
}
/** The page over `start`, with a companion that `page.answer` speaks for. */
function app(start: Draft, page: Page) {
  const client = () => ({
    request: async (path: string, body?: { workflow?: unknown }) => page.answer(path, body),
  });
  const connection = {
    catalog: {},
    client: client(),
    fromLink: false,
    snapshot: { artifacts: [] },
    degradedNotice: () => '',
    connect: async () => void (connection.client = client()),
  };
  const view = new Function(
    'draft',
    'connection',
    'helpers',
    `'use strict';
    const { InspectionGuard, droppedInspection, inspectDraft, rebuildBindings, freshGraphNotice,
      typedJSON, exactJob, artifactDraft, droppedReuse, reuseNotice } = helpers;
    let undoDraft = null, undoWorkflowId = '', undoText = '', workflowId = '', dirty = false, error = '',
      notice = '', bindings = [], connections = [], bindingErrors = [], rawWorkflow = '',
      controlTab = 'inputs', pendingActions = 0, busy = false;
    const guard = new InspectionGuard(), submission = { preview: null, connected() {} },
      tracker = {}, sessionStorage = { getItem: () => null };
    const $state = { snapshot: (value) => value };
    const errorText = (cause) => (typeof cause === 'string' ? cause : cause.message);
    let view = '', width = 0, showTelemetry = false, showConsole = false;
    const restoreDraft = (value) => value;
    const navigate = (id) => void (view = id), refresh = async () => {}, recoverSubmission = async () => {};
    ${code}
    return {
      connect, changeDraft, undo, inspect, loadArtifact, fail, applyRecord,
      open: (tab, text) => { controlTab = tab; rawWorkflow = text; },
      review: () => { submission.preview = { id: 'reviewed' }; },
      state: () => ({ draft, undoDraft, workflowId, dirty, error, notice, bindings, controlTab,
        rawWorkflow, view, preview: submission.preview }),
    };`,
  )(start, connection, {
    InspectionGuard,
    droppedInspection,
    inspectDraft,
    rebuildBindings,
    freshGraphNotice,
    typedJSON,
    exactJob,
    droppedReuse: undefined,
    ...artifactDraft,
  });
  return { ...view, connection };
}
const inspected = (_path: string, body?: { workflow?: unknown }) => ({
  workflow: structuredClone(body?.workflow),
  bindings: [
    { id: 'main:6:text', resolved: true, value: '' },
    { id: 'main:8:steps', resolved: true, value: 20 },
  ],
});

test('a reconnect reads the inputs again and is no draft change', async () => {
  const page = app(kept, { answer: inspected });
  await page.connect();
  const first = page.state();
  assert.equal(first.error, '');
  assert.equal(first.bindings.length, 2, 'a restored draft gets its inputs');
  assert.deepEqual(first.draft.values, { 'main:6:text': 'a red fox', 'main:8:steps': 20 });
  assert.notEqual(first.rawWorkflow, '', 'and its JSON for Layout');
  assert.equal(first.undoDraft, null, 'opening the page is nothing to undo');
  assert.equal(first.dirty, false);

  await page.inspect(graph, 'kroma', true, 'bundled/kroma');
  page.changeDraft({ values: { ...page.state().draft.values, 'main:8:steps': 8 } });
  page.open('layout', '{ "nodes": [ typed');
  page.review();
  const before = page.state();
  await page.connect();
  const after = page.state();
  assert.equal(after.undoDraft, before.undoDraft, 'Undo still takes back the last edit');
  assert.equal(after.workflowId, 'bundled/kroma', 'the Workflow box keeps its choice');
  assert.equal(after.controlTab, 'layout');
  assert.equal(after.rawWorkflow, '{ "nodes": [ typed', 'JSON typed but not applied stays');
  assert.deepEqual(after.draft.values, before.draft.values);
  assert.equal(after.preview, null, 'a review from the earlier connection is gone');
  await page.undo();
  assert.equal(page.state().draft.values['main:8:steps'], 20);
});

test('only the first read of the inputs may leave the Inputs tab or fill the JSON box', async () => {
  let stopped = true;
  const answer = (path: string, body?: { workflow?: unknown }) => {
    if (stopped) throw new Error('The driver is not running.');
    return inspected(path, body);
  };
  const started = async (tab: string, text = '') => {
    stopped = true;
    const page = app(kept, { answer });
    await page.connect();
    assert.match(page.state().error, /not running/);
    assert.equal(page.state().bindings.length, 0);
    page.open(tab, text);
    stopped = false;
    await page.connect();
    assert.equal(page.state().bindings.length, 2, 'the inputs are read once the driver runs');
    return page;
  };
  assert.equal((await started('assets')).state().controlTab, 'assets', 'an opened tab stays');
  const typed = (await started('workflow', '{ typed')).state();
  assert.equal(typed.controlTab, 'workflow');
  assert.equal(typed.rawWorkflow, '{ typed');
  // The graph has no prominent input, so an untouched Inputs tab moves on, once.
  const page = await started('inputs');
  assert.equal(page.state().controlTab, 'advanced');
  assert.notEqual(page.state().rawWorkflow, '');
  page.open('inputs', '');
  await page.connect();
  assert.equal(page.state().controlTab, 'inputs');
  assert.equal(page.state().rawWorkflow, '', 'a JSON box emptied to paste into stays empty');
  // An answer that lists issues and no input is a read too.
  const errors = ['The workflow has no supported node.'];
  const empty = app(kept, { answer: (_, body) => ({ ...body, bindings: [], errors }) });
  await empty.connect();
  empty.open('inputs', '');
  await empty.connect();
  assert.equal(empty.state().controlTab, 'inputs');
  assert.equal(empty.state().rawWorkflow, '');
});

test('Undo brings back JSON text that was not checked yet, and keeps text typed since', async () => {
  const page = app(kept, { answer: inspected });
  await page.connect();
  const own = page.state().rawWorkflow;
  page.open('layout', '{ "nodes": [ typed');
  await page.inspect({ nodes: [{ id: 1, type: 'LoadImage' }] }, 'mine.json');
  assert.doesNotMatch(
    page.state().rawWorkflow,
    /typed/,
    'the box shows the workflow that was loaded',
  );
  await page.undo();
  assert.equal(page.state().draft.workflowName, 'kroma');
  assert.equal(page.state().rawWorkflow, '{ "nodes": [ typed');
  // Text typed after an edit is not taken away by the Undo of that edit.
  page.changeDraft({ operation: 'edit' });
  page.open('layout', '{ "nodes": [ typed more');
  await page.undo();
  assert.equal(page.state().rawWorkflow, '{ "nodes": [ typed more');
  // A box that shows the draft's own workflow follows the draft.
  page.open('layout', own);
  page.changeDraft({ operation: 'edit' });
  await page.undo();
  assert.equal(page.state().rawWorkflow, own);
});

test('a load judges its own errors only, so an older banner does not stop it half way', async () => {
  for (const kind of ['presets', 'sessions']) {
    let refuse = false;
    const answer = (path: string, body?: { workflow?: unknown }) => {
      if (refuse) throw new Error('The driver is not running.');
      return inspected(path, body);
    };
    const page = app(kept, { answer });
    page.fail('An older action was refused.');
    await page.applyRecord({ id: 'r', data: { draft: emptyDraft() } }, kind);
    assert.equal(page.state().error, '', kind);
    assert.equal(page.state().view, 'workspace');
    assert.match(page.state().notice, /Draft replaced from saved record/);
    page.fail('An older action was refused.');
    await page.undo();
    assert.equal(page.state().error, '');
    assert.equal(page.state().notice, 'Draft change undone.');
    // The load's own failure still stands, and says why Create did not open.
    refuse = true;
    await page.applyRecord({ id: 'r', data: { draft: kept } }, kind);
    assert.match(page.state().error, /not running/);
  }
});

test('Undo brings back the Workflow choice with the draft it belongs to', async () => {
  const page = app(kept, { answer: inspected });
  await page.connect();
  await page.inspect(graph, 'kroma', true, 'bundled/kroma');
  page.changeDraft({ operation: 'edit' });
  await page.undo();
  assert.equal(page.state().workflowId, 'bundled/kroma', 'an edit of the picked workflow');
  // Undo is its own inverse, and another graph in between takes the choice with it.
  const other = { nodes: [{ id: 1, type: 'LoadImage' }] };
  await page.inspect(other, 'mine.json');
  assert.equal(page.state().workflowId, '');
  await page.undo();
  assert.equal(page.state().draft.workflowName, 'kroma');
  assert.equal(page.state().workflowId, 'bundled/kroma');
  await page.undo();
  assert.equal(page.state().draft.workflowName, 'mine.json');
  assert.equal(page.state().workflowId, '');
});

test('Undo keeps the Workflow choice when its inspection fails', async () => {
  let stopped = false;
  const answer = (path: string, body?: { workflow?: unknown }) => {
    if (stopped) throw new Error('The driver is not running.');
    return inspected(path, body);
  };
  const page = app(kept, { answer });
  await page.inspect(graph, 'kroma', true, 'bundled/kroma');
  page.changeDraft({ operation: 'edit' });
  stopped = true;
  await page.undo();
  assert.match(page.state().error, /not running/);
  assert.equal(page.state().draft.operation, 'image');
  assert.equal(page.state().workflowId, 'bundled/kroma');
  // The next connect reads the inputs and leaves the choice alone.
  stopped = false;
  await page.connect();
  assert.equal(page.state().bindings.length, 2);
  assert.equal(page.state().workflowId, 'bundled/kroma');
});

const output = { id: 'out', job_id: 'job-1', kind: 'image' } as Artifact;
const record = {
  id: 'job-1',
  state: 'succeeded',
  submission: { requested: { workflowName: 'kroma', values: {} }, workflow: graph },
};

test('Reuse settings says so when the draft or the connection changed while it read', async () => {
  let page: ReturnType<typeof app>;
  let meanwhile = () => {};
  const answer = (path: string, body?: { workflow?: unknown }) => {
    if (!path.startsWith('/jobs/')) return inspected(path, body);
    meanwhile();
    return record;
  };
  page = app(kept, { answer });
  await page.loadArtifact(output);
  assert.equal(page.state().error, '');
  assert.equal(page.state().notice, 'Recorded settings loaded into a new editable draft.');

  page = app(kept, { answer });
  meanwhile = () => page.changeDraft({ values: { 'main:6:text': 'typed meanwhile' } });
  await page.loadArtifact(output);
  assert.equal(page.state().draft.values['main:6:text'], 'typed meanwhile', 'the edit stays');
  assert.match(
    page.state().error,
    /^The recorded settings were not loaded, because the draft's workflow or its values changed .* Press the button again/,
  );
  // Another draft control does not stop the load: the record replaces it, and Undo brings it back.
  page = app(kept, { answer });
  meanwhile = () => page.changeDraft({ operation: 'edit', seed_policy: 'fixed' });
  await page.loadArtifact(output);
  assert.equal(page.state().error, '');
  assert.equal(page.state().draft.operation, 'image');
  await page.undo();
  assert.equal(page.state().draft.operation, 'edit');
  assert.equal(page.state().draft.seed_policy, 'fixed');
  page = app(kept, { answer });
  meanwhile = () => (page.connection.client = { request: async () => ({}) });
  await page.loadArtifact(output);
  assert.match(page.state().error, /because the companion connection changed/);
  // A second press replaces the first one, which then has nothing to say.
  page = app(kept, { answer });
  meanwhile = () => {
    meanwhile = () => {};
    void page.loadArtifact(output);
  };
  await page.loadArtifact(output);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(page.state().error, '');
  assert.equal(page.state().notice, 'Recorded settings loaded into a new editable draft.');
});

test('Load the newer draft reports a refused read in the page', () => {
  const source = readFileSync(new URL('./App.svelte', import.meta.url), 'utf8');
  // withBusy shows what loadNewer or the inspection after it throws.
  assert.match(
    source,
    /onload=\{\(\) => void withBusy\(\(\) => importDraft\(autosave\.loadNewer\(\)\)\)\}/,
  );
});
