import test from 'node:test';
import assert from 'node:assert/strict';
import { StudioClient, checkImportFile, checkRequestBody, requestLimit } from './api.ts';
import { readExactFile, readExactJSON, writeExactJSON } from './exactJson.ts';
import { bindingError, emptyDraft, restoreDraft, type Draft } from './model.ts';
import { inspectDraft } from './workflowInspector.ts';
import { unchangedWorkflow } from './workflowLayout.ts';
import { componentFunctions } from './renderHarness.js';

// A workflow a script wrote: a seed, and a number no field shows, which a double cannot hold.
const SCRIPTED =
  '{"nodes":[{"id":8,"type":"Custom","properties":{"big":-9007199254740993},"widgets_values":[18446744073709551615,"fixed",1.5]}]}';
// The same workflow as a browser writes it: every number is a double's shortest text.
const BROWSER =
  '{"nodes":[{"id":8,"type":"Custom","properties":{"big":-9007199254740992},"widgets_values":[18446744073709552000,"fixed",1.5]}]}';
// A number no browser can hold, which would be sent as null.
const HUGE = '{"nodes":[{"id":8,"type":"Custom","widgets_values":[1e400]}]}';
const file = (text: string, name = 'graph.json') => ({
  name,
  size: text.length,
  text: async () => text,
});
const helpers = {
  checkImportFile,
  checkRequestBody,
  readExactFile,
  restoreDraft,
  requestLimit,
};
const names = Object.keys(helpers).join(', ');

const generationCode = await componentFunctions('./views/Generation.svelte', ['importWorkflow']);
function create() {
  const inspected: unknown[] = [],
    failed: string[] = [];
  const importWorkflow = new Function(
    'helpers',
    'inspected',
    'failed',
    `'use strict';
    const { checkImportFile, checkRequestBody, readExactFile } = helpers;
    const requestLimit = 4 * 1024 * 1024;
    const inspect = async (workflow, name) => { inspected.push([workflow, name]); };
    const fail = (cause) => failed.push(cause instanceof Error ? cause.message : String(cause));
    ${generationCode}
    return importWorkflow;`,
  )(helpers, inspected, failed);
  return { importWorkflow, inspected, failed };
}

test('Import JSON reads every digit of a workflow file and refuses a number no browser holds', async () => {
  const view = create();
  for (const text of [SCRIPTED, BROWSER]) await view.importWorkflow(file(text));
  assert.deepEqual(view.failed, []);
  assert.deepEqual(view.inspected, [
    [readExactJSON(SCRIPTED), 'graph.json'],
    [readExactJSON(BROWSER), 'graph.json'],
  ]);
  await view.importWorkflow(file(HUGE));
  assert.equal(view.inspected.length, 2, 'a changed workflow never reaches the draft');
  assert.match(view.failed[0], /^nodes\.0\.widgets_values\.0 is 1e400, a number too large /);
});

const layoutCode = await componentFunctions('./components/WorkflowLayout.svelte', [
  'validateEdited',
]);
function layout(rawWorkflow: string, current: unknown) {
  const inspected: unknown[] = [],
    failed: string[] = [];
  new Function(
    'helpers',
    'unchangedWorkflow',
    'rawWorkflow',
    'draft',
    'inspected',
    'failed',
    `'use strict';
    const { ${names} } = helpers;
    const $state = { snapshot: (value) => value };
    const inspect = (workflow, name, unchanged) => inspected.push([workflow, name, unchanged]);
    const fail = (cause) => failed.push(cause instanceof Error ? cause.message : String(cause));
    ${layoutCode}
    validateEdited();`,
  )(
    helpers,
    unchangedWorkflow,
    rawWorkflow,
    { workflow: current, workflowName: 'Graph' },
    inspected,
    failed,
  );
  return { inspected, failed };
}

test('Validate edited workflow keeps every digit and knows its own text as unchanged', () => {
  const typed = layout(SCRIPTED, JSON.parse(BROWSER));
  assert.deepEqual(typed.failed, []);
  assert.deepEqual(typed.inspected, [[readExactJSON(SCRIPTED), 'Graph', false]]);
  // The text Studio itself wrote for the draft's workflow validates as unchanged.
  for (const text of [SCRIPTED, BROWSER]) {
    const own = writeExactJSON(readExactJSON(text));
    assert.deepEqual(layout(own, readExactJSON(text)).inspected, [
      [readExactJSON(text), 'Graph', true],
    ]);
  }
  assert.match(layout(HUGE, null).failed[0], /^nodes\.0\.widgets_values\.0 is 1e400, /);
  assert.match(layout('{"nodes":', null).failed[0], /JSON/);
});

test('what Export on Create writes comes back through Import JSON and Layout digit for digit', async (t) => {
  const sent: string[] = [];
  const realFetch = globalThis.fetch;
  t.after(() => (globalThis.fetch = realFetch));
  // The companion answers with the workflow it was sent and its inputs.
  globalThis.fetch = async (_input, options) => {
    const text = String(options?.body);
    sent.push(text);
    const seed = '{"id":"8.seed","type":"INT","value":18446744073709551615}';
    return new Response(`${text.slice(0, -1)},"bindings":[${seed}]}`, { status: 200 });
  };
  const inspect = (workflow: unknown) =>
    inspectDraft(new StudioClient('tok'), workflow as NonNullable<Draft['workflow']>, 'Graph');
  const exported = writeExactJSON((await inspect(readExactJSON(SCRIPTED))).patch.workflow);
  const view = create();
  await view.importWorkflow(file(exported));
  const box = layout(exported, null);
  assert.deepEqual([...view.failed, ...box.failed], []);
  for (const [workflow] of [view.inspected[0], box.inspected[0]] as [unknown][]) {
    const loaded = await inspect(workflow);
    assert.equal(sent.at(-1), `{"workflow":${SCRIPTED}}`);
    assert.equal(loaded.patch.values['8.seed'], 18446744073709551615n);
    assert.equal(loaded.rawWorkflow, exported);
    assert.equal(writeExactJSON(loaded.patch.workflow), exported);
  }
  assert.equal(sent.length, 3);
});

const settingsCode = await componentFunctions('./views/Settings.svelte', ['importDraftFile']);
function settings() {
  const imported: unknown[] = [],
    failed: string[] = [];
  const importDraftFile = new Function(
    'helpers',
    'imported',
    'failed',
    `'use strict';
    const { ${names} } = helpers;
    const capabilities = {};
    const onimport = async (draft) => { imported.push(draft); };
    const fail = (cause) => failed.push(cause instanceof Error ? cause.message : String(cause));
    ${settingsCode}
    return importDraftFile;`,
  )(helpers, imported, failed);
  return { importDraftFile, imported, failed };
}

test('Import draft reads what Export draft writes, digit for digit, and clears the file choice', async () => {
  const view = settings();
  const draft = {
    ...emptyDraft(),
    workflow: readExactJSON(SCRIPTED),
    workflowName: 'Scripted',
    values: { '8.seed': 9007199254740993n, '8.cfg': 3.5, '8.steps': 20 },
  } as unknown as Draft;
  const written = writeExactJSON(draft);
  assert.match(written, /"8\.seed": 9007199254740993\b/);
  const input = { files: [file(written, 'draft.json')], value: 'C:\\fakepath\\draft.json' };
  await view.importDraftFile(input);
  assert.deepEqual(view.failed, []);
  assert.equal(input.value, '', 'the same file can be chosen again');
  assert.equal(writeExactJSON(view.imported[0]), written);
  assert.equal((view.imported[0] as Draft).values['8.seed'], 9007199254740993n);
  const plain = { files: [file(`{"workflow":${BROWSER},"workflowName":"Plain"}`)], value: 'x' };
  await view.importDraftFile(plain);
  assert.equal(view.imported.length, 2);
  // A number no browser can hold would be sent as null, so that file is still refused by name.
  const huge = { files: [file('{"workflow":{"nodes":[]},"values":{"8.cfg":1e400}}')], value: 'x' };
  await view.importDraftFile(huge);
  assert.equal(view.imported.length, 2);
  assert.match(view.failed[0], /values\.8\.cfg is 1e400, a number too large/);
});

test('an INT field takes a large whole number it holds exactly, within its own limits', () => {
  const seed = {
    id: 'root:1:seed',
    resolved: true,
    schema: { type: 'INT', min: 0, max: 18446744073709551615n as unknown as number },
  };
  assert.equal(bindingError(seed, 18446744073709551615n), null);
  assert.equal(bindingError(seed, 18446744073709551616n), 'Maximum 18446744073709551615.');
  assert.equal(bindingError(seed, -9007199254740993n), 'Minimum 0.');
  const steps = { ...seed, schema: { type: 'INT', min: 1, max: 10000 } };
  assert.equal(bindingError(steps, 9007199254740993n), 'Maximum 10000.');
  // A plain number of that size may have lost digits already.
  for (const rounded of [18446744073709552000, 9007199254740992])
    assert.equal(
      bindingError(seed, rounded),
      'Enter a whole number within the browser safe integer range.',
    );
  assert.equal(bindingError({ ...seed, schema: { type: 'FLOAT' } }, 5n), 'Enter a finite number.');
});

test('a very deep file loads with every level', () => {
  const depth = 200000;
  let level = readExactFile('['.repeat(depth) + ']'.repeat(depth));
  let levels = 0;
  while (Array.isArray(level)) {
    levels++;
    level = level[0];
  }
  assert.equal(levels, depth);
});
