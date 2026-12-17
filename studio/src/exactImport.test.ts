import test from 'node:test';
import assert from 'node:assert/strict';
import { checkImportFile, checkRequestBody, requestLimit } from './api.ts';
import { readDraftJSON } from './exactJson.ts';
import { restoreDraft } from './model.ts';
import { unchangedWorkflow } from './workflowLayout.ts';
import { componentFunctions } from './renderHarness.js';

// A workflow a script wrote: one whole number no field shows, which a double cannot hold.
const SCRIPTED = '{"nodes":[{"id":8,"type":"Custom","properties":{"big":18446744073709551615}}]}';
// The same workflow as a browser writes it, which reads back unchanged.
const BROWSER = '{"nodes":[{"id":8,"type":"Custom","properties":{"big":18446744073709552000}}]}';
const file = (text: string, name = 'graph.json') => ({
  name,
  size: text.length,
  text: async () => text,
});
const helpers = { checkImportFile, checkRequestBody, readDraftJSON, restoreDraft, requestLimit };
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
    const { checkImportFile, checkRequestBody, readDraftJSON } = helpers;
    const requestLimit = 4 * 1024 * 1024;
    const inspect = async (workflow, name) => { inspected.push([workflow, name]); };
    const fail = (cause) => failed.push(cause instanceof Error ? cause.message : String(cause));
    ${generationCode}
    return importWorkflow;`,
  )(helpers, inspected, failed);
  return { importWorkflow, inspected, failed };
}

test('Import JSON refuses a workflow whose number it would change, and names the number', async () => {
  const view = create();
  await view.importWorkflow(file(SCRIPTED));
  assert.deepEqual(view.inspected, [], 'a changed workflow never reaches the draft');
  assert.equal(view.failed.length, 1);
  assert.match(
    view.failed[0],
    /^Workflow file was not loaded: nodes\.0\.properties\.big is 18446744073709551615\. /,
  );
  await view.importWorkflow(file(BROWSER));
  assert.deepEqual(view.inspected, [[JSON.parse(BROWSER), 'graph.json']]);
  assert.equal(view.failed.length, 1);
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

test('Validate edited workflow refuses a typed number it would change', () => {
  const refused = layout(SCRIPTED, JSON.parse(BROWSER));
  assert.deepEqual(refused.inspected, []);
  assert.match(
    refused.failed[0],
    /^The edited workflow was not loaded: nodes\.0\.properties\.big /,
  );
  // The text Studio itself wrote for the draft's workflow validates as unchanged.
  const own = JSON.stringify(JSON.parse(BROWSER), null, 2);
  assert.deepEqual(layout(own, JSON.parse(BROWSER)).inspected, [
    [JSON.parse(BROWSER), 'Graph', true],
  ]);
  assert.match(layout('{"nodes":', null).failed[0], /JSON/);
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

test('Import draft refuses a draft whose number it would change, and clears the file choice', async () => {
  const view = settings();
  const scripted = `{"workflow":${SCRIPTED},"workflowName":"Scripted","values":{"8.seed":9007199254740993}}`;
  const input = { files: [file(scripted, 'draft.json')], value: 'C:\\fakepath\\draft.json' };
  await view.importDraftFile(input);
  assert.deepEqual(view.imported, []);
  assert.match(
    view.failed[0],
    /^Draft file was not loaded: workflow\.nodes\.0\.properties\.big is 18446744073709551615, values\.8\.seed is 9007199254740993\. /,
  );
  assert.equal(input.value, '', 'the same file can be chosen again');
  const plain = { files: [file(`{"workflow":${BROWSER},"workflowName":"Plain"}`)], value: 'x' };
  await view.importDraftFile(plain);
  assert.equal(view.imported.length, 1);
  assert.deepEqual((view.imported[0] as { workflow: unknown }).workflow, JSON.parse(BROWSER));
  assert.equal(view.failed.length, 1);
});
