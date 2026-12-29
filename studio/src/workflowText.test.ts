import test from 'node:test';
import assert from 'node:assert/strict';
import { showExactJSON } from './exactJson.ts';
import { emptyDraft } from './model.ts';
import { componentFunctions, renderComponent } from './renderHarness.js';
import { layoutWorkflow, typedJSON } from './workflowLayout.ts';

const workflow = { nodes: [{ id: 6, type: 'CLIPTextEncode' }] };
const bindings = [{ id: 'main:6:text', node_id: '6', input_name: 'text', type: 'STRING' }];
const own = showExactJSON(workflow);

test('only text that is not the draft own workflow counts as typed', () => {
  assert.equal(typedJSON(own, workflow), '');
  assert.equal(typedJSON('  \n', workflow), '');
  assert.equal(typedJSON('', null), '');
  assert.equal(typedJSON('{ typed', workflow), '{ typed');
  assert.equal(typedJSON('{ pasted', null), '{ pasted');
  assert.equal(typedJSON(own + ' ', workflow), own + ' ');
});

test('the layout fields wait while the JSON box holds unchecked text', async () => {
  const layout = (rawWorkflow: string) =>
    renderComponent('./components/WorkflowLayout.svelte', {
      draft: { ...emptyDraft(), workflow },
      bindings: [...bindings, { ...bindings[0], id: 'main:7:text', resolved: false }],
      rawWorkflow,
      changeDraft() {},
      inspect: async () => {},
      fail() {},
    });
  const fields = (html: string) => html.match(/<(input|select)\b[^>]*>/g) ?? [];
  const held = await layout('{ "nodes": [ typed');
  assert.match(held, /holds text that is not checked yet/);
  assert.match(held, /Discard edited text/);
  assert.ok(fields(held).length >= 9);
  for (const field of fields(held)) assert.match(field, /\bdisabled\b/);
  for (const text of [own, '']) {
    const free = await layout(text);
    assert.doesNotMatch(free, /not checked yet|Discard edited text/);
    for (const field of fields(free)) assert.doesNotMatch(field, /\bdisabled\b/);
  }
});

test('a layout change leaves Undo the JSON box as it was', async () => {
  const code = await componentFunctions('./components/WorkflowLayout.svelte', ['configureBinding']);
  const seen = new Function(
    'layoutWorkflow',
    'draft',
    'bindings',
    'rawWorkflow',
    `'use strict';
    const seen = [], $state = { snapshot: (value) => value };
    const changeDraft = () => seen.push(rawWorkflow);
    ${code}
    configureBinding('main:6:text', { label: 'Prompt' });
    return [...seen, rawWorkflow];`,
  )(layoutWorkflow, { workflow }, bindings, own);
  assert.equal(seen[0], own);
  assert.match(seen[1], /"label": "Prompt"/);
});
