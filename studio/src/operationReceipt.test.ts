import test from 'node:test';
import assert from 'node:assert/strict';
import { StudioClient } from './api.ts';
import { readExactJSON, showExactJSON, writeExactJSON } from './exactJson.ts';
import { componentFunctions } from './renderHarness.js';

// A gate receipt whose gated prompt a script queued with a 64-bit seed.
const RECEIPT =
  '{"id":"operation-1","action":"gate.run","state":"succeeded","adapter_plan":{"prompt":' +
  '{"3":{"class_type":"KSampler","inputs":{"seed":18446744073709551615,"steps":20}}}}}';
const code = await componentFunctions('./components/OperationReceipt.svelte', [
  'read',
  'exportReceipt',
]);

test('a full operation receipt is read, shown and exported with every digit of a seed', async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    assert.equal(input, '/api/v1/operations/operation-1');
    return new Response(RECEIPT);
  };
  const exported: { text: string; name: string }[] = [];
  try {
    const view = new Function(
      'client',
      'readExactJSON',
      'writeExactJSON',
      'exportText',
      `'use strict';
      let exportError = '';
      ${code}
      return { read, exportReceipt };`,
    )(new StudioClient('token'), readExactJSON, writeExactJSON, (text: string, name: string) =>
      exported.push({ text, name }),
    );
    const value = await view.read('operation-1');
    assert.equal(value.adapter_plan.prompt['3'].inputs.seed, 18446744073709551615n);
    assert.match(showExactJSON(value), /"seed": 18446744073709551615,/);
    view.exportReceipt(value);
    assert.equal(exported[0].name, 'operation-operation-1.json');
    assert.match(exported[0].text, /"seed": 18446744073709551615,/);
    assert.deepEqual(readExactJSON(exported[0].text), value);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test('a good export takes away the alert of the one that failed before it', () => {
  let broken = true;
  const view = new Function(
    'writeExactJSON',
    'exportText',
    `'use strict';
    let exportError = '';
    ${code}
    return { exportReceipt, error: () => exportError };`,
  )(
    () => {
      if (broken) throw new Error('A number was rounded.');
      return '{}';
    },
    () => {},
  );
  view.exportReceipt({ id: 'operation-1' });
  assert.equal(view.error(), 'A number was rounded.');
  broken = false;
  view.exportReceipt({ id: 'operation-1' });
  assert.equal(view.error(), '');
});

test('the receipt view writes its text with the exact writer', async () => {
  const { readFile } = await import('node:fs/promises');
  const source = await readFile(
    new URL('./components/OperationReceipt.svelte', import.meta.url),
    'utf8',
  );
  assert.match(source, /<pre>\{showExactJSON\(value\)\}<\/pre>/);
  assert.doesNotMatch(source, /JSON\.stringify/);
});
