import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshot } from 'svelte/internal/client';
import { ApiError } from './api.ts';
import {
  parseExactJSON,
  readExactJSON,
  readLibraryJSON,
  showExactJSON,
  writeBody,
} from './exactJson.ts';
import * as library from './libraryImport.ts';
import { restoreSession, settleAttempt, validLibrary } from './sessionRecovery.ts';
import { submissionRefused } from './submissionRefusal.ts';
import { componentFunctions } from './renderHarness.js';

// Run the shipped LibraryTransfer handlers against plain state and a client the test answers.
const code = await componentFunctions('./components/LibraryTransfer.svelte', [
  'restorePending',
  'choose',
  'read',
  'review',
  'apply',
  'download',
]);
const MAX_SEED = '18446744073709551615';
const helpers = {
  ...library,
  readExactJSON,
  readLibraryJSON,
  showExactJSON,
  writeBody,
  submissionRefused,
  restoreSession,
  settleAttempt,
  validLibrary,
};
interface Call {
  path: string;
  body?: Record<string, any>;
  parse?: unknown;
  answer: (value: unknown) => void;
  refuse: (cause: unknown) => void;
}
function transfer() {
  const calls: Call[] = [];
  const snapshots: { value: unknown; copy: any }[] = [];
  const saved = new Map<string, string>();
  const exported: { text: string; name: string }[] = [];
  const view = new Function(
    'helpers',
    'calls',
    'saved',
    'exported',
    '$state',
    `'use strict';
    const { ${Object.keys(helpers).join(', ')} } = helpers;
    let recoveryBlocked = false, uncertain = false, busy = false, reading = false,
      sourceGeneration = 0, document = null, name = '', plan = null, choices = {},
      confirmed = false, error = '', notice = '', key = '', mode = 'merge', projectId = '';
    const storage = 'pending', departed = false;
    const sessionStorage = {
      getItem: (name) => saved.get(name) ?? null,
      setItem: (name, text) => saved.set(name, text),
      removeItem: (name) => saved.delete(name),
    };
    let sequence = 0;
    const crypto = { randomUUID: () => 'import-key-' + ++sequence };
    const onrefresh = async () => {};
    const exportText = (text, name) => exported.push({ text, name });
    const exportJSON = (value, name) => exported.push({ text: JSON.stringify(value, null, 2), name });
    const client = {
      request: (path, body, method, parse) =>
        new Promise((answer, refuse) => calls.push({ path, body, parse, answer, refuse })),
    };
    ${code}
    return {
      restorePending, choose, read, review, apply, download,
      confirm: () => { confirmed = true; },
      resolve: (key, action, revision) => {
        choices = { ...choices, [key]: { action, revision } };
        confirmed = false;
      },
      state: () => ({ document, name, plan, choices, confirmed, error, uncertain, busy, reading, notice }),
    };`,
  )(helpers, calls, saved, exported, {
    snapshot: (value: unknown) => {
      const copy = snapshot(value);
      snapshots.push({ value, copy });
      return copy;
    },
  });
  return { view, calls, saved, exported, snapshots };
}
const file = (text: string, name: string, size = text.length) => ({
  name,
  size,
  text: async () => text,
});
const reviewed = (id: string) => ({
  id,
  digest: `digest-${id}`,
  ready: true,
  changes: [{ action: 'create' }],
  conflicts: [],
  repair_list: [],
});
/** Choose library A, review it and tick the confirmation. */
async function confirmedImport() {
  const context = transfer();
  await context.view.read(file('{"records":{"presets":[]}}', 'a.json'));
  const reviewing = context.view.review();
  context.calls[0].answer(reviewed('plan-a'));
  await reviewing;
  context.view.confirm();
  return context;
}

for (const [label, broken] of [
  ['a file that is not JSON', file('{"records":', 'b.json')],
  ['a file too large to read', file('{}', 'b.json', library.LIBRARY_FILE_BYTES + 1)],
  ['a library over the limit', file(`{"pad":"${'x'.repeat(library.LIBRARY_BYTES)}"}`, 'b.json')],
] as const)
  test(`choosing ${label} leaves nothing of the earlier library to import`, async () => {
    const { view, calls } = await confirmedImport();
    await view.read(broken);
    const state = view.state();
    assert.notEqual(state.error, '');
    assert.equal(state.plan, null, 'the earlier plan is gone');
    assert.equal(state.confirmed, false);
    assert.equal(state.document, null);
    assert.equal(state.name, '');
    assert.equal(state.reading, false);
    await view.apply();
    assert.equal(calls.length, 1, 'Import sends nothing');
  });

test('the file choice is cleared after each read, so the same file can be chosen again', async () => {
  const { view } = transfer();
  const input = { files: [file('{"records":', 'a.json')], value: 'C:\\fakepath\\a.json' };
  await view.choose(input);
  assert.match(view.state().error, /JSON/);
  assert.equal(input.value, '');
  // The corrected file, chosen under the same name, is read.
  const again = { files: [file('{"records":{}}', 'a.json')], value: 'C:\\fakepath\\a.json' };
  await view.choose(again);
  assert.equal(again.value, '');
  assert.deepEqual(view.state().document, { records: {} });
  assert.equal(view.state().error, '');
});

test('an earlier file or review that fails late writes no error over the newer source', async () => {
  const { view, calls } = transfer();
  let failRead!: (cause: unknown) => void;
  const slow = {
    name: 'slow.json',
    size: 10,
    text: () => new Promise<string>((_resolve, reject) => (failRead = reject)),
  };
  const first = view.read(slow);
  await view.read(file('{"records":{}}', 'new.json'));
  failRead(new Error('the first file could not be read'));
  await first;
  assert.equal(view.state().error, '');
  assert.equal(view.state().name, 'new.json');
  // A review of the earlier source that fails after another file was chosen is not reported.
  const reviewing = view.review();
  await view.read(file('{"records":{"styles":[]}}', 'newer.json'));
  calls[0].refuse(new ApiError(409, 'The first review failed', 'library_schema'));
  await reviewing;
  assert.equal(view.state().error, '');
  assert.equal(view.state().name, 'newer.json');
});

test('a confirmation during review cannot approve a new list of repairs', async () => {
  const { view, calls, saved } = await confirmedImport();
  const reviewing = view.review();
  assert.equal(view.state().busy, true);
  assert.equal(view.state().confirmed, false);
  view.confirm();
  const changed = { ...reviewed('plan-b'), repair_list: [{ id: 'missing-source' }] };
  calls[1].answer(changed);
  await reviewing;
  assert.deepEqual(view.state().plan, changed);
  const premature = view.apply();
  assert.equal(calls.length, 2, 'only the two reviews were sent');
  await premature;
  assert.equal(view.state().confirmed, false);
  assert.equal(saved.size, 0);
  view.confirm();
  const applying = view.apply();
  assert.equal(calls[2].path, '/library/import');
  assert.equal(calls[2].body?.preview_id, changed.id);
  assert.equal(calls[2].body?.digest, changed.digest);
  assert.equal(calls[2].body?.idempotency_key, 'import-key-2');
  calls[2].refuse(new ApiError(502, 'unknown outcome'));
  await applying;
  const retry = view.apply();
  assert.deepEqual(calls[3].body, calls[2].body);
  calls[3].answer({ id: 'receipt', imported: 1, repair_list: changed.repair_list });
  await retry;
  assert.match(view.state().notice, /1 unresolved source references/);
});

test('a failed second review leaves no earlier plan to confirm', async () => {
  const { view, calls } = await confirmedImport();
  const reviewing = view.review();
  calls[1].refuse(new Error('review unavailable'));
  await reviewing;
  assert.match(view.state().error, /review unavailable/);
  assert.equal(view.state().plan, null);
  view.confirm();
  const applying = view.apply();
  assert.equal(calls.length, 2);
  await applying;
});

test('a late successful review cannot replace a newer file or enable its import', async () => {
  const { view, calls } = await confirmedImport();
  const reviewing = view.review();
  await view.read(file('{"records":{"styles":[]}}', 'new.json'));
  calls[1].answer(reviewed('late'));
  await reviewing;
  assert.equal(view.state().name, 'new.json');
  assert.equal(view.state().plan, null);
  assert.equal(view.state().confirmed, false);
  assert.equal(view.state().busy, false);
});

test('Import sends nothing while a review or another import is in flight', async () => {
  for (const action of ['review', 'apply']) {
    const { view, calls } = await confirmedImport();
    const running = view[action]();
    view.confirm();
    const duplicate = view.apply();
    assert.equal(calls.length, 2, action);
    calls[1].answer(action === 'review' ? reviewed('new') : { id: 'ok', imported: 1, repair_list: [] });
    await Promise.all([running, duplicate]);
  }
});

test('a second review waits for the first and a new file cannot replace an active import', async () => {
  const { view, calls, saved } = await confirmedImport();
  const reviewing = view.review();
  const duplicate = view.review();
  assert.equal(calls.length, 2);
  assert.equal(view.state().plan, null);
  calls[1].answer(reviewed('second'));
  await Promise.all([reviewing, duplicate]);
  view.confirm();
  const applying = view.apply();
  const identity = saved.get('pending');
  await view.read(file('{"records":{"styles":[]}}', 'other.json'));
  assert.equal(view.state().name, 'a.json');
  assert.equal(view.state().plan.id, 'second');
  assert.equal(saved.get('pending'), identity);
  calls[2].refuse(new Error('no answer'));
  await applying;
  assert.equal(view.state().uncertain, true);
  assert.equal(saved.get('pending'), identity);
});

test('a refused import takes its plan and tick with it, so Import is off until a new review', async () => {
  const { view, calls, saved } = await confirmedImport();
  const applying = view.apply();
  assert.ok(saved.has('pending'));
  calls[1].refuse(new ApiError(409, 'The reviewed plan expired', 'library_preview'));
  await applying;
  const state = view.state();
  assert.match(state.error, /Review the import again before retrying\.$/);
  assert.equal(state.uncertain, false);
  assert.equal(state.plan, null);
  assert.equal(state.confirmed, false);
  assert.deepEqual(state.document, { records: { presets: [] } }, 'the file stays for a new review');
  assert.equal(saved.has('pending'), false);
  await view.apply();
  assert.equal(calls.length, 2, 'a second click sends nothing');
});

test('an import whose outcome is unknown keeps its plan and identity for the retry', async () => {
  const { view, calls, saved } = await confirmedImport();
  const applying = view.apply();
  calls[1].refuse(new ApiError(502, 'no answer'));
  await applying;
  assert.equal(view.state().uncertain, true);
  assert.equal(view.state().plan.id, 'plan-a');
  assert.ok(saved.has('pending'));
  assert.equal(calls[1].body?.idempotency_key, 'import-key-1');
  const again = view.apply();
  assert.deepEqual(calls[2].body, calls[1].body);
  calls[2].answer({ id: 'receipt', imported: 1, repair_list: [] });
  await again;
  assert.match(view.state().notice, /^1 records imported/);
});

test('an imported library keeps every digit of a large whole number, to the companion and back', async () => {
  const { view, calls, saved } = transfer();
  const text = `{\n  "records": {\n    "presets": [{ "id": "p", "data": { "seed": ${MAX_SEED} } }]\n  }\n}`;
  await view.read(file(text, 'big.json'));
  assert.equal(view.state().error, '');
  const reviewing = view.review();
  // The body the client is handed writes the seed with every digit.
  assert.equal(
    writeBody(calls[0].body),
    `{"library":{"records":{"presets":[{"id":"p","data":{"seed":${MAX_SEED}}}]}},"mode":"merge","choices":{}}`,
  );
  assert.equal(calls[0].parse, readExactJSON, 'the plan is read exactly too');
  const plan = parseExactJSON(
    `{"id":"plan","digest":"d","ready":true,"changes":[{"action":"replace"}],"repair_list":[],` +
      `"conflicts":[{"key":"presets:p","kind":"presets","id":"p","revision":3,"current":{"seed":1},"incoming":{"seed":${MAX_SEED}}}]}`,
  );
  calls[0].answer(plan);
  await reviewing;
  assert.match(
    showExactJSON(view.state().plan.conflicts[0].incoming),
    /"seed": 18446744073709551615/,
  );
  view.confirm();
  const applying = view.apply();
  assert.equal(view.state().error, '', 'a plan that holds a large number is still saved and sent');
  // After a reload the page's own restore brings the saved request back with the same digits.
  const realStorage = (globalThis as Record<string, unknown>).sessionStorage;
  (globalThis as Record<string, unknown>).sessionStorage = {
    getItem: (name: string) => saved.get(name) ?? null,
  };
  try {
    const reloaded = transfer();
    reloaded.view.restorePending();
    const state = reloaded.view.state();
    assert.equal(state.uncertain, true, 'the outcome is still unknown after the reload');
    assert.equal(state.name, 'big.json');
    assert.equal(
      (state.plan.conflicts[0].incoming as { seed: bigint }).seed,
      18446744073709551615n,
    );
  } finally {
    (globalThis as Record<string, unknown>).sessionStorage = realStorage;
  }
  calls[1].answer({ id: 'receipt', imported: 1, repair_list: [] });
  await applying;
});

test('library preview keeps raw floats while choices and the retained plan are snapshots', async () => {
  const { view, calls, saved, snapshots } = transfer();
  const values = '[1e+21,1000000000000000000000]';
  const data = '{"nested":[' + values + ',{"scale":1e+20,"weight":1.0}]}';
  const text = '{"records":{"presets":[{"id":"p","data":' + data + '}]}}';
  await view.read(file(text, 'values.json'));
  const document = view.state().document;
  assert.equal(view.state().error, '');
  // Svelte calls toJSON on the float wrapper, just as the native writer does.
  // The request writer can instead use its exact fallback for the raw document.
  assert.throws(() => snapshot(document), /library writer/);
  assert.throws(() => JSON.stringify(document), /library writer/);
  assert.equal(writeBody(document), text);

  view.resolve('presets:p', 'replace', 1);
  const reviewing = view.review();
  assert.equal(calls.length, 1, view.state().error);
  assert.equal(calls[0].path, '/library/import/preview');
  assert.equal(writeBody(calls[0].body?.library), text);
  assert.equal(snapshots.length, 1);
  assert.equal(snapshots[0].value, view.state().choices);
  assert.notEqual(calls[0].body?.choices, snapshots[0].value);
  assert.deepEqual(calls[0].body?.choices, { 'presets:p': { action: 'replace', revision: 1 } });

  const incoming = readExactJSON(values);
  const plan = {
    ...reviewed('typed'),
    changes: [{ action: 'replace', incoming }],
    repair_list: [{ incoming }],
  };
  calls[0].answer(plan);
  await reviewing;
  view.confirm();
  const applying = view.apply();
  assert.equal(calls.length, 2, view.state().error);
  assert.equal(snapshots.length, 2);
  assert.equal(snapshots[1].value, plan);
  const copy = snapshots[1].copy;
  assert.notEqual(copy, plan);
  assert.notEqual(copy.changes[0].incoming, incoming);
  assert.equal(copy.changes[0].incoming, copy.repair_list[0].incoming);
  assert.equal(writeBody(copy.changes[0].incoming), values);
  const retained = readExactJSON(saved.get('pending')!) as { plan: typeof plan };
  assert.deepEqual(retained.plan.changes[0].incoming, [1e21, 1000000000000000000000n]);
  assert.deepEqual(calls[1].body, {
    preview_id: 'typed',
    digest: 'digest-typed',
    confirmed: true,
    idempotency_key: 'import-key-1',
  });
  calls[1].answer({ id: 'receipt', imported: 1, repair_list: [] });
  await applying;
  assert.equal(view.state().error, '');
  assert.equal(saved.has('pending'), false);
});

test('a library of large floats travels from download to preview within the request limit', async () => {
  const { view, calls, exported } = transfer();
  const downloading = view.download(false);
  const values = '1e+20,'.repeat(200000) + '-1e+20,1e+21,0.125';
  const huge = '1' + '0'.repeat(309);
  const text = `{"schema_version":"1.0","records":{"presets":[{"id":"p","data":{"values":[${values}],"integer":${huge}}}]}}`;
  calls[0].answer((calls[0].parse as (text: string) => unknown)(text));
  await downloading;
  assert.equal(exported.length, 1, view.state().error);
  const saved = exported[0].text;
  assert.ok(new TextEncoder().encode(saved).length < library.LIBRARY_BYTES);
  assert.ok(saved.includes(`"integer":${huge}`));
  await view.read(file(saved, 'portable.json'));
  assert.equal(view.state().error, '');
  const reviewing = view.review();
  assert.equal(calls.length, 2);
  const wire = writeBody(calls[1].body);
  assert.ok(new TextEncoder().encode(wire).length < library.LIBRARY_BYTES);
  assert.ok(wire.includes(`"integer":${huge}`));
  const received = JSON.parse(wire).library.records.presets[0].data.values;
  assert.equal(received.length, 200003);
  assert.ok(received.slice(0, 200000).every((value: unknown) => value === 1e20));
  assert.deepEqual(received.slice(-3), [-1e20, 1e21, 0.125]);
  calls[1].answer(reviewed('portable'));
  await reviewing;
  view.confirm();
  const applying = view.apply();
  assert.deepEqual(calls[2].body, {
    preview_id: 'portable',
    digest: 'digest-portable',
    confirmed: true,
    idempotency_key: 'import-key-1',
  });
  calls[2].answer({ id: 'receipt', imported: 1, repair_list: [] });
  await applying;
  assert.equal(view.state().error, '');
});

test('a number with an overflowing exponent blocks a library import by name', async () => {
  const { view, calls } = transfer();
  await view.read(file('{"records":{"presets":[{"id":"p","data":{"cfg":-1e400}}]}}', 'bad.json'));
  assert.match(view.state().error, /cfg.*-1e400/);
  assert.equal(view.state().document, null);
  assert.equal(calls.length, 0);
});

test('a second preview counts the UTF-8 bytes of the new choices before sending', async () => {
  const { view, calls } = transfer();
  const key = 'presets:p';
  const data = { name: 'é'.repeat(4), pad: '' };
  const document = { schema_version: '1.0', records: { presets: [{ id: 'p', data }] } };
  const choices = { [key]: { action: 'replace', revision: 1 } };
  const bytes = (value: unknown) => new TextEncoder().encode(writeBody(value)).length;
  const body = { library: document, mode: 'merge', choices };
  data.pad = 'x'.repeat(library.LIBRARY_BYTES + 1 - bytes(body));
  assert.equal(bytes(body), library.LIBRARY_BYTES + 1);
  assert.ok(writeBody(body).length < library.LIBRARY_BYTES, 'counting characters would allow it');
  await view.read(file(writeBody(document), 'near.json', bytes(document)));
  assert.equal(view.state().error, '');
  const first = view.review();
  assert.ok(bytes(calls[0].body) < library.LIBRARY_BYTES);
  calls[0].answer({ ...reviewed('before'), ready: false, conflicts: [{ key, revision: 1 }] });
  await first;
  view.resolve(key, 'replace', 1);
  const second = view.review();
  assert.equal(calls.length, 1, 'the oversized review stays local');
  await second;
  assert.match(view.state().error, /4 MiB/);
  assert.match(view.state().error, /4194305/);
  assert.equal(view.state().plan.ready, false, 'the unresolved choice remains editable');
  assert.equal(view.state().confirmed, false);
  view.resolve(key, 'skip', 1);
  const third = view.review();
  assert.equal(calls.length, 2, 'the smaller choice fits');
  assert.equal(bytes(calls[1].body), library.LIBRARY_BYTES - 2);
  assert.deepEqual(calls[1].body?.choices, { [key]: { action: 'skip', revision: 1 } });
  calls[1].answer(reviewed('after'));
  await third;
  assert.equal(view.state().plan.id, 'after');
  assert.equal(view.state().confirmed, false);
});

test('export refuses a library that leaves no room for the first review', async () => {
  const { view, calls, exported } = transfer();
  const downloading = view.download(false);
  const data = { name: 'x'.repeat(library.LIBRARY_BYTES - 100) };
  const document = { schema_version: '1.0', records: { presets: [{ id: 'p', data }] } };
  assert.ok(writeBody(document).length < library.LIBRARY_BYTES);
  assert.ok(
    writeBody({ library: document, mode: 'merge', choices: {} }).length > library.LIBRARY_BYTES,
  );
  calls[0].answer(document);
  await downloading;
  assert.equal(exported.length, 0);
  assert.match(view.state().error, /4 MiB/);
  assert.match(view.state().error, /project/i);
});

test('decimal library values keep their float spelling independently of integer values', () => {
  const text = '{"__proto__":[1.0,-0.0,1e+20,1e+21,9007199254740993,0.125]}';
  assert.equal(library.libraryText(library.parseLibrary(text)), text);
});

test('an exported library is written without indentation and with every digit', async () => {
  const { view, calls, exported } = transfer();
  const downloading = view.download(false);
  assert.equal(calls[0].path, '/library/export');
  assert.equal(calls[0].parse, readLibraryJSON);
  const body = `{"format":"dgx-monarch-library","records":{"presets":[{"id":"p","data":{"seed":${MAX_SEED},"steps":20}}]}}`;
  calls[0].answer(readLibraryJSON(body));
  await downloading;
  assert.deepEqual(exported, [{ text: body, name: 'monarch-library.json' }]);
});

test('a library is judged by the text its import sends, not by the size of its file', () => {
  // 3 MiB of content in rows that indentation doubles: the file is over 4 MiB, the import under.
  const rows = Array.from({ length: 60000 }, (_value, index) => ({ i: index, v: [1, 2, 3, 4] }));
  const indented = JSON.stringify({ records: { presets: rows } }, null, 2);
  const compact = library.libraryText(JSON.parse(indented));
  assert.ok(indented.length > library.LIBRARY_BYTES && compact.length < library.LIBRARY_BYTES);
  library.checkLibraryFile(indented.length);
  assert.deepEqual(library.parseLibrary(indented), JSON.parse(indented));
  assert.equal(compact, JSON.stringify(JSON.parse(indented)));
  // What the page exports reads back within the limit, whatever its nesting.
  assert.deepEqual(library.parseLibrary(compact), JSON.parse(indented));
  const large = JSON.stringify({ pad: 'é'.repeat(library.LIBRARY_BYTES / 2) });
  assert.throws(
    () => library.parseLibrary(large),
    /^Error: This library is 4 MiB without indentation; library imports are limited to 4 MiB\./,
  );
  assert.throws(
    () => library.checkLibraryFile(library.LIBRARY_FILE_BYTES + 1),
    /^Error: This file is 64 MiB; library files above 64 MiB are not read\./,
  );
});
