import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshot } from 'svelte/internal/client';
import {
  parseExactJSON,
  readExactJSON,
  readLibraryJSON,
  showExactJSON,
  writeBody,
} from './exactJson.ts';
import * as library from './libraryImport.ts';
import { file, reviewed, transfer } from './libraryTransferFixture.js';

const MAX_SEED = '18446744073709551615';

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
  // One byte too many is refused with a count that shows it: "4 MiB" for both would not.
  const filled = (size: number) => JSON.stringify({ pad: 'a'.repeat(size - '{"pad":""}'.length) });
  library.parseLibrary(filled(library.LIBRARY_BYTES));
  assert.throws(
    () => library.parseLibrary(filled(library.LIBRARY_BYTES + 1)),
    /^Error: The companion counts this library as 4194305 bytes, .* The limit is 4 MiB \(4194304 bytes\)\./,
  );
  library.checkLibraryFile(library.LIBRARY_FILE_BYTES);
  assert.throws(
    () => library.checkLibraryFile(library.LIBRARY_FILE_BYTES + 1),
    /^Error: This file is 67108865 bytes; library files above 64 MiB \(67108864 bytes\) are not read\./,
  );
});

test('a library is counted as the companion counts it, with escapes for other alphabets', () => {
  // The companion's canonical JSON writes these as \u00e9, \ud83d\ude00 and \u007f.
  const text = JSON.stringify({ pad: 'é😀\u007f'.repeat(200000) });
  assert.ok(new TextEncoder().encode(text).length < library.LIBRARY_BYTES);
  const counted = '{"pad":""}'.length + 200000 * (6 + 12 + 6);
  assert.throws(
    () => library.parseLibrary(text),
    new RegExp(`counts this library as ${counted} bytes`),
  );
});
