import test from 'node:test';
import assert from 'node:assert/strict';
import { parseExactJSON, showExactJSON, writeBody, writeExactJSON } from './exactJson.ts';
import { StudioClient, checkRequestBody } from './api.ts';

const MAX_SEED = '18446744073709551615';

test('a request body is the text JSON.stringify writes, with each BigInt as its digits', () => {
  const plain = [
    { preview_id: 'preview', idempotency_key: 'retained' },
    { a: [1, -0, 1.5, 1e21, 18446744073709552000, null, true, 'x"é\n'], b: {}, c: [] },
    { gone: undefined, list: [undefined, () => 1, Symbol('s')], when: new Date(0), nan: NaN },
    'text',
    null,
    [],
  ];
  for (const value of plain) assert.equal(writeBody(value), JSON.stringify(value));
  const exact = parseExactJSON(
    `{"library":{"records":{"presets":[{"data":{"seed":${MAX_SEED},"n":-9007199254740993,"gone":null}}]}},"mode":"merge"}`,
  ) as Record<string, any>;
  exact.library.records.presets[0].skipped = undefined;
  exact.library.records.presets[0].list = [undefined, 1n];
  exact.library.records.presets[0].when = new Date(0);
  assert.equal(
    writeBody(exact),
    `{"library":{"records":{"presets":[{"data":{"seed":${MAX_SEED},"n":-9007199254740993,"gone":null},"list":[null,1],"when":"1970-01-01T00:00:00.000Z"}]}},"mode":"merge"}`,
  );
  // The text reads back as the same exact record.
  assert.deepEqual(parseExactJSON(writeBody(parseExactJSON(`[${MAX_SEED},{"a":${MAX_SEED}}]`))), [
    18446744073709551615n,
    { a: 18446744073709551615n },
  ]);
});

test('the client sends an exact record with every digit and counts those bytes', async () => {
  const realFetch = globalThis.fetch;
  const sent: unknown[] = [];
  globalThis.fetch = async (_input, options) => (sent.push(options?.body), new Response('{}'));
  try {
    await new StudioClient('token').request('/library/import/preview', {
      library: parseExactJSON(`{"seed":${MAX_SEED}}`),
      mode: 'merge',
    });
  } finally {
    globalThis.fetch = realFetch;
  }
  assert.deepEqual(sent, [`{"library":{"seed":${MAX_SEED}},"mode":"merge"}`]);
  const body = { library: parseExactJSON(`[${MAX_SEED}]`) };
  checkRequestBody(body, 34, 'This library');
  assert.throws(() => checkRequestBody(body, 33, 'This library'), /needs a 0 MiB request/);
});

test('an exact record is shown with every digit, and showing one never fails', () => {
  const exact = parseExactJSON(`{"coordinates":{"seed":${MAX_SEED},"steps":20}}`);
  assert.equal(showExactJSON(exact), writeExactJSON(exact));
  assert.match(showExactJSON(exact), /"seed": 18446744073709551615,/);
  // A record that holds a rounded number, which the exact writer refuses, still shows.
  const rounded = { seed: 18446744073709552000, exact: 5n };
  assert.throws(() => writeExactJSON(rounded));
  assert.equal(showExactJSON(rounded), '{\n  "seed": 18446744073709552000,\n  "exact": "5"\n}');
});
