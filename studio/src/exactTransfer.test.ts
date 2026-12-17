import test from 'node:test';
import assert from 'node:assert/strict';
import {
  parseExactJSON,
  readDraftJSON,
  showExactJSON,
  writeBody,
  writeExactJSON,
} from './exactJson.ts';
import { StudioClient, checkRequestBody } from './api.ts';

const MAX_SEED = '18446744073709551615';

test('a file a draft is loaded from reads as JSON.parse reads it when no number would change', () => {
  for (const text of [
    '{"nodes":[{"id":1,"widgets_values":[42,"fixed",1.5,-0,true,null]}],"extra":{}}',
    // The largest whole number a double holds exactly.
    '{"seed":9007199254740991,"low":-9007199254740991}',
    // What a browser writes for a seed typed at the top of the 64-bit range: the shortest text
    // of its double. It reads back as the same double, so nothing changes.
    '{"seed":18446744073709552000,"more":[9007199254740992,1e21,1000000000000000000000]}',
    // Floats by their own text, however large.
    '{"sigma":1e30,"other":1.2345e+21,"third":-1.8446744073709552e19,"tiny":5e-324}',
    '[]',
    '"text 18446744073709551615"',
  ])
    assert.deepEqual(readDraftJSON(text, 'Workflow file'), JSON.parse(text), text);
  assert.throws(() => readDraftJSON('{"a":1,}', 'Workflow file'), SyntaxError);
});

test('a file with a whole number a double cannot hold is refused, each number by name', () => {
  const text = `{"nodes":[{"id":8,"properties":{"big":${MAX_SEED}},"widgets_values":[9007199254740993]}],"extra":{"n":-9007199254740993}}`;
  assert.throws(
    () => readDraftJSON(text, 'Workflow file'),
    (error: Error) => {
      assert.equal(
        error.message,
        `Workflow file was not loaded: nodes.0.properties.big is ${MAX_SEED}, nodes.0.widgets_values.0 is 9007199254740993, extra.n is -9007199254740993. This browser holds whole numbers exactly only up to 9007199254740991, so it would send and export those numbers changed. The draft is unchanged.`,
      );
      return true;
    },
  );
  assert.throws(
    () => readDraftJSON(MAX_SEED, 'Draft file'),
    /^Error: Draft file was not loaded: the value is 18446744073709551615\. .* that number changed\. The draft is unchanged\.$/,
  );
  const many = `[${Array.from({ length: 8 }, () => '9007199254740993').join(',')}]`;
  assert.throws(() => readDraftJSON(many, 'Draft file'), /4 is 9007199254740993 and 3 more\. /);
});

test('a file with a number too large for a double is refused, not loaded as null', () => {
  assert.throws(() => readDraftJSON('{"nodes":[{"widgets_values":[1e400]}]}', 'Workflow file'), {
    message:
      'Workflow file was not loaded: nodes.0.widgets_values.0 is 1e400. That number is too large for this browser to hold. The draft is unchanged.',
  });
  assert.throws(
    () => readDraftJSON('{"a":-1e400,"b":1E999}', 'Draft file'),
    /^Error: Draft file was not loaded: a is -1e400, b is 1E999\. Those numbers are too large/,
  );
  const many = `[${Array.from({ length: 7 }, () => '1e400').join(',')}]`;
  assert.throws(() => readDraftJSON(many, 'Draft file'), /4 is 1e400 and 2 more\. Those/);
  // The largest double and the smallest still load.
  assert.deepEqual(readDraftJSON('[1.7976931348623157e308, 5e-324, 1e-400]', 'Draft file'), [
    Number.MAX_VALUE,
    5e-324,
    0,
  ]);
});

test('a deep file cannot bypass the draft checks for lost digits or overflow', () => {
  for (const value of [MAX_SEED, '-1e400']) {
    const text = '['.repeat(30000) + value + ']'.repeat(30000);
    assert.throws(() => readDraftJSON(text, 'Draft file'), /deep|nesting|draft is unchanged/i);
  }
});

test('a file nested too deep to check reads as JSON.parse reads it', () => {
  const depth = 200000;
  const text = '['.repeat(depth) + ']'.repeat(depth);
  let plain: unknown;
  try {
    plain = JSON.parse(text);
  } catch {
    return; // this runtime's own parser gives up first
  }
  assert.ok(Array.isArray(readDraftJSON(text, 'Workflow file')) === Array.isArray(plain));
});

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
