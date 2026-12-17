import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { componentFunctions, renderComponent, visibleText } from './renderHarness.js';
import { parseExactJSON, readExactJSON, writeExactJSON } from './exactJson.ts';
import { COMPARE_DEPTH, differenceText, parameterDifferences } from './gallery.ts';
import * as gridState from './gridState.ts';
import { GridReviewGuard } from './gridReview.ts';
import { StudioClient } from './api.ts';

// Review F12: grid cell inspection, grid export and the comparison keep every digit of a whole
// number above 2**53 - 1, as the gallery and queue exports already do.
const MAX_SAFE = 9007199254740991n;
const UINT64_MAX = '18446744073709551615';

/** A companion that answers each path with recorded text, read by the parser the caller names. */
function companion(texts: Record<string, string>) {
  const asked: [string, boolean][] = [];
  const client = {
    request: async (path: string, _body?: unknown, _method?: string, parse = JSON.parse) => {
      asked.push([path, parse === readExactJSON]);
      if (!(path in texts)) throw new Error(`unexpected ${path}`);
      return parse(texts[path]);
    },
  };
  return { client, asked };
}

const cellCode = await componentFunctions('./components/GridCellDetails.svelte', [
  'inspect',
  'exportCell',
]);
/** The shipped Inspect full submission and Export cell handlers of one grid cell. */
function cell(
  client: unknown,
  ids: { jobId?: string; previewId?: string },
  loadOutputs = async () => {},
) {
  return new Function(
    'client',
    'jobId',
    'previewId',
    'readExactJSON',
    'writeExactJSON',
    'loadOutputs',
    `'use strict';
    let detail = '', error = '', busy = false;
    const downloads = [];
    const exportText = (text, name) => downloads.push([name, text]);
    ${cellCode}
    return async () => { await inspect(); exportCell(); return { detail, error, downloads }; };`,
  )(client, ids.jobId, ids.previewId, readExactJSON, writeExactJSON, loadOutputs);
}

const gridCode = await componentFunctions('./views/Grids.svelte', ['exportGrid']);
/** The shipped Export complete preview and Export manifest and outcomes handler. */
function gridExport(client: unknown) {
  return new Function(
    'client',
    'readExactJSON',
    'writeExactJSON',
    `'use strict';
    const departed = false, downloads = [];
    let error = '';
    const exportText = (text, name) => downloads.push([name, text]);
    const fail = (cause) => { error = cause instanceof Error ? cause.message : String(cause); };
    ${gridCode}
    return async (value, preview) => { await exportGrid(value, preview); return { downloads, error }; };`,
  )(client, readExactJSON, writeExactJSON);
}

/** A job or preview record as the companion writes it: Python's json keeps every digit. */
const record = (id: string, seeds: string[]) =>
  `{"id": "${id}", "submission": {` +
  `"prompt": {"8": {"class_type": "KSampler", "inputs": {"seed": ${seeds[0]}}}}, ` +
  `"effective": {"seeds": {"8.seed": ${seeds[0]}}}, ` +
  `"recorded": [${seeds.join(', ')}]}}`;

test('Inspect full submission shows and exports adjacent unsafe integers and the uint64 maximum', async () => {
  const seeds = ['9007199254740992', '9007199254740993', UINT64_MAX];
  const { client, asked } = companion({
    '/jobs/job-1': record('job-1', seeds),
    '/jobs/previews/preview-1': record('preview-1', seeds),
  });
  for (const ids of [{ jobId: 'job-1' }, { previewId: 'preview-1' }]) {
    const { detail, error, downloads } = await cell(client, ids)();
    assert.equal(error, '');
    const [[name, text]] = downloads;
    assert.equal(name, `grid-cell-${ids.jobId ?? ids.previewId}.json`);
    assert.equal(text, detail, 'the download is the text on screen');
    for (const seed of seeds) assert.ok(text.includes(seed), `${seed} in ${text}`);
    const exact = parseExactJSON(text) as { submission: { recorded: bigint[] } };
    assert.deepEqual(exact.submission.recorded, seeds.map(BigInt));
    assert.doesNotMatch(text, /18446744073709552000/);
  }
  assert.deepEqual(asked, [
    ['/jobs/job-1', true],
    ['/jobs/previews/preview-1', true],
  ]);
  // A failed outputs page keeps the record it read on screen, beside the error.
  const failing = await cell(client, { jobId: 'job-1' }, async () => {
    throw new Error('Outputs unavailable');
  })();
  assert.equal(failing.error, 'Outputs unavailable');
  assert.ok(failing.detail.includes('9007199254740993'));
});

test('Export complete preview and Export manifest and outcomes keep every digit', async () => {
  const seeds = ['9007199254740992', '9007199254740993', UINT64_MAX];
  const text = `{"id": "grid-1", "cells": [], "submission": {"seeds": [${seeds.join(', ')}]}}`;
  const { client, asked } = companion({ '/grids/grid-1': text, '/grids/previews/grid-1': text });
  for (const preview of [false, true]) {
    const { downloads, error } = await gridExport(client)({ id: 'grid-1' }, preview);
    assert.equal(error, '');
    const [[name, written]] = downloads;
    assert.equal(name, preview ? 'grid-preview.json' : 'grid-results.json');
    assert.deepEqual(
      (parseExactJSON(written) as { submission: { seeds: bigint[] } }).submission.seeds,
      seeds.map(BigInt),
    );
  }
  assert.deepEqual(asked, [
    ['/grids/grid-1', true],
    ['/grids/previews/grid-1', true],
  ]);
});

const prepareCode = await componentFunctions('./views/Grids.svelte', [
  'prepare',
  'remember',
  'fail',
]);
/** The shipped Validate every cell handler with an incrementing seed from the base seed box. */
function prepareGrid(client: unknown, change: Record<string, unknown> = {}) {
  return new Function(
    'client',
    'gridState',
    'GridReviewGuard',
    'change',
    `'use strict';
    let departed = false, recoveryBlocked = false, dispatchPending = false, retryPending = false, loadGeneration = 0;
    let busy = false, error = '', confirmed = false, preview = null, grid = null, selected = [];
    let cellPage = 0, requestKey = '', retryKey = '', retryIndices = [], reviewedFields = null;
    let reviewedKey = null;
    let fields = { ...gridState.defaultGridFields(), axisA: '8.steps', valuesA: '[20, 30, 40]',
      seedPolicy: 'increment', seedBinding: '8.seed', baseSeed: ${Number(MAX_SAFE)}, ...change };
    const draft = { workflow: { id: 'w' } }, storage = 'dgxm.studio.grid.v1';
    const sessionStorage = { setItem() {} };
    const definition = gridState.gridDefinitionKey(draft, fields);
    const reviewGuard = new GridReviewGuard();
    const $state = { snapshot: (value) => structuredClone(value) };
    ${prepareCode}
    return async () => { await prepare(); return { preview, error }; };`,
  )(client, gridState, GridReviewGuard, change);
}

test('an incrementing grid from base 2**53 - 1 records and exports each cell seed exactly', async () => {
  // Validate every cell sends the base seed as StudioClient writes a body.
  const sent: string[] = [];
  const review = {
    request: async (path: string, body: unknown) => {
      sent.push(`${path} ${JSON.stringify(body)}`);
      return { id: 'review-1', digest: 'd', ready: true, cells: [] };
    },
  };
  const { error } = await prepareGrid(review)();
  assert.equal(error, '');
  assert.match(sent[0], /^\/grids\/preview\?summary=true /);
  assert.match(
    sent[0],
    /"seed_policy":"increment","base_seed":9007199254740991,"seed_binding":"8\.seed"/,
  );
  // The companion adds the cell index to the base seed as a Python int: one cell past the base is
  // 2**53, the next 2**53 + 1, which a browser double cannot hold. Each record keeps its digits.
  const seeds = [0n, 1n, 2n].map((index) => String(MAX_SAFE + index));
  const texts: Record<string, string> = {};
  seeds.forEach((seed, index) => (texts[`/jobs/job-${index}`] = record(`job-${index}`, [seed])));
  texts['/grids/grid-1'] =
    `{"id": "grid-1", "cells": [${seeds.map((seed, index) => `{"index": ${index}, "job_id": "job-${index}", "seed": ${seed}}`).join(', ')}]}`;
  const { client } = companion(texts);
  const exported = [];
  for (const index of [0, 1, 2]) {
    const { downloads } = await cell(client, { jobId: `job-${index}` })();
    exported.push(downloads[0][1]);
  }
  exported.forEach((text, index) => {
    const exact = parseExactJSON(text) as {
      submission: { effective: { seeds: Record<string, unknown> } };
    };
    assert.equal(String(exact.submission.effective.seeds['8.seed']), seeds[index]);
  });
  assert.ok(exported[2].includes('9007199254740993') && !exported[2].includes('9007199254740992'));
  const { downloads } = await gridExport(client)({ id: 'grid-1' }, false);
  const cells = (parseExactJSON(downloads[0][1]) as { cells: { seed: unknown }[] }).cells;
  assert.deepEqual(
    cells.map((row) => String(row.seed)),
    seeds,
  );
});

test('the comparison keeps adjacent large seeds apart and names a deep field it compared whole', () => {
  const read = (seed: string) => readExactJSON(`{"seed": ${seed}, "steps": 20}`);
  assert.deepEqual(parameterDifferences(read('9007199254740992'), read('9007199254740993')), [
    { key: 'seed', left: 9007199254740992n, right: 9007199254740993n },
  ]);
  assert.deepEqual(
    parameterDifferences(read(UINT64_MAX), read('18446744073709551614')).map((row) => [
      differenceText(row.left),
      differenceText(row.right),
    ]),
    [[UINT64_MAX, '18446744073709551614']],
  );
  assert.deepEqual(parameterDifferences(read(UINT64_MAX), read(UINT64_MAX)), []);
  // A number the browser already rounded can never be said to match.
  const rounded = JSON.parse(`{"seed": ${UINT64_MAX}}`);
  const [row] = parameterDifferences(rounded, rounded);
  assert.equal(row.key, 'seed');
  assert.match(differenceText(row.left), /above 9007199254740991 that this browser holds rounded/);
  // A difference below the depth bound is one row for the whole nested value, not silence.
  let left: unknown = { v: 1 },
    right: unknown = { v: 2 };
  for (let depth = 0; depth < COMPARE_DEPTH + 1; depth++)
    [left, right] = [{ n: left }, { n: right }];
  const deep = parameterDifferences(left, right);
  assert.equal(deep.length, 1);
  assert.equal(deep[0].whole, true);
  assert.equal(deep[0].key.split('.').length, COMPARE_DEPTH + 1);
  assert.match(differenceText(deep[0].right), /"v": 2/);
  assert.deepEqual(parameterDifferences(left, structuredClone(left)), []);
});

test('the comparison reads exact records and says when it compared a field whole', () => {
  const source = readFileSync(
    new URL('./components/ComparisonDetails.svelte', import.meta.url),
    'utf8',
  );
  assert.match(source, /exactJob\(client, id\)/);
  assert.doesNotMatch(source, /fullJob|JSON\.stringify/);
  assert.match(source, /differenceText\(row\.left\)/);
  assert.match(
    source,
    /Fields nested deeper than \{COMPARE_DEPTH\} levels are compared as one value\./,
  );
  const cellSource = readFileSync(
    new URL('./components/GridCellDetails.svelte', import.meta.url),
    'utf8',
  );
  assert.doesNotMatch(cellSource, /JSON\.stringify|exportJSON/);
  const grids = readFileSync(new URL('./views/Grids.svelte', import.meta.url), 'utf8');
  assert.doesNotMatch(grids, /exportJSON/);
});

const twoAxes = { axisA: '8.steps', axisB: '8.cfg', valuesA: '[20]', valuesB: '[4]' };

async function checkAxis(axis: 'A' | 'B', text: string, pattern: RegExp) {
  const fields = { ...twoAxes, ['values' + axis]: text };
  const sent: string[] = [];
  const originalFetch = globalThis.fetch;
  let result;
  try {
    globalThis.fetch = async (url, init) => {
      sent.push(String(url) + ' ' + String(init?.body));
      return new Response('{"id":"plan","digest":"d","cells":[]}');
    };
    result = await prepareGrid(new StudioClient('fixture'), fields)();
  } finally {
    globalThis.fetch = originalFetch;
  }
  const { error, preview } = result;
  const body = await renderComponent('./components/GridDefinition.svelte', {
    client: { request: async () => ({ records: [], next_offset: null }) },
    editable: ['steps', 'cfg'].map((name) => ({
      id: '8.' + name,
      type: 'FLOAT',
      node_id: '8',
      input_name: name,
      label: name,
      resolved: true,
    })),
    ...gridState.defaultGridFields(),
    ...fields,
    hasWorkflow: true,
    busy: false,
    blocked: false,
    onvalidate() {},
  });
  const end = body.indexOf('Validate every cell');
  const button = body.slice(body.lastIndexOf('<button', end), end);
  assert.equal(sent.length, 0, 'unexpected preview: ' + sent[0]?.slice(0, 250));
  assert.equal(preview, null);
  assert.match(error, new RegExp('^Axis ' + axis + ' '));
  assert.match(error, pattern);
  assert.match(button, /disabled/);
  assert.match(button, /aria-describedby="grid-validate-reason"/);
  const reason = body.match(/<small id="grid-validate-reason"[^>]*>([^<]*)<\/small>/);
  assert.equal(reason?.[1], error, 'the page and request give the same reason');
}

for (const axis of ['A', 'B'] as const) {
  for (const literal of ['1e400', '-1e400']) {
    test(`Axis ${axis} blocks ${literal} on the page and in the preview request`, async () => {
      await checkAxis(axis, '[' + literal + ']', new RegExp(literal + ', a number too large'));
    });
  }
  test(`Axis ${axis} names the nested overflow in a value list`, async () => {
    await checkAxis(
      axis,
      '[2,{"settings":[-1E999]}]',
      /1\.settings\.0 is -1E999, a number too large/,
    );
  });
  for (const sign of ['', '-']) {
    for (const digits of [4300, 4301]) {
      test(`Axis ${axis} refuses a ${sign || '+'} integer of ${digits} digits by the right rule`, async () => {
        const literal = sign + '9'.repeat(digits);
        const pattern =
          digits > 4300 ? /4,300 digits/ : new RegExp(literal + ', a whole number outside');
        await checkAxis(axis, '[' + literal + ']', pattern);
      });
    }
  }
  for (const literal of ['1e-400', '-4.9999999999999999', '0.1234567890123456789']) {
    test(`Axis ${axis} cannot send ${literal} as a different value`, async () => {
      await checkAxis(axis, '[' + literal + ']', /change|round/i);
    });
  }
  test(`Axis ${axis} refuses excessive nesting before serialization`, async () => {
    await checkAxis(axis, '['.repeat(30000) + '5' + ']'.repeat(30000), /deep|nesting/i);
  });
}

test('the preview sends validated values once and never reinterprets the axis text', async () => {
  const valuesA = '["1e400", 1.25, 5e-324, -1.5e+22, 9007199254740991]';
  const valuesB = '[{"cfg": 1.20e-2}, ["-1e400"], 2e2]';
  const parse = JSON.parse;
  const sent: string[] = [];
  const reads = new Map([
    [valuesA, 0],
    [valuesB, 0],
  ]);
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = async (url, init) => {
      assert.equal(String(url), '/api/v1/grids/preview?summary=true');
      sent.push(String(init?.body));
      return new Response('{"id":"review","digest":"d","cells":[]}');
    };
    JSON.parse = ((text: string) => {
      if (reads.has(text)) {
        reads.set(text, reads.get(text)! + 1);
        if (reads.get(text)! > 1) return [null];
      }
      return parse(text);
    }) as typeof JSON.parse;
    const { error } = await prepareGrid(new StudioClient('fixture'), {
      ...twoAxes,
      valuesA,
      valuesB,
    })();
    assert.equal(error, '');
  } finally {
    JSON.parse = parse;
    globalThis.fetch = originalFetch;
  }
  assert.equal(sent.length, 1);
  assert.deepEqual(parse(sent[0]).axes, [
    { name: twoAxes.axisA, values: parse(valuesA) },
    { name: twoAxes.axisB, values: parse(valuesB) },
  ]);
  assert.ok([...reads.values()].every((count) => count <= 1));
});

test('Validate every cell explains the safe integer range even for exact powers of two', async () => {
  const ready = { axisA: '8.seed', axisB: '', valuesA: '[20, 30]', valuesB: '' };
  const blocker = (change: Record<string, unknown>) =>
    gridState.validateBlocker(true, { ...ready, ...change });
  assert.equal(blocker({ valuesA: '[9007199254740991, -9007199254740991, 1]' }), '');
  // 2**53 is exactly representable, but its next integer would become the same number.
  assert.equal(
    blocker({ valuesA: '[9007199254740992]' }),
    'Axis A holds 9007199254740992, a whole number outside the safe integer range of -9007199254740991 to 9007199254740991. Use a value inside that range.',
  );
  assert.match(
    blocker({ valuesA: '[-9007199254740993]' }),
    /^Axis A holds -9007199254740993, a whole number outside the safe integer range of -9007199254740991 to 9007199254740991\./,
  );
  assert.equal(
    blocker({ valuesA: '[9007199254740993]' }),
    'Axis A holds 9007199254740993, a whole number outside the safe integer range of -9007199254740991 to 9007199254740991. Use a value inside that range.',
  );
  assert.equal(
    blocker({ axisB: '8.cfg', valuesB: `[9007199254740992, 9007199254740993, ${UINT64_MAX}]` }),
    `Axis B holds 9007199254740992, 9007199254740993 and ${UINT64_MAX}, whole numbers outside the safe integer range of -9007199254740991 to 9007199254740991. Use values inside that range.`,
  );
  // These exponent forms keep their decimal values when written.
  assert.equal(blocker({ valuesA: '[1e22]' }), '');
  assert.equal(blocker({ valuesA: '[1e21, -2.5e30, 1.5]' }), '');
  // The same size written as digits is a whole number, and a whole float below 1e21 would be
  // sent as digits: both are refused, as before.
  assert.match(
    blocker({ valuesA: '[10000000000000000000000]' }),
    /^Axis A holds 10000000000000000000000, a whole number outside /,
  );
  assert.match(blocker({ valuesA: '[1e20]' }), /^Axis A holds 100000000000000000000, a whole /);
  // A caller may pass an already rounded seed even though the box rejects it.
  const typed = Number('9007199254740993');
  assert.equal(blocker({ seedPolicy: 'increment', baseSeed: Number(MAX_SAFE) }), '');
  assert.equal(
    blocker({ seedPolicy: 'increment', baseSeed: typed }),
    'The base seed is above 9007199254740991, the largest safe integer. Use a smaller base seed.',
  );
  assert.equal(blocker({ seedPolicy: 'fixed', baseSeed: typed }), '', 'Fixed sends no base seed');
  // The definition shows the line and keeps Validate off.
  const body = await renderComponent('./components/GridDefinition.svelte', {
    client: { request: async () => ({ records: [], next_offset: null }) },
    editable: [
      {
        id: '8.seed',
        type: 'INT',
        node_id: '8',
        label: 'Seed',
        input_name: 'seed',
        resolved: true,
      },
    ],
    ...gridState.defaultGridFields(),
    ...ready,
    valuesA: '[9007199254740993]',
    hasWorkflow: true,
    busy: false,
    blocked: false,
    onvalidate() {},
  });
  const button = body.slice(body.lastIndexOf('<button', body.indexOf('Validate every cell')));
  assert.match(button.slice(0, button.indexOf('>')), /disabled/);
  assert.match(visibleText(body), /Axis A holds 9007199254740993, a whole number outside/);
  // Validate every cell itself checks the same, so nothing rounded is ever sent.
  for (const change of [{ axisA: '8.seed', valuesA: '[9007199254740993]' }, { baseSeed: typed }]) {
    const sent: string[] = [];
    const client = { request: async (path: string) => (sent.push(path), {}) };
    const { error, preview } = await prepareGrid(client, change)();
    assert.deepEqual(sent, []);
    assert.equal(preview, null);
    assert.match(error, /safe integer/);
  }
});

test('an axis cannot bypass the integer digit limit by falling back to a rounded number', () => {
  for (const sign of ['', '-']) {
    const refusal = gridState.validateBlocker(true, {
      axisA: '8.seed',
      axisB: '',
      valuesA: `[${sign}${'9'.repeat(4301)},20]`,
      valuesB: '',
    });
    assert.match(refusal, /4,300 digits/);
  }
});

test('a failed axis read never falls back to a second, rounded parse', () => {
  // Simulate a parser that cannot complete the first read.
  const parse = JSON.parse;
  let calls = 0;
  JSON.parse = ((text: string) => {
    calls += 1;
    if (calls === 1) throw new RangeError('Maximum call stack size exceeded');
    return parse(text);
  }) as typeof JSON.parse;
  let refusal: string;
  try {
    refusal = gridState.validateBlocker(true, {
      axisA: '8.seed',
      axisB: '',
      valuesA: '[9007199254740993, 20]',
      valuesB: '',
    });
  } finally {
    JSON.parse = parse;
  }
  assert.equal(calls, 1);
  assert.match(refusal, /^Axis A values are nested too deeply to send/);
});
