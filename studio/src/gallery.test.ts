import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GALLERY_KINDS,
  GALLERY_STATES,
  differenceText,
  galleryEntries,
  galleryQuery,
  hasDimensions,
  virtualRows,
  parameterDifferences,
} from './gallery.ts';
import type { Artifact, Job } from './contracts.ts';
import { componentFunctions, renderComponent, visibleText } from './renderHarness.js';

const filter = {
  query: '',
  kind: '',
  operation: '',
  model: '',
  status: '',
  project: '',
  from: '',
  until: '',
  sort: 'newest',
};

test('gallery joins durable provenance for model, operation, status and project', () => {
  const artifacts = [
    { id: 'a', job_id: 'j', filename: 'a.png', created_at: 10, kind: 'image' },
  ] as Artifact[];
  const jobs = [
    {
      id: 'j',
      state: 'succeeded',
      submission: {
        project_id: 'p',
        requested: { operation: 'edit' },
        prompt: { '1': { inputs: { ckpt_name: 'model.safetensors' } } },
      },
    },
  ] as unknown as Job[];
  const [entry] = galleryEntries(artifacts, jobs);
  assert.equal(entry.job, jobs[0]);
  assert.equal(entry.operation, 'edit');
  assert.equal(entry.status, 'succeeded');
  assert.equal(entry.project, 'p');
  assert.deepEqual(entry.models, ['model.safetensors']);
  assert.equal(galleryEntries(artifacts, [])[0].status, 'unknown');
});

test('every gallery filter option maps to a field the companion stores', () => {
  const query = (changes: Partial<typeof filter>, scope = {}) =>
    new URLSearchParams(galleryQuery({ ...filter, ...changes }, { projectId: '', ...scope }));
  for (const { value } of GALLERY_STATES) {
    const params = query({ status: value });
    assert.notEqual(params.get('status'), 'input');
    assert.notEqual(params.get('status'), 'intermediate');
  }
  assert.equal(query({ status: 'intermediate' }).get('intermediate'), 'true');
  assert.equal(query({ status: 'intermediate' }).has('status'), false);
  assert.equal(query({ status: 'failed' }).get('status'), 'failed');
  assert.deepEqual(
    GALLERY_KINDS.map((option) => option.value),
    ['', 'image', 'video', 'input', 'mask'],
  );
  assert.equal(query({ kind: 'input' }).get('kind'), 'input');
  const sized = query({}, { projectId: 'p', width: 512, height: null });
  assert.equal(sized.get('width'), '512');
  assert.equal(sized.has('height'), false);
  assert.equal(sized.get('project_id'), 'p');
  assert.equal(query({ sort: 'oldest' }).get('sort'), 'oldest');
  const typed = query({ query: 'a fox', operation: 'edit', model: 'krea' });
  assert.deepEqual(
    ['q', 'operation', 'model'].map((name) => typed.get(name)),
    ['a fox', 'edit', 'krea'],
  );
  // Both chosen days count whole, in the browser's own time zone.
  const days = query({ from: '2026-03-01', until: '2026-03-02' });
  assert.equal(Number(days.get('after')), new Date(2026, 2, 1).getTime() / 1000);
  assert.equal(Number(days.get('before')), (new Date(2026, 2, 3).getTime() - 1) / 1000);
  assert.equal(query({}).has('after') || query({}).has('before'), false);
});

const compareCode = await componentFunctions('./views/Gallery.svelte', ['compareWith']);
test('Compare on the output in view asks for a second one instead of comparing it with itself', () => {
  const press = (selected: { id: string } | null, id: string) => {
    const calls: unknown[][] = [];
    const record =
      (name: string) =>
      (...args: unknown[]) =>
        calls.push([name, ...args]);
    new Function(
      'selected',
      'onselect',
      'oncompare',
      'setNotice',
      'navigate',
      `'use strict'; ${compareCode} return compareWith;`,
    )(
      selected,
      record('select'),
      record('compare'),
      record('notice'),
      record('navigate'),
    )({ id });
    return calls;
  };
  const asks = [
    ['select', { id: 'a' }],
    ['notice', 'Choose the second comparison output.'],
  ];
  assert.deepEqual(press(null, 'a'), asks);
  assert.deepEqual(press({ id: 'a' }, 'a'), asks);
  assert.deepEqual(press({ id: 'a' }, 'b'), [
    ['compare', { id: 'b' }],
    ['navigate', 'workspace'],
  ]);
});

test('size filters are offered only when loaded rows carry dimensions', () => {
  const output = { id: 'o', job_id: 'j', filename: 'o.png', created_at: 1, kind: 'image' };
  assert.equal(
    hasDimensions([{ ...output, metadata: { width: null } }] as unknown as Artifact[]),
    false,
  );
  assert.equal(hasDimensions([output] as Artifact[]), false);
  assert.equal(hasDimensions([{ ...output, metadata: { width: 512 } }] as Artifact[]), true);
});

test('Gallery opens without an empty-state flash, unreachable states or output size filters', async () => {
  const noop = async () => {};
  const body = await renderComponent('./views/Gallery.svelte', {
    snapshot: { records: {} },
    jobs: [],
    projectId: '',
    selected: null,
    client: { request: noop },
    navigate: () => {},
    onselect: () => {},
    oncompare: () => {},
    reuse: noop,
    setNotice: () => {},
  });
  const text = visibleText(body);
  assert.match(text, /Loading outputs…/);
  assert.doesNotMatch(text, /No matching outputs/);
  assert.match(text, /Width and height filters apply to uploaded inputs and masks/);
  assert.doesNotMatch(body, /type="number"/);
  assert.doesNotMatch(body, /<option value="input">input<\/option>/);
  assert.match(body, /<option value="intermediate">Intermediate previews<\/option>/);
  assert.match(body, /<option value="input">Uploaded inputs<\/option>/);
});

test('a settled filter change keeps the current page until the new page arrives', async () => {
  const loadCode = await componentFunctions('./views/Gallery.svelte', ['loadPage']);
  const harness = new Function(
    'client',
    `'use strict';
    let generation = 0, loading = true, loadError = '', nextCursor = null, scroller = undefined;
    let loaded = [{ id: 'kept' }];
    const query = 'limit=100';
    ${loadCode}
    return { loadPage, state: () => ({ loaded, loading, loadError, nextCursor }) };`,
  );
  let finish!: (page: unknown) => void;
  let refuse!: (cause: Error) => void;
  const replies = [
    new Promise((resolve) => {
      finish = resolve;
    }),
    new Promise((_resolve, reject) => {
      refuse = reject;
    }),
  ];
  const gallery = harness({ request: () => replies.shift() });
  const pending = gallery.loadPage('kind=video', true);
  assert.deepEqual(gallery.state().loaded, [{ id: 'kept' }], 'no blank grid during the request');
  assert.equal(gallery.state().loading, true);
  finish({ items: [{ id: 'video' }], next_cursor: 'next' });
  await pending;
  assert.deepEqual(gallery.state().loaded, [{ id: 'video' }]);
  assert.equal(gallery.state().nextCursor, 'next');
  const failed = gallery.loadPage('kind=image', true);
  refuse(new Error('Companion unavailable'));
  await failed;
  assert.deepEqual(gallery.state(), {
    loaded: [{ id: 'video' }],
    loading: false,
    loadError: 'Companion unavailable',
    nextCursor: null, // Load more results adds no page of another filter.
  });
});

test('virtual gallery bounds mounted items independently of total library size', () => {
  const window = virtualRows(100000, 1000, 660, 33000);
  assert.equal(window.columns, 4);
  assert.ok(window.end - window.start <= 16);
  assert.equal(window.before, 32670);
  assert.equal(virtualRows(0, 1, 1, 0).end, 0);
});
test('comparison reports changed and missing values without guessing semantics', () => {
  assert.deepEqual(parameterDifferences({ seed: 1, lora: ['x'] }, { seed: 2 }), [
    { key: 'lora[0]', left: 'x', right: undefined },
    { key: 'seed', left: 1, right: 2 },
  ]);
});
test('a leading empty key stays distinct from the root and its other children', () => {
  for (const child of [{ a: 1 }, [1]]) {
    const rows = parameterDifferences({ '': child }, child);
    assert.equal(rows.length, 2);
    assert.notEqual(rows[0].key, rows[1].key);
    assert.ok(rows.some((row) => row.left === 1 && row.right === undefined));
    assert.ok(rows.some((row) => row.right === 1 && row.left === undefined));
  }
  const [change] = parameterDifferences({ '': { a: 1 }, a: 2 }, { '': { a: 3 }, a: 2 });
  assert.deepEqual([change?.left, change?.right], [1, 3]);
  assert.notEqual(change.key, 'a');
});

test('two submissions of different shape never compare as the same', () => {
  const rows = (left: unknown, right: unknown) =>
    parameterDifferences(left, right).map((row) => [row.key, row.left, row.right]);
  // An empty list or map is a value of its own: not a missing key, and not each other.
  assert.deepEqual(rows({ loras: [] }, {}), [['loras', [], undefined]]);
  assert.deepEqual(rows({ loras: {} }, {}), [['loras', {}, undefined]]);
  assert.deepEqual(rows({ loras: [] }, { loras: {} }), [['loras', [], {}]]);
  assert.deepEqual(rows({ a: { b: [] } }, { a: { b: ['x'] } }), [
    ['a.b', [], undefined],
    ['a.b[0]', undefined, 'x'],
  ]);
  assert.deepEqual(rows({ loras: [] }, { loras: [] }), []);
  assert.equal(parameterDifferences({ loras: [] }, {})[0].whole, undefined);
  assert.equal(differenceText([]), '[]');
  // A key that holds a dot is not the nested key of the same spelling.
  assert.deepEqual(rows({ 'a.b': 1 }, { a: { b: 1 } }), [
    ['a.b', undefined, 1],
    ['a\\.b', 1, undefined],
  ]);
  // A list is not a map keyed by its indices.
  assert.deepEqual(rows({ link: ['4', 0] }, { link: { 0: '4', 1: 0 } }), [
    ['link.0', undefined, '4'],
    ['link.1', undefined, 0],
    ['link[0]', '4', undefined],
    ['link[1]', 0, undefined],
  ]);
  assert.deepEqual(rows({ 'x[0]': 1 }, { x: [1] }), [
    ['x[0]', undefined, 1],
    ['x\\[0]', 1, undefined],
  ]);
  assert.deepEqual(rows({ 'a\\': { b: 1 } }, { 'a\\.b': 1 }), [
    ['a\\\\.b', 1, undefined],
    ['a\\\\\\.b', undefined, 1],
  ]);
  // The ordinary paths read as before: node ids and input names joined by dots.
  assert.deepEqual(rows({ prompt: { 3: { inputs: { seed: 1 } } } }, { prompt: {} }), [
    ['prompt', undefined, {}],
    ['prompt.3.inputs.seed', 1, undefined],
  ]);
  // Two empty submissions have nothing to compare.
  assert.deepEqual(rows({}, {}), []);
  assert.deepEqual(rows({}, { seed: 1 }), [['seed', undefined, 1]]);
});
