import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { ApiError, StudioClient } from './api.ts';
import { secondSide } from './artifactDraft.ts';
import type { Artifact } from './contracts.ts';
import { readExactJSON, showExactJSON, writeExactJSON } from './exactJson.ts';
import { dispatchAbsent, GridPassivePoll } from './gridPassivePoll.ts';
import { GridReviewGuard } from './gridReview.ts';
import * as gridState from './gridState.ts';
import type { Grid } from './gridState.ts';
import { submissionRefused } from './submissionRefusal.ts';
import { componentFunctions, renderComponent, visibleText } from './renderHarness.js';

const source = readFileSync(new URL('./views/Grids.svelte', import.meta.url), 'utf8');

// --- Exact cell seeds -------------------------------------------------------------------------

test('a grid summary is read with every digit of each cell seed, and shown that way', async () => {
  const asked: unknown[][] = [];
  const text =
    '{"id":"grid-1","cells":[{"index":0,"coordinates":{"8.seed":9007199254740992}},' +
    '{"index":1,"coordinates":{"8.seed":9007199254740993}}]}';
  const client = {
    request: async (...call: unknown[]) => {
      asked.push(call);
      return (call[3] as (text: string) => unknown)(text);
    },
  };
  const grid = await gridState.readGrid(client as never, '/grids/grid-1?summary=true');
  assert.deepEqual(asked[0].slice(0, 4), [
    '/grids/grid-1?summary=true',
    undefined,
    'GET',
    readExactJSON,
  ]);
  const shown = grid.cells.map((cell) => showExactJSON(cell.coordinates));
  assert.match(shown[0], /"8\.seed": 9007199254740992\n/);
  assert.match(shown[1], /"8\.seed": 9007199254740993\n/, 'the second seed is not the first');
  await gridState.readGrid(client as never, '/grids?summary=true', { preview_id: 'p' });
  assert.deepEqual(asked[1].slice(1, 4), [{ preview_id: 'p' }, 'POST', readExactJSON]);
  // Every grid the view reads goes through that reader, and every cell text through the exact one.
  assert.doesNotMatch(source, /client\s*\.request<Grid>/);
  assert.doesNotMatch(source, /JSON\.stringify\(cell/);
  assert.match(source, /<pre>\{showExactJSON\(cell\.coordinates\)\}<\/pre>/);
  assert.match(source, /<pre>\{showExactJSON\(cell\)\}<\/pre>/);
});

test('the digest in the line of a grid preview wraps on a narrow page', () => {
  assert.match(
    source,
    /<div class="surface">\s+<h2>[^]*?<p>\s+Preview \{preview\.id\} · digest \{/,
  );
  // The rule of the whole page: a word wider than its line breaks, also in a list, a card or a refusal.
  const base = readFileSync(new URL('./styles/base.css', import.meta.url), 'utf8');
  assert.match(base, /\nbody \{[^}]*\n  overflow-wrap: break-word;\n\}/);
});

test('a box that carries a name may be narrower than the name', () => {
  const css = ['pages', 'dialogs']
    .map((name) => readFileSync(new URL(`./styles/${name}.css`, import.meta.url), 'utf8'))
    .join('\n');
  for (const box of [
    '.operation-grid > *', // a saved record
    '.surface fieldset', // what an operation says of a typed value
    '.workflow-actions > span', // the file name of a cell's output
    '.command-row > span:first-child', // a packaged workflow in the command palette
  ]) {
    const at = css.indexOf(`\n${box}`);
    assert.ok(at >= 0, box);
    assert.match(css.slice(at, css.indexOf('}', at)), /\{\s+min-width: 0;\s+$/, box);
  }
  // The name of the workflow stands beside the heading of Grids, whole when it is short.
  assert.match(source, /<span class="tag">\{draft\.workflowName \|\| 'No workflow'\}<\/span>/);
  assert.match(
    css,
    /\.page-section > \.section-heading > \.tag \{\s+display: inline-block;\s+max-width: 45%;\s+white-space: normal;\s+\}/,
  );
});

test('the grid viewer shows an output chosen for both sides once', () => {
  const [a, b] = ['a', 'b'].map((id) => ({ id }) as Artifact);
  assert.equal(secondSide(a, b), b);
  assert.equal(secondSide(b, b), null);
  assert.equal(secondSide(b, null), null);
  assert.match(source, /<Viewer\s+artifact=\{output\}\s+compare=\{secondSide\(output, compare\)\}/);
});

// --- The shipped handlers ---------------------------------------------------------------------

const handlers = await componentFunctions('./views/Grids.svelte', [
  'prepare',
  'dispatch',
  'retry',
  'exportGrid',
  'remember',
  'persist',
  'fail',
]);
function grids(client: unknown, change: Record<string, unknown> = {}, storage?: unknown) {
  return new Function(
    'client',
    'gridState',
    'GridReviewGuard',
    'helpers',
    'change',
    'sessionStorage',
    `'use strict';
    const { submissionRefused, dispatchAbsent, readExactJSON, writeExactJSON } = helpers;
    const departed = false;
    let recoveryBlocked = false, dispatchPending = false, retryPending = false, loadGeneration = 0;
    let busy = false, error = '', confirmed = true, preview = { id: 'review' }, selected = [1];
    let grid = { id: 'grid/1?x', cells: [] };
    let cellPage = 0, requestKey = 'key', retryKey = '', retryIndices = [], reviewedFields = null;
    let reviewedKey = null;
    let fields = { ...gridState.defaultGridFields(), axisA: '8.steps', valuesA: '[20, 30]', ...change };
    const draft = { workflow: { id: 'w' } }, storage = 'dgxm.studio.grid.v1', downloads = [];
    const definition = gridState.gridDefinitionKey(draft, fields);
    const reviewGuard = new GridReviewGuard();
    const $state = { snapshot: (value) => structuredClone(value) };
    const crypto = { randomUUID: () => 'retry-key' };
    const requireRecordIdentity = (value) => value;
    const exportText = (text, name) => downloads.push([name, text]);
    ${handlers}
    return { prepare, dispatch, retry, exportGrid, downloads,
      state: () => ({ error, busy, dispatchPending, retryPending, preview, grid }) };`,
  )(
    client,
    gridState,
    GridReviewGuard,
    { submissionRefused, dispatchAbsent, readExactJSON, writeExactJSON },
    change,
    storage ?? { setItem() {} },
  );
}
const recording = (answer: unknown = { id: 'grid-1', cells: [] }) => {
  const paths: string[] = [];
  return {
    paths,
    client: {
      request: async (path: string) => {
        paths.push(path);
        return answer;
      },
    },
  };
};

test('a preview and a grid whose cells hold exact seeds are still saved for a reload', async () => {
  const stored = new Map<string, string>();
  const storage = { setItem: (key: string, text: string) => void stored.set(key, text) };
  const exact = (id: string) =>
    readExactJSON(
      `{"id":"${id}","digest":"d","ready":true,"total":2,"job_count":2,"expires_at":1796755000.5,` +
        '"cells":[{"index":0,"coordinates":{"8.seed":9007199254740992}},' +
        '{"index":1,"coordinates":{"8.seed":9007199254740993},"seed":18446744073709551615}]}',
    );
  const view = grids({ request: async () => exact('review-9') }, {}, storage);
  await view.prepare();
  assert.equal(view.state().error, '');
  assert.equal(view.state().preview.cells[1].coordinates['8.seed'], 9007199254740993n);
  const saved = JSON.parse(stored.get('dgxm.studio.grid.v1')!);
  assert.deepEqual(saved.preview, {
    id: 'review-9',
    digest: 'd',
    ready: true,
    total: 2,
    job_count: 2,
    expires_at: 1796755000.5,
    cells: [],
  });
  // The submitted grid, read the same way, is saved too.
  const submitted = grids({ request: async () => exact('grid-9') }, {}, storage);
  await submitted.dispatch();
  assert.equal(submitted.state().error, '');
  assert.equal(JSON.parse(stored.get('dgxm.studio.grid.v1')!).grid.id, 'grid-9');
});

test('only the review of a grid waits without a limit; submit and retry stop after 20 seconds', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  // A tunnel that no longer answers. The browser drops the request when the page aborts it.
  t.mock.method(
    globalThis,
    'fetch',
    (_input: string, { signal }: RequestInit) =>
      new Promise((_resolve, reject) =>
        signal!.addEventListener('abort', () => reject(signal!.reason)),
      ),
  );
  const outcome = async (action: 'prepare' | 'dispatch' | 'retry') => {
    const view = grids(new StudioClient('token'));
    void view[action]();
    t.mock.timers.tick(20_000);
    await new Promise((resolve) => setImmediate(resolve));
    return view.state();
  };
  const reviewing = await outcome('prepare');
  assert.deepEqual([reviewing.busy, reviewing.error], [true, '']);
  const limit = 'The companion did not answer within 20 seconds. It may still finish this request.';
  // The request id stays, so the next press asks for the same submit or retry again.
  const submitted = await outcome('dispatch');
  assert.deepEqual(
    [submitted.busy, submitted.error, submitted.dispatchPending],
    [false, limit, true],
  );
  const retried = await outcome('retry');
  assert.deepEqual([retried.busy, retried.error, retried.retryPending], [false, limit, true]);
});

test('a cell number too large to name a cell is refused before anything is sent', async () => {
  for (const excluded of ['9007199254740993', '0', '-2', '1.5', 'two', '3,,4']) {
    const { client, paths } = recording();
    const view = grids(client, { excluded });
    await view.prepare();
    assert.equal(view.state().error, 'Excluded cell numbers must be positive integers.', excluded);
    assert.deepEqual(paths, [], excluded);
  }
  assert.deepEqual(gridState.excludedCells(' 2, 5 '), [1, 4]);
  assert.deepEqual(gridState.excludedCells('  '), []);
});

test('one fractional exclusion blocks the whole preview even if it rounds to a cell', async () => {
  for (const text of ['1.0000000000000001', '4.9999999999999999', '4503599627370497.5', '1e-400']) {
    const { client, paths } = recording();
    const view = grids(client, { excluded: `2, ${text}, 3` });
    await view.prepare();
    assert.deepEqual(paths, [], text);
    assert.equal(view.state().error, 'Excluded cell numbers must be positive integers.', text);
  }
});

test('exact positive exclusions count from one even with a decimal point or exponent', () => {
  assert.deepEqual(gridState.excludedCells(' 001, +2, 3.0, .4e1, 50e-1 '), [0, 1, 2, 3, 4]);
  assert.deepEqual(gridState.excludedCells('9007199254740991'), [Number.MAX_SAFE_INTEGER - 1]);
});

test('a grid id is encoded in the retry and export paths', async () => {
  const { client, paths } = recording({ id: 'grid/1?x', cells: [] });
  const view = grids(client);
  await view.retry();
  assert.equal(view.state().error, '');
  await view.exportGrid({ id: 'grid/1?x', cells: [] }, false);
  await view.exportGrid({ id: 'review/2', cells: [] }, true);
  assert.deepEqual(paths, [
    '/grids/grid%2F1%3Fx/retry?summary=true',
    '/grids/grid%2F1%3Fx',
    '/grids/previews/review%2F2',
  ]);
});

test('a retry without an answer holds the submit of another grid and keeps its own', async () => {
  const paths: string[] = [];
  const view = grids({
    request: async (path: string) => {
      paths.push(path);
      if (paths.length === 1) throw new Error('no answer');
      return { id: path.startsWith('/grids?') ? 'another-grid' : 'grid/1?x', cells: [] };
    },
  });
  await view.retry();
  assert.equal(view.state().retryPending, true);
  await view.dispatch();
  assert.equal(paths.length, 1, 'the reviewed grid is not sent');
  await view.retry();
  assert.deepEqual(paths, Array(2).fill('/grids/grid%2F1%3Fx/retry?summary=true'));
  assert.deepEqual([view.state().retryPending, view.state().grid.id], [false, 'grid/1?x']);
  await view.dispatch();
  assert.equal(view.state().grid.id, 'another-grid');
  assert.match(source, /busy \|\| retryPending \|\| !confirmed[^}]*\}\n\s+onclick=\{dispatch\}/);
});

test('a refused dispatch or retry still says why when the session store cannot be written', async () => {
  // The store takes the first write (the pending mark) and refuses the one after the refusal.
  const full = () => {
    let writes = 0;
    return {
      setItem() {
        if (++writes > 1) throw new Error('The session store is full.');
      },
    };
  };
  const refusing = (code: string) => ({
    request: async () => {
      throw new ApiError(409, `The companion refused: ${code}`, code);
    },
  });
  const dispatched = grids(refusing('preview_expired'), {}, full());
  await dispatched.dispatch();
  assert.equal(dispatched.state().error, 'The companion refused: preview_expired');
  assert.equal(dispatched.state().dispatchPending, false);
  assert.equal(dispatched.state().busy, false);
  const retried = grids(refusing('grid_retry'), {}, full());
  await retried.retry();
  assert.equal(retried.state().error, 'The companion refused: grid_retry');
  assert.equal(retried.state().retryPending, false);
  assert.equal(retried.state().busy, false);
});

// --- The base seed ----------------------------------------------------------------------------

test('Validate every cell says why a base seed or a missing seed input stops it', async () => {
  const ready = { axisA: '8.steps', axisB: '', valuesA: '[20, 30]', valuesB: '' };
  const blocker = (change: Record<string, unknown>) =>
    gridState.validateBlocker(true, { ...ready, seedPolicy: 'increment', ...change } as never);
  const WHOLE = 'The base seed must be a whole number, 0 or above.';
  assert.equal(blocker({ seedBinding: '8.seed', baseSeed: 0 }), '');
  assert.equal(blocker({ seedBinding: '8.seed', baseSeed: 9007199254740991 }), '');
  for (const baseSeed of [null, -5, 1.5, Number.NaN, '7', -1152921504606847000])
    assert.equal(blocker({ seedBinding: '8.seed', baseSeed }), WHOLE, String(baseSeed));
  assert.match(blocker({ seedBinding: '8.seed', baseSeed: 2 ** 53 }), /^The base seed is above/);
  assert.equal(
    blocker({ seedBinding: '', baseSeed: 1 }),
    'Choose the seed input that the grid increments.',
  );
  // Fixed draft seeds send neither, so neither is judged.
  assert.equal(blocker({ seedPolicy: 'fixed', seedBinding: '', baseSeed: null }), '');
  // The reason is on the page beside the button, before any request.
  const body = await renderComponent('./components/GridDefinition.svelte', {
    client: {},
    editable: [],
    ...ready,
    seedPolicy: 'increment',
    seedBinding: '8.seed',
    baseSeed: -5,
    excluded: '',
    hasWorkflow: true,
    busy: false,
    blocked: false,
    onvalidate: () => {},
  });
  assert.ok(visibleText(body).includes(WHOLE));
  assert.match(body, /<button class="primary" disabled=""/);
  // The page hands the chosen seed input to the check: without one it asks for it.
  const definition = { client: {}, editable: [], ...ready, seedPolicy: 'increment', baseSeed: 1 };
  const rest = { excluded: '', hasWorkflow: true, busy: false, blocked: false, onvalidate() {} };
  const unchosen = await renderComponent('./components/GridDefinition.svelte', {
    ...definition,
    ...rest,
    seedBinding: '',
  });
  assert.ok(visibleText(unchosen).includes(blocker({ seedBinding: '', baseSeed: 1 })));
  assert.match(unchosen, /<button class="primary" disabled=""/);
  const chosen = await renderComponent('./components/GridDefinition.svelte', {
    ...definition,
    ...rest,
    seedBinding: '8.seed',
  });
  assert.doesNotMatch(chosen, /<button class="primary" disabled=""/);
  // The box commits numbers only: an emptied box keeps the seed it showed.
  const editor = readFileSync(
    new URL('./components/GridDefinition.svelte', import.meta.url),
    'utf8',
  );
  assert.doesNotMatch(editor, /bind:value=\{baseSeed\}/);
  assert.match(
    editor,
    /use:numberField=\{\{\s+value: baseSeed,\s+commit: commitSeed,\s+integer: 'exact',\s+min: 0,/,
  );
});

test('a base seed box without a number keeps the stored seed', async () => {
  // Which text counts as a number is numberField's to decide; gridSeedBox.test.ts types into the box.
  const code = await componentFunctions('./components/GridDefinition.svelte', ['commitSeed']);
  const box = new Function(`'use strict'; let baseSeed = 7; ${code}
    return { commitSeed, seed: () => baseSeed };`)();
  box.commitSeed(null);
  assert.equal(box.seed(), 7);
  box.commitSeed(12);
  assert.equal(box.seed(), 12);
});

// --- A lost cell ------------------------------------------------------------------------------

const cells = [
  { index: 0, coordinates: {}, state: 'succeeded' },
  { index: 1, coordinates: {}, state: 'failed' },
  { index: 2, coordinates: {}, state: 'lost' },
  { index: 3, coordinates: {}, state: 'cancelled' },
  { index: 4, coordinates: {}, state: 'lost' },
];
const run = { id: 'grid-1', state: 'partial', cells } as Grid;

test('the retry button counts the selected cells without calling a lost cell failed', async () => {
  const render = (selected: number[], retryPending = false) =>
    renderComponent('./components/GridRetry.svelte', {
      grid: run,
      selected,
      retryPending,
      disabled: !retryPending && !selected.length,
      onretry: () => {},
    });
  const failed = visibleText(await render([1, 3]));
  assert.equal(failed, 'Retry 2 selected cells');
  const one = visibleText(await render([1]));
  assert.equal(one, 'Retry 1 selected cell');
  const lost = visibleText(await render([1, 2]));
  assert.match(lost, /^Retry 2 selected cells /);
  assert.ok(
    lost.includes(
      'Cell 3 is lost: the driver holds its prompt in neither its queue nor its history, so Studio cannot tell whether it ran. Retry runs it again as a new job.',
    ),
    lost,
  );
  const both = visibleText(await render([2, 4]));
  assert.ok(both.includes('Cells 3 and 5 are lost: the driver holds their prompts in neither'));
  assert.ok(both.includes('whether they ran. Retry runs them again as new jobs.'));
  assert.doesNotMatch(lost + both + failed, /failed\/cancelled/);
  assert.equal(visibleText(await render([2], true)), 'Reconcile retained retry');
  assert.equal(visibleText(await render([])), 'Retry 0 selected cells');
  assert.match(await render([]), /<button disabled=""/);
  assert.match(source, /<GridRetry/);
  assert.doesNotMatch(source, /failed\/cancelled/);
});

// --- The passive poll -------------------------------------------------------------------------

test('only the companion saying it has no such grid clears the grid, not any 404', async () => {
  const flush = () => new Promise((resolve) => setImmediate(resolve));
  for (const [cause, missing] of [
    [new ApiError(404, 'Grid not found.', 'not_found'), true],
    [new ApiError(404, 'The companion has no such record or route (HTTP 404).'), false],
    [new ApiError(404, 'Not here', 'route_missing'), false],
  ] as const) {
    const log = { missing: [] as string[], reports: [] as string[] };
    const poll = new GridPassivePoll({
      read: async () => {
        throw cause;
      },
      target: () => 'grid-a',
      ticket: () => 0,
      paused: () => false,
      apply: () => {},
      missing: (id) => log.missing.push(id),
      report: (text) => log.reports.push(text),
      schedule: () => 1,
      cancel: () => {},
    });
    poll.start();
    await flush();
    poll.stop();
    assert.deepEqual(log.missing, missing ? ['grid-a'] : [], cause.message);
    if (!missing) assert.match(log.reports[0], /Background grid status refresh failed/);
  }
});
