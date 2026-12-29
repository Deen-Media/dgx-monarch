import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import ts from 'typescript';
import { snapshot } from 'svelte/internal/client';
import { ApiError, requireRecordIdentity } from './api.ts';
import { denials, denyCleanup } from './storageFaults.ts';
import * as exact from './exactJson.ts';
import * as recovery from './sessionRecovery.ts';
import * as library from './libraryImport.ts';
import * as gridState from './gridState.ts';
import { GridReviewGuard, staleReview } from './gridReview.ts';
import { stackedInputs } from './stackAxis.ts';
import { dispatchAbsent } from './gridPassivePoll.ts';
import { submissionRefused } from './submissionRefusal.ts';
import { experimentDefinition } from './experimentRecords.ts';
import { emptyDraft } from './model.ts';

// Run each panel's script with plain state and its own mount and teardown
// callbacks. The tab's session store, request sequence and replies are shared.
const panels = {
  operation: [
    'components/Operations',
    `
    edit: (grace_s) => { action = 'reap.apply'; parameters = { grace_s }; },
    review, apply, pending: () => pending, plan: () => preview, checked: () => confirmed,
  `,
  ],
  library: [
    'components/LibraryTransfer',
    `
    edit: () => read({name: 'example.json', size: 14, text: async () => '{"records":{}}'}),
    review, apply, pending: () => uncertain, plan: () => plan, download,
    checked: () => confirmed, receipt: () => notice,
  `,
  ],
  grid: [
    'views/Grids',
    `
    edit: () => { fields.axisA = 'steps'; fields.valuesA = '[12,16]'; },
    review: prepare, apply: dispatch, pending: () => dispatchPending, plan: () => preview,
    refresh, retry, loadExperiment, exportGrid, select: () => { selected = [0]; },
  `,
  ],
};
type Panel = keyof typeof panels;
const scripts = new Map<string, string>();
function handlers(kind: Panel) {
  const [path, methods] = panels[kind];
  if (!scripts.has(path)) {
    const source = readFileSync(new URL('./' + path + '.svelte', import.meta.url), 'utf8');
    const instance = source.slice(source.indexOf('let {'), source.indexOf('</script>'));
    const script = ts.transpile(instance, { target: ts.ScriptTarget.ESNext });
    scripts.set(
      path,
      script +
        `
      return { ${methods} confirm: () => { confirmed = true; }, error: () => error };
    `,
    );
  }
  return scripts.get(path)!;
}

function tab(kind: Panel) {
  const saved = new Map<string, string>();
  globalThis.sessionStorage = {
    getItem: (key: string) => saved.get(key) ?? null,
    setItem: (key: string, value: string) => void saved.set(key, value),
    removeItem: (key: string) => void saved.delete(key),
  } as Storage;
  const calls: {
    path: string;
    body: any;
    answer: (data: any) => void;
    refuse: (e: Error) => void;
  }[] = [];
  const client = {
    request: (path: string, body: unknown) => {
      if (path === '/grids' && !body) return Promise.resolve({ items: [] });
      if (path.startsWith('/grids/previews/'))
        return Promise.resolve({ id: path.split('/')[3].split('?')[0], ready: true, cells: [] });
      return new Promise((answer, refuse) =>
        calls.push({
          path,
          body: body && JSON.parse(exact.writeBody(body)),
          answer,
          refuse,
        }),
      );
    },
  };
  let keys = 0;
  const mount = (restoreDraft = async () => {}) => {
    let refreshed = 0,
      downloaded = 0;
    const teardown = new Set<() => void>();
    const actions = [
      { id: 'reap.apply', available: true, parameters: [{ name: 'grace_s', default: 30 }] },
    ];
    const bind = {
      ...exact,
      ...library,
      ...recovery,
      ApiError,
      requireRecordIdentity,
      submissionRefused,
      gridState,
      GridReviewGuard,
      staleReview,
      stackedInputs,
      dispatchAbsent,
      experimentDefinition,
      GridPassivePoll: class {
        start() {}
        stop() {}
      },
      $props: () => ({
        client,
        capabilities: { operations: actions },
        draft: emptyDraft(),
        bindings: [],
        restoreDraft,
        onrefresh: () => refreshed++,
      }),
      $state: Object.assign((v: unknown) => v, { raw: (v: unknown) => v, snapshot }),
      $derived: (v: unknown) => v,
      $effect: () => {},
      crypto: { randomUUID: () => 'key-' + ++keys },
      exportText: () => downloaded++,
      onMount: (start: () => void | (() => void)) => {
        const stop = start();
        if (stop) teardown.add(stop);
      },
      onDestroy: (stop: () => void) => teardown.add(stop),
    };
    const panel = new Function(...Object.keys(bind), "'use strict';\n" + handlers(kind))(
      ...Object.values(bind),
    );
    return {
      ...panel,
      effects: () => ({ refreshed, downloaded }),
      close: () => teardown.forEach((stop) => stop()),
    };
  };
  return { mount, calls, saved };
}

const plan = (id: string, grace_s: number) => ({
  id,
  digest: 'digest-' + id,
  action: 'reap.apply',
  parameters: { grace_s },
  available: true,
  requires_confirmation: true,
  ready: true,
  changes: [],
  conflicts: [],
  repair_list: [],
  cells: [],
});
const success = { id: 'result', imported: 1, repair_list: [], cells: [] };
const refusal = { operation: 'not_found', library: 'library_preview', grid: 'grid_preview' };

for (const kind of ['operation', 'library'] as const) {
  const outcomes =
    kind === 'operation'
      ? ['success', 'not_found', 'stale_operation', 'uncertain']
      : ['success', 'library_preview', 'uncertain'];
  for (const denial of denials) {
    for (const outcome of outcomes) {
      test(`${kind} preserves ${outcome} after ${denial} denial at cleanup`, async () => {
        const { mount, calls, saved } = tab(kind);
        const panel = mount();
        await panel.edit(30);
        const reviewing = panel.review();
        calls[0].answer(plan('active', 30));
        await reviewing;
        panel.confirm();
        const applying = panel.apply();
        const retained = [...saved];
        const held = calls[1];
        assert.ok(held.body.idempotency_key);
        const restore = denyCleanup(denial);
        try {
          if (outcome === 'success') held.answer(success);
          else if (outcome === 'uncertain') held.refuse(new Error('lost reply'));
          else
            held.refuse(new ApiError(outcome === 'not_found' ? 404 : 409, 'real refusal', outcome));
          await assert.doesNotReject(applying);
          if (outcome === 'uncertain') {
            assert.equal(panel.pending(), true);
            assert.match(panel.error(), /lost reply/);
            assert.deepEqual([...saved], retained);
          } else {
            assert.equal(panel.pending(), false);
            assert.equal(panel.plan(), null);
            assert.equal(panel.checked(), false);
            if (outcome === 'success') {
              assert.equal(panel.effects().refreshed, 1);
              assert.doesNotMatch(panel.error(), /retry|not accepted|review.*again/i);
              if (kind === 'library') assert.match(panel.receipt(), /1 records imported/);
            } else assert.match(panel.error(), /real refusal/);
            if (denial === 'remove') assert.doesNotMatch(JSON.stringify([...saved]), /key-1/);
            // Restoring access must not turn this spent confirmation back into a send.
          }
        } finally {
          restore();
        }
        if (outcome !== 'uncertain') {
          const repeated = panel.apply();
          assert.equal(calls.length, 2);
          await repeated;
        }
        panel.close();
        const next = mount();
        if (outcome === 'uncertain') {
          assert.equal(next.pending(), true);
          next.confirm();
          const retry = next.apply();
          assert.deepEqual(calls[2].body, held.body);
          calls[2].answer(success);
          await retry;
        } else {
          assert.equal(next.pending(), false);
          assert.equal(next.plan(), null);
          await next.edit(45);
          const reviewing = next.review();
          calls[2].answer(plan('new', 45));
          await reviewing;
          next.confirm();
          const applying = next.apply();
          assert.notEqual(calls[3].body.idempotency_key, held.body.idempotency_key);
          calls[3].answer(success);
          await applying;
        }
        next.close();
      });
    }
  }
}

test('a late Library refusal cannot erase a same-key retry in a reopened panel', async () => {
  const { mount, calls, saved } = tab('library');
  const first = mount();
  await first.edit(30);
  const reviewing = first.review();
  calls[0].answer(plan('initial', 30));
  await reviewing;
  first.confirm();
  const applying = first.apply();
  first.close();

  const next = mount();
  assert.equal(next.pending(), true);
  next.confirm();
  const retry = next.apply();
  assert.equal(calls[2].path, '/library/import');
  assert.deepEqual(calls[2].body, calls[1].body);
  const retained = [...saved];
  assert.match(retained[0][1], /key-1/);
  calls[1].refuse(new ApiError(409, 'declined', 'library_preview'));
  await applying;
  assert.deepEqual([...saved], retained, 'same-key retry must remain recoverable');
  assert.equal(next.pending(), true);
  calls[2].refuse(new Error('lost reply'));
  await retry;
  assert.match(next.error(), /lost reply/);
  next.close();

  const restored = mount();
  assert.equal(restored.pending(), true);
  restored.confirm();
  const current = restored.apply();
  assert.deepEqual(calls[3].body, calls[2].body);
  calls[3].refuse(new ApiError(409, 'declined', 'library_preview'));
  await current;
  assert.equal(restored.pending(), false);
  assert.match(restored.error(), /declined/);
  assert.equal(saved.size, 0);
  restored.close();
});

for (const kind of ['operation', 'library', 'grid'] as const) {
  for (const outcome of ['success', 'refusal', 'unknown']) {
    test(
      `${kind} keeps a newer pending request after a closed panel receives ${outcome}`,
      { timeout: 2000 },
      async () => {
        const { mount, calls, saved } = tab(kind);
        const first = mount();
        await first.edit(30);
        const reviewing = first.review();
        calls[0].answer(plan('old', 30));
        await reviewing;
        first.confirm();
        const applying = first.apply();
        assert.equal(calls[1].body.idempotency_key, 'key-1');
        first.close();

        const next = mount();
        assert.equal(next.pending(), true);
        assert.equal(next.plan().id, 'old');
        next.confirm();
        const retry = next.apply();
        assert.equal(calls[2].path, calls[1].path);
        assert.deepEqual(calls[2].body, calls[1].body);
        calls[2].answer(success);
        await retry;
        assert.equal(next.pending(), false);
        assert.equal(next.error(), '');
        await next.edit(45);
        const checking = next.review();
        calls[3].answer(plan('new', 45));
        await checking;
        next.confirm();
        const current = next.apply();
        assert.equal(calls[4].body.idempotency_key, 'key-2');
        const retained = [...saved];
        assert.match(retained[0][1], /key-2/);
        if (outcome === 'success') calls[1].answer(success);
        else if (outcome === 'refusal')
          calls[1].refuse(new ApiError(404, 'declined', refusal[kind]));
        else calls[1].refuse(new Error('response lost'));
        await applying;
        assert.deepEqual([...saved], retained);
        assert.deepEqual(first.effects(), { refreshed: 0, downloaded: 0 });
        assert.equal(next.pending(), true);
        assert.equal(next.plan().id, 'new');
        assert.equal(next.error(), '');
        calls[4].refuse(new Error('uncertain'));
        await current;
        assert.equal(next.pending(), true);
        assert.match(next.error(), /uncertain/);
        next.close();
        const restored = mount();
        restored.confirm();
        const reconcile = restored.apply();
        assert.deepEqual(calls[5].body, calls[4].body);
        assert.equal(calls[5].path, calls[4].path);
        calls[5].answer(success);
        await reconcile;
        assert.equal(restored.pending(), false);
        assert.equal(restored.effects().refreshed, kind === 'grid' ? 0 : 1);
        restored.close();
      },
    );
  }
}

for (const kind of ['operation', 'grid'] as const) {
  test(
    `a closed ${kind} review cannot overwrite a later pending request`,
    { timeout: 2000 },
    async () => {
      const { mount, calls, saved } = tab(kind);
      const first = mount();
      await first.edit(30);
      const stale = first.review();
      first.close();
      const next = mount();
      await next.edit(45);
      const fresh = next.review();
      if (kind === 'operation') {
        assert.deepEqual(calls[0].body.parameters, { grace_s: 30 });
        assert.deepEqual(calls[1].body.parameters, { grace_s: 45 });
      }
      calls[1].answer(plan('new', 45));
      await fresh;
      next.confirm();
      const applying = next.apply();
      const retained = [...saved];
      assert.match(retained[0][1], /new/);
      calls[0].answer(plan('old', 30));
      await stale;
      assert.deepEqual([...saved], retained);
      assert.equal(next.pending(), true);
      assert.equal(next.plan().id, 'new');
      calls[2].answer(success);
      await applying;
      next.close();
    },
  );
}

test('a library export that arrives after leaving the page does not start a download', async () => {
  const { mount, calls } = tab('library');
  const first = mount();
  const stale = first.download(false);
  first.close();
  const next = mount();
  const fresh = next.download(false);
  calls[1].answer({ records: {} });
  await fresh;
  assert.equal(next.effects().downloaded, 1);
  calls[0].answer({ records: {} });
  await stale;
  assert.equal(first.effects().downloaded, 0);
  next.close();
});

for (const action of ['refresh', 'restore', 'retry', 'retry refusal', 'export']) {
  test(`a closed grid's ${action} cannot affect its replacement`, { timeout: 2000 }, async () => {
    const { mount, calls, saved } = tab('grid');
    const restored = Promise.withResolvers<void>();
    const first = mount(() => restored.promise);
    const grid = { id: 'run', cells: [{ index: 0, state: 'failed' }] };
    let stale: Promise<void>;
    if (action === 'restore') {
      stale = first.loadExperiment({
        grid_request: { draft: emptyDraft(), axes: [{ name: 'steps', values: [1] }] },
      });
    } else if (action === 'export') {
      stale = first.exportGrid(grid);
    } else {
      stale = first.refresh('run');
      if (action.startsWith('retry')) {
        calls[0].answer(grid);
        await stale;
        first.select();
        stale = first.retry();
      }
    }
    first.close();
    const held = calls.at(-1);
    const next = mount();
    if (action.startsWith('retry')) {
      const retry = next.retry();
      assert.equal(calls.at(-1)!.path, '/grids/run/retry?summary=true');
      assert.deepEqual(calls.at(-1)!.body, held!.body);
      calls.at(-1)!.answer(grid);
      await retry;
    }
    await next.edit();
    const reviewing = next.review();
    calls.at(-1)!.answer(plan('current', 30));
    await reviewing;
    next.confirm();
    const active = next.apply();
    const retained = [...saved];
    assert.match(retained[0][1], /"dispatchPending":true/);
    if (action === 'restore') restored.resolve();
    else if (action === 'retry refusal') held!.refuse(new ApiError(409, 'declined', 'grid_retry'));
    else held!.answer(grid);
    await stale;
    assert.deepEqual([...saved], retained);
    assert.equal(first.effects().downloaded, 0);
    calls.at(-1)!.answer(success);
    await active;
    next.close();
  });
}
