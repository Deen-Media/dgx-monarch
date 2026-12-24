import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import type { StoredRecord } from './contracts.ts';
import { emptyDraft } from './model.ts';
import { componentLogic, flushSync, markupExpression } from './componentLogic.js';
import { renderComponent, visibleText } from './renderHarness.js';

// What a list or a control shows after the data behind it changed, run on the shipped scripts.
const settle = async () => {
  await new Promise((resolve) => setImmediate(resolve));
  flushSync();
};
const row = (id: string, data: Record<string, unknown>) =>
  ({ id, revision: 1, data }) as unknown as StoredRecord;

test('an experiment opened from Library is listed outside the active project', async () => {
  const saved = new Map([['dgxm.studio.experiment.selection', 'other-grid']]);
  globalThis.sessionStorage = {
    getItem: (key: string) => saved.get(key) ?? null,
    removeItem: (key: string) => void saved.delete(key),
  } as unknown as Storage;
  const records = [
    row('mine-grid', { name: 'Mine', project_ids: ['mine'] }),
    row('other-grid', { name: 'Other', project_ids: ['other'], grid_request: {} }),
    row('third-grid', { name: 'Third', project_ids: ['other'] }),
  ];
  const view = await componentLogic(
    './components/ExperimentLibrary.svelte',
    {
      client: { request: async () => ({ records, next_offset: null }) },
      projectId: 'mine',
      onload: async () => {},
      onresume: async () => {},
    },
    {
      listed: 'visible.map((row) => row.id)',
      record: 'record?.id',
      choose: 'selected = args[0]',
    },
  );
  await settle();
  await settle();
  assert.deepEqual([...view.listed()], ['mine-grid', 'other-grid']);
  assert.equal(view.record(), 'other-grid', 'so Load definition can load it');
  view.choose('mine-grid');
  assert.deepEqual([...view.listed()], ['mine-grid'], 'the project filter still applies');
});

test('the notice of a saved grid does not stay beside a later failure', async () => {
  const view = await componentLogic(
    './components/ExperimentLibrary.svelte',
    {
      client: { request: async () => ({ records: [], next_offset: null }) },
      projectId: '',
      onload: async () => {},
      onresume: async () => {},
    },
    { run: 'run(args[0])', saved: "notice = 'Saved.'", shown: '({ notice, error })' },
  );
  await settle();
  view.saved();
  await view.run(async () => {
    throw new Error('The grid is gone.');
  });
  assert.deepEqual(view.shown(), { notice: '', error: 'The grid is gone.' });
});

test('operation receipts keep the newest first, as the companion lists them', async () => {
  const receipt = (id: string, created_at: number) => ({
    id,
    action: `receipt.${id}`,
    state: 'succeeded',
    created_at,
  });
  const text = visibleText(
    await renderComponent('./components/Operations.svelte', {
      client: {},
      capabilities: { operations: [] },
      operations: [receipt('newest', 3), receipt('middle', 2), receipt('oldest', 1)],
      onrefresh() {},
    }),
  );
  assert.deepEqual(text.match(/receipt\.\w+/g), [
    'receipt.newest',
    'receipt.middle',
    'receipt.oldest',
  ]);
});

test('the LoRA list says when it shows only part of the entries', async () => {
  const stack = async (count: number) =>
    visibleText(
      await renderComponent('./components/LoraStack.svelte', {
        draft: emptyDraft(),
        catalog: {
          loras: Array.from({ length: count }, (_, index) => ({
            name: `file-${index}.safetensors`,
            source_node: 'LoraLoader',
          })),
        },
        changeDraft() {},
        connections: [],
      }),
    );
  const long = await stack(150);
  assert.match(long, /Showing 100 of 150 entries/);
  assert.match(long, /Type in the box above to narrow the list\./);
  assert.match(long, /file-99\.safetensors/);
  assert.doesNotMatch(long, /file-100\.safetensors/);
  assert.doesNotMatch(await stack(100), /Showing/);
});

test('an inspected telemetry sample stays the same reading while new samples arrive', async () => {
  const CHARTS = './components/TelemetryCharts.svelte';
  const slider = (name: string) => markupExpression(CHARTS, 'input', 'type="range"', name);
  const history = (from: number, to: number) => [
    {
      id: 'spark.power',
      host: 'spark',
      metric: { id: 'power', source: 'gpu', unit: 'W', name: 'Power', aggregation: 'none' },
      points: Array.from({ length: to - from + 1 }, (_, index) => ({
        time: from + index,
        value: (from + index) * 10,
      })),
    },
  ];
  const view = await componentLogic(
    CHARTS,
    { history: history(1, 5) },
    { index: await slider('value'), move: await slider('oninput'), value: 'current?.value' },
  );
  const move = (value: number) => {
    view.move()({ currentTarget: { value: String(value) } });
    flushSync();
  };
  assert.deepEqual([view.index(), view.value()], [4, 50], 'the newest until one is chosen');
  move(2);
  assert.deepEqual([view.index(), view.value()], [2, 30]);
  // A full history drops its oldest sample for each new one.
  view.set({ history: history(2, 6) });
  assert.deepEqual([view.index(), view.value()], [1, 30]);
  view.set({ history: history(5, 9) });
  assert.deepEqual([view.index(), view.value()], [0, 50], 'a dropped sample gives the oldest left');
  move(4);
  assert.equal(view.value(), 90);
  view.set({ history: history(6, 10) });
  assert.deepEqual([view.index(), view.value()], [4, 100], 'the right end follows the newest');
});

const LIBRARY = './views/WorkspaceRecords.svelte';
const library = async (expose: Record<string, string>) =>
  componentLogic(
    LIBRARY,
    {
      snapshot: { records: {} },
      draft: { ...emptyDraft(), project_id: 'mine' },
      selected: null,
      activeJobs: [],
      layout: {},
      client: { request: async () => ({ records: [], next_offset: null }) },
      fail: (cause: unknown) => assert.fail(String(cause)),
    },
    expose,
  );

test('an appended style leaves the project filter and the ticked projects in Library', async () => {
  const view = await library({
    filter: 'projectFilter',
    membership: '$state.snapshot(membership)',
    choose: '(projectFilter = args[0], membership = args[1])',
  });
  await settle();
  assert.deepEqual([view.filter(), view.membership()], ['mine', ['mine']]);
  view.choose('', ['mine', 'other']);
  flushSync();
  const changed = { ...emptyDraft(), project_id: 'mine', styles: [{ id: 'ink', name: 'Ink' }] };
  view.set({ draft: changed });
  flushSync();
  assert.deepEqual([view.filter(), view.membership()], ['', ['mine', 'other']]);
  // Another active project still moves both.
  view.set({ draft: { ...changed, project_id: 'next' } });
  flushSync();
  assert.deepEqual([view.filter(), view.membership()], ['next', ['next']]);
});

test('Edit opens the text of the kind on screen, not a note the record also carries', async () => {
  const view = await library({
    kind: 'recordKind = args[0]',
    edit: `((record) => (${await markupExpression(LIBRARY, 'button', 'selectedRecord = record;', 'onclick')})())(args[0])`,
    text: 'recordText',
  });
  view.kind('styles');
  view.edit(row('ink', { name: 'Ink', prompt: 'ink wash, {prompt}', notes: 'from the workshop' }));
  assert.equal(view.text(), 'ink wash, {prompt}');
  view.kind('projects');
  view.edit(row('mine', { name: 'Mine', notes: 'two scenes', prompt: 'unused' }));
  assert.equal(view.text(), 'two scenes');
  view.edit(row('bare', { name: 'Bare' }));
  assert.equal(view.text(), '');
});

test('Settings names the window width from which the panel width applies', async () => {
  globalThis.location = { host: '127.0.0.1:8765' } as Location;
  const text = visibleText(
    await renderComponent('./views/Settings.svelte', {
      draft: emptyDraft(),
      width: 340,
      showTelemetry: true,
      showConsole: false,
      capabilities: {},
      onimport: async () => {},
      disconnect() {},
      fail() {},
    }),
  );
  // The widest window in which the stylesheet sets the width of Create's panel itself.
  const css = readFileSync(new URL('./styles/responsive.css', import.meta.url), 'utf8');
  const widths = css
    .split('@media ')
    .filter((block) => /\.controls-panel \{[^}]*[\s;{]width:/.test(block))
    .map((block) => Number(/^\(max-width: (\d+)px\)/.exec(block)?.[1]));
  assert.ok(widths.length && widths.every(Number.isFinite), String(widths));
  assert.ok(text.includes(`Used in windows wider than ${Math.max(...widths)} px.`), text);
});
