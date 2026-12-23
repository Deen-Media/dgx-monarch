import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { ApiError } from './api.ts';
import type { StoredRecord } from './contracts.ts';
import { emptyDraft } from './model.ts';
import { componentLogic, flushSync, markupExpression } from './componentLogic.js';
import { renderComponent } from './renderHarness.js';

// The shipped Library script against a companion that holds its records in a map.
const LIBRARY = './views/WorkspaceRecords.svelte';
const settle = async () => {
  await new Promise((resolve) => setImmediate(resolve));
  flushSync();
};
const row = (id: string, revision = 1) =>
  ({ id, revision, data: { name: id } }) as unknown as StoredRecord;

/** The snapshot of a companion that lists the newest rows only; the default lists none. */
const snapshotOf = (rows: StoredRecord[], listed = 0) => ({
  records: { projects: rows.slice(0, listed) },
  omitted: rows.length > listed ? { projects: rows.length - listed } : {},
});

async function library(rows: StoredRecord[], project = '', listed = 0) {
  const calls: string[] = [],
    notices: string[] = [],
    failures: string[] = [];
  const press = (mark: string) => markupExpression(LIBRARY, 'button', mark, 'onclick');
  let draft = { ...emptyDraft(), project_id: project };
  const view = await componentLogic(
    LIBRARY,
    {
      snapshot: snapshotOf(rows, listed),
      draft,
      selected: null,
      activeJobs: [],
      layout: {},
      client: {
        request: async (path: string, body?: { revision: number }, method = 'GET') => {
          if (method !== 'DELETE') return { records: [...rows], next_offset: null };
          calls.push(`${path}@${body!.revision}`);
          const index = rows.findIndex((item) => path.endsWith(`/${item.id}`));
          if (rows[index].revision !== body!.revision)
            throw new ApiError(409, 'A newer version exists.', 'revision_conflict');
          rows.splice(index, 1);
          return { removed: true };
        },
      },
      onrefresh: async () => view.set({ snapshot: snapshotOf(rows, listed) }),
      setNotice: (text: string) => notices.push(text),
      changeDraft: (change: object) => view.set({ draft: (draft = { ...draft, ...change }) }),
      fail: (cause: Error) => failures.push(cause.message),
    },
    {
      kind: 'recordKind = args[0]',
      ask: `((record) => (${await press('removing = revisionOf(record)')})())(args[0])`,
      keep: `(${await press("(removing = '')")})()`,
      confirm: `((record) => (${await press('confirmRemoval(record)')})())(args[0])`,
      asked:
        'records.filter((record) => removing === revisionOf(record)).map((record) => record.id)',
      edit: '(selectedRecord = args[0], recordName = args[0].data.name)',
      form: '[selectedRecord?.id, recordName]',
      choose: '(projectFilter = args[0], membership = args[1])',
      chosen: '[projectFilter, $state.snapshot(membership)]',
      ids: 'records.map((record) => record.id)',
      offered: 'projectOptions?.map((project) => project.id)',
      busy: 'busy',
    },
  );
  await settle();
  return { view, rows, calls, notices, failures, draft: () => draft };
}

test('Remove asks first, and only the confirmation sends the removal', async () => {
  const { view, calls, notices, failures } = await library([row('ink'), row('oil')]);
  view.kind('styles');
  flushSync();
  await settle();
  view.edit(row('ink'));
  view.ask(row('ink'));
  assert.deepEqual([view.asked(), calls], [['ink'], []]);
  view.keep();
  assert.deepEqual([view.asked(), calls], [[], []]);
  view.ask(row('ink'));
  view.confirm(row('ink'));
  assert.equal(view.busy(), true, 'the buttons wait for the answer');
  await settle();
  assert.deepEqual(calls, ['/records/styles/ink@1']);
  assert.deepEqual([view.ids(), view.asked(), view.busy()], [['oil'], [], false]);
  assert.deepEqual(notices, ['styles record removed.']);
  assert.deepEqual(failures, []);
  assert.deepEqual(view.form(), [undefined, ''], 'the form no longer edits the removed record');
});

test('a record that changed since is kept, listed again and has to be asked for again', async () => {
  const { view, rows, calls, failures } = await library([row('ink')]);
  view.ask(row('ink'));
  rows[0] = row('ink', 2);
  view.confirm(row('ink'));
  await settle();
  assert.deepEqual([calls.length, failures], [1, ['A newer version exists.']]);
  assert.deepEqual([view.ids(), view.asked()], [['ink'], []]);
});

test('nothing in the page goes on naming a removed project', async () => {
  const active = await library([row('mine'), row('other')], 'mine');
  active.view.confirm(row('mine'));
  await settle();
  assert.equal(active.draft().project_id, '');
  assert.deepEqual(active.view.chosen(), ['', []]);
  // Another project than the active one: only the choices that name it go.
  const second = await library([row('mine'), row('other')], 'mine');
  second.view.choose('other', ['mine', 'other']);
  second.view.confirm(row('other'));
  await settle();
  assert.equal(second.draft().project_id, 'mine');
  assert.deepEqual(second.view.chosen(), ['', ['mine']]);
});

test('a removed project older than the snapshot lists is no longer offered', async () => {
  const { view } = await library([row('new'), row('old')], '', 1);
  assert.deepEqual(view.offered(), ['new', 'old']);
  view.confirm(row('old'));
  await settle();
  assert.deepEqual([view.ids(), view.offered()], [['new'], ['new']]);
  // The header and Gallery offer projects too. Another page removes one; the snapshot says so.
  const rows = [row('new'), row('old')];
  const client = { request: async () => ({ records: [...rows], next_offset: null }) };
  const select = await componentLogic(
    './components/ProjectSelect.svelte',
    { client, snapshot: snapshotOf(rows, 1), value: '', onchange: () => {} },
    { offered: 'projects.map((project) => project.id)' },
  );
  await settle();
  assert.deepEqual(select.offered(), ['new', 'old']);
  rows.pop();
  select.set({ snapshot: snapshotOf(rows, 1) });
  flushSync();
  await settle();
  assert.deepEqual(select.offered(), ['new']);
});

test('a chosen project that is gone stays on screen, so it can be taken out', async () => {
  const MEMBERSHIP = './components/ProjectMembership.svelte';
  const projects = [row('listed'), row('other')];
  const shown = async (props: object) =>
    [
      ...(
        await renderComponent(MEMBERSHIP, {
          label: 'Projects',
          value: ['listed', 'gone'],
          ...props,
        })
      ).matchAll(/<option value="([^"]*)"( selected="")?>([^<]*)/g),
    ].map(([, id, selected, text]) => [id, !!selected, text]);
  assert.deepEqual(await shown({ projects }), [
    ['gone', true, 'gone · not in catalog'],
    ['listed', true, 'listed'],
    ['other', false, 'other'],
  ]);
  assert.deepEqual(await shown({ projects, value: ['other'] }), [
    ['listed', false, 'listed'],
    ['other', true, 'other'],
  ]);
  // Without the list nothing is known to be gone, and the choice still shows.
  assert.deepEqual(await shown({ projects: null }), [
    ['listed', true, 'listed'],
    ['gone', true, 'gone'],
  ]);
  // One the record came with stays on offer once it is taken out, whatever the list says.
  assert.deepEqual(await shown({ projects: null, held: ['listed', 'gone'], value: ['listed'] }), [
    ['listed', true, 'listed'],
    ['gone', false, 'gone'],
  ]);
  assert.deepEqual(await shown({ projects, held: ['gone'], value: [] }), [
    ['gone', false, 'gone · not in catalog'],
    ['listed', false, 'listed'],
    ['other', false, 'other'],
  ]);
  // Both places that change a membership use it.
  for (const view of ['./components/ArtifactProjects.svelte', './views/WorkspaceRecords.svelte'])
    assert.match(await readFile(new URL(view, import.meta.url), 'utf8'), /<ProjectMembership\s[^>]*\bheld\b/);
});

test('only a project list that was read says that a chosen project is gone', async () => {
  let answer: (rows: StoredRecord[]) => void, refuse: (cause: Error) => void;
  const client = {
    request: () =>
      new Promise((resolve, reject) => {
        answer = (rows) => resolve({ records: rows, next_offset: null });
        refuse = reject;
      }),
  };
  const props = { client, snapshot: snapshotOf([row('mine')], 1), fail: () => {} };
  const select = await componentLogic(
    './components/ProjectSelect.svelte',
    { ...props, value: 'mine' },
    { shown: 'unlisted' },
  );
  assert.equal(select.shown(), 'mine · loading');
  refuse!(new Error('no answer'));
  await settle();
  assert.equal(select.shown(), 'mine · catalog unavailable');
  select.set({ snapshot: snapshotOf([row('mine', 2)], 1) });
  flushSync();
  answer!([row('mine', 2)]);
  await settle();
  assert.equal(select.shown(), '');
  select.set({ value: 'gone' });
  assert.equal(select.shown(), 'gone · not in catalog');
  // Library's membership list counts as unread until then, and its filter is that select.
  const failing = { request: () => Promise.reject(new Error('no answer')) };
  const view = await componentLogic(
    LIBRARY,
    { ...props, client: failing, draft: { ...emptyDraft(), project_id: 'mine' } },
    { offered: 'projectOptions' },
  );
  assert.equal(view.offered(), null);
  await settle();
  assert.equal(view.offered(), null);
  const source = await readFile(new URL(LIBRARY, import.meta.url), 'utf8');
  assert.match(source, /<ProjectSelect\s[^>]*?label="Project filter"[^>]*?value=\{projectFilter\}/);
});

test('an import review says how many older entries it pushes out', async () => {
  const TRANSFER = './components/LibraryTransfer.svelte';
  globalThis.sessionStorage = { getItem: () => null } as unknown as Storage;
  const view = await componentLogic(TRANSFER, { client: {} }, { leaving: 'leaving(args[0])' });
  assert.equal(view.leaving({ dropped: { library_references: 100, library_metadata: 2 } }), 102);
  // A plan an older page saved has no such field.
  assert.equal(view.leaving({}), 0);
  const source = await readFile(new URL(TRANSFER, import.meta.url), 'utf8');
  const [, text] = source.match(
    /\{#if leaving\(plan\)\}<p class="warning" role="note">(.*?)<\/p>/s,
  )!;
  assert.match(
    text.replace(/\s+/g, ' '),
    /This import takes the place of the \{leaving\(plan\)\} oldest\. Saved records and outputs stay\./,
  );
});
