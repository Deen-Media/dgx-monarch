import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { componentLogic, flushSync } from './componentLogic.js';
import type { StoredRecord } from './contracts.ts';
import { emptyDraft } from './model.ts';
import { queueFocus } from './queueFocus.ts';
import { componentFunctions } from './renderHarness.js';

// Each view below starts a request that a newer one can overtake. The older reply, or the older
// failure, must change nothing once the newer request has been made.
const deferred = <T>() => {
  let resolve!: (value: T) => void, reject!: (cause: unknown) => void;
  const promise = new Promise<T>((yes, no) => ((resolve = yes), (reject = no)));
  return { promise, resolve, reject };
};
const settle = () => new Promise((resolve) => setImmediate(resolve));

const projectsCode = await componentFunctions('./views/WorkspaceRecords.svelte', ['loadProjects']);
function projects() {
  const replies: ReturnType<typeof deferred<unknown[]>>[] = [];
  const view = new Function(
    'replies',
    'deferred',
    `'use strict';
    let projectOptions = [{ id: 'shown' }], projectTicket = 0;
    const failures = [], client = {};
    const fail = (cause) => failures.push(cause.message);
    const loadRecordCatalog = (_client, kind) => {
      const reply = deferred();
      replies.push(reply);
      return reply.promise;
    };
    ${projectsCode}
    return { loadProjects, state: () => ({ projectOptions, failures }) };`,
  )(replies, deferred);
  return { view, replies };
}

test('an older project list, or its failure, never replaces the newer one', async () => {
  const late = projects();
  const first = late.view.loadProjects(),
    second = late.view.loadProjects();
  late.replies[1].resolve([{ id: 'new' }]);
  await second;
  late.replies[0].resolve([{ id: 'old' }]);
  await first;
  assert.deepEqual(late.view.state().projectOptions, [{ id: 'new' }]);

  const failed = projects();
  const older = failed.view.loadProjects(),
    newer = failed.view.loadProjects();
  failed.replies[1].resolve([{ id: 'new' }]);
  await newer;
  failed.replies[0].reject(new Error('the older read failed'));
  await older;
  assert.deepEqual(failed.view.state(), { projectOptions: [{ id: 'new' }], failures: [] });

  // The newest read's own failure is still reported, and leaves the list unread.
  const current = projects();
  const only = current.view.loadProjects();
  current.replies[0].reject(new Error('the catalog is unavailable'));
  await only;
  assert.deepEqual(current.view.state(), {
    projectOptions: null,
    failures: ['the catalog is unavailable'],
  });
  const source = readFileSync(new URL('./views/WorkspaceRecords.svelte', import.meta.url), 'utf8');
  assert.match(source, /\$effect\(\(\) => \{\n\s+projectRevision;\n\s+void loadProjects\(\);/);
});

const queueCode = await componentFunctions('./views/Queue.svelte', ['load', 'reveal']);
function queue() {
  const replies: ReturnType<typeof deferred<unknown>>[] = [],
    summaries: ReturnType<typeof deferred<unknown>>[] = [];
  const view = new Function(
    'replies',
    'summaries',
    'deferred',
    `'use strict';
    const failures = [];
    let focus = null, pinned = null, selectedJob = null, revision = 0, history = [], revealing = 0,
      cursor = null, loading = false, unread = false, query = '', status = '', page = 0;
    const active = [], terminal = [], jobs = [];
    const keptPage = (value) => value, focusPlace = () => null, queueRowId = (id) => id;
    const fail = (cause) => failures.push(cause.message);
    const tick = async () => {};
    const document = { getElementById: () => null };
    const jobSummary = () => { const reply = deferred(); summaries.push(reply); return reply.promise; };
    const client = { request: () => { const reply = deferred(); replies.push(reply); return reply.promise; } };
    ${queueCode}
    return { load, reveal, state: () => ({ history, failures, loading, unread, pinned, selectedJob, cursor }) };`,
  )(replies, summaries, deferred);
  return { view, replies, summaries };
}

test('a history search that was overtaken reports no failure of its own', async () => {
  const { view, replies } = queue();
  const first = view.load(true),
    second = view.load(true);
  replies[1].resolve({ items: [{ id: 'new' }], next_cursor: 'next' });
  await second;
  replies[0].reject(new Error('the older search failed'));
  await first;
  assert.deepEqual(view.state().failures, []);
  assert.equal(view.state().cursor, 'next');
  assert.equal(view.state().unread, false);
  assert.deepEqual(view.state().history, [{ id: 'new' }]);
  // The search on screen still reports its failure.
  const third = view.load(true);
  replies[2].reject(new Error('the companion is unavailable'));
  await third;
  assert.deepEqual(view.state().failures, ['the companion is unavailable']);
  assert.equal(view.state().loading, false);
  assert.equal(view.state().unread, true);
  assert.equal(view.state().cursor, null, 'Load more history adds no page to the older rows');
  // Trying again takes the line away until that read fails too.
  const fourth = view.load(true);
  assert.equal(view.state().unread, false);
  replies[3].resolve({ items: [{ id: 'read' }], next_cursor: null });
  await fourth;
  assert.deepEqual([view.state().unread, view.state().history], [false, [{ id: 'read' }]]);
});

test('of two row requests the later one decides the open row, whichever answers last', async () => {
  const { view, summaries } = queue();
  const first = view.reveal('job-a'),
    second = view.reveal('job-b');
  await settle();
  summaries[1].resolve({ id: 'job-b' });
  await second;
  summaries[0].resolve({ id: 'job-a' });
  await first;
  assert.deepEqual(view.state().selectedJob, { id: 'job-b' });
  assert.deepEqual(view.state().pinned, { id: 'job-b' });
  const third = view.reveal('job-c'),
    fourth = view.reveal('job-d');
  await settle();
  summaries[3].resolve({ id: 'job-d' });
  await fourth;
  summaries[2].reject(new Error('job-c could not be read'));
  await third;
  assert.deepEqual(view.state().failures, []);
  assert.deepEqual(view.state().selectedJob, { id: 'job-d' });
});

const replaceCode = await componentFunctions('./components/AssetEditor.svelte', ['replace']);
test('an older image that fails to decode writes no error over the newer image', async () => {
  const decodes: ReturnType<typeof deferred<void>>[] = [];
  const view = new Function(
    'decodes',
    'deferred',
    `'use strict';
    const limit = 2 * 1024 * 1024, revoked = [], used = [];
    const editor = { error: '', generation: 0, useSource: (url) => used.push(url) };
    const URL = { createObjectURL: (file) => 'blob:' + file.name, revokeObjectURL: (url) => revoked.push(url) };
    const wipe = () => {};
    class Image {
      naturalWidth = 8; naturalHeight = 8;
      decode() { const reply = deferred(); decodes.push(reply); return reply.promise; }
    }
    ${replaceCode}
    return { replace, state: () => ({ error: editor.error, revoked, used }) };`,
  )(decodes, deferred);
  const file = (name: string) => ({ name, size: 10, type: 'image/png' });
  const first = view.replace(file('broken.png')),
    second = view.replace(file('good.png'));
  decodes[1].resolve();
  await second;
  decodes[0].reject(new Error('The source image cannot be decoded.'));
  await first;
  assert.deepEqual(view.state(), {
    error: '',
    revoked: ['blob:broken.png'],
    used: ['blob:good.png'],
  });
  // The image on screen still reports its own failure.
  const third = view.replace(file('bad.png'));
  decodes[2].reject(new Error('The source image cannot be decoded.'));
  await third;
  assert.equal(view.state().error, 'Error: The source image cannot be decoded.');
});

test('Gallery reads its list again when the connection hands it a new client', () => {
  const source = readFileSync(new URL('./views/Gallery.svelte', import.meta.url), 'utf8');
  // An effect runs again only for what its body reads; the list request goes through `client`.
  const effect =
    /\$effect\(\(\) => \{\n\s+const parameters = query,\n\s+api = client;\n\s+const timer = setTimeout\(\(\) => void loadPage\(parameters, true, api\), 200\);/;
  assert.match(source, effect);
});

/** A view on Svelte's runtime whose requests stay open; `told` holds what it reports to the app. */
async function openView(path: string, props: object, expose: Record<string, string>) {
  const calls: (ReturnType<typeof deferred<unknown>> & { path: string; method: string })[] = [],
    told: string[] = [];
  const client = {
    request: (path: string, _body?: unknown, method = 'GET') => {
      const reply = deferred<unknown>();
      calls.push({ path, method, ...reply });
      return reply.promise;
    },
  };
  const view = await componentLogic(
    path,
    {
      client,
      connection: { client, snapshot: { jobs: [] }, capabilities: {} },
      fail: (cause: Error) => told.push(cause.message),
      setNotice: (text: string) => told.push(text),
      ...props,
    },
    expose,
  );
  return { view, calls, told };
}
const openQueue = () =>
  openView(
    './views/Queue.svelte',
    {},
    { load: 'load(true)', reload: 'load(true, true)', rows: 'shown.length' },
  );
const openLibrary = () =>
  openView(
    './views/WorkspaceRecords.svelte',
    {
      snapshot: { records: {} },
      draft: emptyDraft(),
      selected: null,
      activeJobs: [],
      layout: {},
      onrefresh: async () => {},
    },
    { save: "((recordName = 'Ink'), createRecord())", remove: 'confirmRemoval(args[0])' },
  );

test('a history read that fails after Queue was left tells the next view nothing', async () => {
  const { view, calls, told } = await openQueue();
  const reading = view.load();
  view.stop();
  calls[0].reject(new Error('the history could not be read'));
  await reading;
  assert.deepEqual(told, []);
});

test('a history that arrives after Queue was left is dropped', async (t) => {
  // Svelte warns when the rows of a closed view are worked out again.
  const warned = t.mock.method(console, 'warn', () => {});
  const { view, calls } = await openQueue();
  assert.equal(view.rows(), 0);
  const reading = view.reload();
  view.stop();
  calls[0].resolve({ items: [{ id: 'job-a', state: 'failed' }], next_cursor: null });
  await reading;
  assert.deepEqual(
    warned.mock.calls.map((call) => call.arguments),
    [],
  );
});

test('the row Queue was asked to open is neither read nor reported once Queue was left', async () => {
  queueFocus.request('job-a');
  const early = await openQueue();
  const history = early.view.load();
  early.view.stop();
  early.calls[0].resolve({ items: [], next_cursor: null });
  await history;
  assert.equal(early.calls.length, 1, 'no read of the row starts after Queue was left');

  queueFocus.request('job-a');
  const late = await openQueue();
  const listed = late.view.load();
  late.calls[0].resolve({ items: [], next_cursor: null });
  await listed;
  assert.match(late.calls[1].path, /job_id=job-a/);
  late.view.stop();
  late.calls[1].reject(new Error('the row could not be read'));
  await settle();
  assert.deepEqual(late.told, []);
});

test('a record list that fails after Library was left tells the next view nothing', async () => {
  const { view, calls, told } = await openLibrary();
  // The project choices and the records of the kind on screen.
  assert.equal(calls.length, 2);
  view.stop();
  for (const call of calls) call.reject(new Error('the records could not be read'));
  await settle();
  assert.deepEqual(told, []);
});

test('a save or a removal still reports its outcome after Library was left', async () => {
  const record = { id: 'ink', revision: 1, data: { name: 'Ink' } } as unknown as StoredRecord;
  for (const [action, method, done] of [
    ['save', 'PUT', 'projects record saved.'],
    ['remove', 'DELETE', 'projects record removed.'],
  ] as const) {
    for (const refused of [false, true]) {
      const { view, calls, told } = await openLibrary();
      for (const call of calls) call.resolve({ records: [], next_offset: null });
      await settle();
      const writing = view[action](record);
      flushSync();
      const write = calls.at(-1)!;
      assert.equal(write.method, method);
      view.stop();
      if (refused) write.reject(new Error('the companion refused it'));
      else write.resolve(record);
      await settle();
      const asked = calls.slice(calls.indexOf(write) + 1);
      for (const call of asked) call.reject(new Error('the records could not be read'));
      await writing;
      assert.deepEqual(told, [refused ? 'the companion refused it' : done], action);
      assert.deepEqual(asked, [], 'the closed view reads no list again');
    }
  }
});

// These two saves show their failure in the component, which nobody sees once it was closed.
const savers = {
  'project membership of an output': [
    './components/ArtifactProjects.svelte',
    { artifact: { id: 'out', project_ids: ['ink'] }, onsave: () => {} },
    { save: 'save()', error: 'error' },
  ],
  'grid in the project library': [
    './components/ExperimentLibrary.svelte',
    { projectId: '', gridId: 'grid-1', onload: async () => {}, onresume: async () => {} },
    { save: "((name = 'Ink'), run(save))", error: 'error' },
  ],
} as const;
for (const [what, [path, props, expose]] of Object.entries(savers))
  test(`a failed save of the ${what} reaches the user after its view was left`, async () => {
    for (const left of [false, true]) {
      const { view, calls, told } = await openView(path, props, expose);
      calls[0].resolve({ records: [], next_offset: null });
      await settle();
      const saving = view.save();
      const write = calls.at(-1)!;
      assert.equal(write.method, 'PUT');
      if (left) view.stop();
      write.reject(new Error('the companion refused it'));
      await saving;
      // On show, the component says it at the control; the banner of the page would say it twice.
      if (!left) assert.match(view.error(), /the companion refused it/);
      assert.deepEqual(told, left ? ['the companion refused it'] : []);
      if (!left) view.stop();
    }
  });
