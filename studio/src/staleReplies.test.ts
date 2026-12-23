import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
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
      cursor = null, loading = false, query = '', status = '', page = 0;
    const active = [], terminal = [], jobs = [];
    const keptPage = (value) => value, focusPlace = () => null, queueRowId = (id) => id;
    const fail = (cause) => failures.push(cause.message);
    const tick = async () => {};
    const document = { getElementById: () => null };
    const jobSummary = () => { const reply = deferred(); summaries.push(reply); return reply.promise; };
    const client = { request: () => { const reply = deferred(); replies.push(reply); return reply.promise; } };
    ${queueCode}
    return { load, reveal, state: () => ({ history, failures, loading, pinned, selectedJob }) };`,
  )(replies, summaries, deferred);
  return { view, replies, summaries };
}

test('a history search that was overtaken reports no failure of its own', async () => {
  const { view, replies } = queue();
  const first = view.load(true),
    second = view.load(true);
  replies[1].resolve({ items: [{ id: 'new' }], next_cursor: null });
  await second;
  replies[0].reject(new Error('the older search failed'));
  await first;
  assert.deepEqual(view.state().failures, []);
  assert.deepEqual(view.state().history, [{ id: 'new' }]);
  // The search on screen still reports its failure.
  const third = view.load(true);
  replies[2].reject(new Error('the companion is unavailable'));
  await third;
  assert.deepEqual(view.state().failures, ['the companion is unavailable']);
  assert.equal(view.state().loading, false);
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
