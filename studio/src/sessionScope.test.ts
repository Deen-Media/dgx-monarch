import test from 'node:test';
import assert from 'node:assert/strict';
import type { Artifact } from './contracts.ts';
import { leaveSession, onLeave } from './sessionScope.ts';
import { videoPoster } from './videoPoster.ts';
// The harness compiles the rune modules.
import './renderHarness.js';

const store = new Map<string, string>();
globalThis.sessionStorage = {
  getItem: (key: string) => store.get(key) ?? null,
  setItem: (key: string, value: string) => void store.set(key, value),
  removeItem: (key: string) => void store.delete(key),
} as Storage;
globalThis.document = { hidden: false } as Document;
const { Connection } = await import('./connection.svelte.ts');
const { JobTracker } = await import('./jobTracker.svelte.ts');
const { assetEditor } = await import('./assetEditorState.svelte.ts');

const output = (id: string) =>
  ({ id, job_id: 'job-1', kind: 'image', filename: `${id}.png`, created_at: 5 }) as Artifact;
const clip = new Blob(['video'], { type: 'video/mp4' });
const drawn = async () => ({ poster: clip, duration: 3, problem: '' as const, lasting: true });

test('Disconnect lets go of the viewer choice, the upload receipt and the drawn posters', async () => {
  const connection = new Connection();
  const tracker = new JobTracker(connection, { pending: null, createdKey: '' } as never);
  tracker.own('job-1');
  tracker.selected = output('a');
  tracker.comparison = output('b');
  assetEditor.receipt = { id: 'asset-1', binding_value: 'input.png', width: 8, height: 8 };
  assetEditor.name = 'kept.png';
  const asked: string[] = [];
  const client = {
    media: async (id: string) => {
      asked.push(id);
      return clip;
    },
  };
  const signal = new AbortController().signal;
  await videoPoster(client, 'scope-1', 'd', signal, drawn);
  await videoPoster(client, 'scope-1', 'd', signal, drawn);
  assert.deepEqual(asked, ['scope-1'], 'the poster is kept while the session lasts');

  connection.disconnect();

  assert.equal(tracker.selected, null);
  assert.equal(tracker.comparison, null);
  assert.equal(tracker.shown, null);
  assert.equal(tracker.follow.id, null);
  assert.equal(tracker.follow.picked, false);
  assert.equal(tracker.job, undefined);
  assert.equal(assetEditor.receipt, null);
  assert.equal(
    assetEditor.name,
    'kept.png',
    'the image the user chose is their own work and stays',
  );
  await videoPoster(client, 'scope-1', 'd', signal, drawn);
  assert.deepEqual(asked, ['scope-1', 'scope-1'], 'the next session draws its own poster');
});

// Fake tokens of the companion's shape: 43 characters of [A-Za-z0-9_-].
const HELD = 'fakeHeldToken_0123456789-abcdefghijklmnopqr';
const NEXT = 'fakeNextToken_0123456789-abcdefghijklmnopqr';
const WRONG = 'fakeWrongToken_0123456789-abcdefghijklmnopq';

/** A companion that accepts one token at a time and can restart under another instance id. */
async function withCompanion(
  body: (companion: { token: string; instance: string }) => Promise<void>,
) {
  const companion = { token: HELD, instance: 'first' };
  const original = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const url = String(input);
    const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status });
    if (new Headers(init?.headers).get('Authorization') !== `Bearer ${companion.token}`)
      return json({ error: { code: 'authentication', message: 'Enter the owner token.' } }, 401);
    if (url.endsWith('/capabilities')) return json({ schema_version: '1.0' });
    if (url.endsWith('/workflows')) return json({ workflows: [] });
    if (url.endsWith('/catalog')) return json({ loras: [] });
    if (url.includes('/events')) return json({ events: [], cursor: 0 });
    return json({
      instance_id: companion.instance,
      server_time: 10,
      jobs: [],
      artifacts: [],
      operations: [],
      records: {},
      telemetry: {},
      driver: { state: 'connected' },
    });
  };
  try {
    await body(companion);
  } finally {
    globalThis.fetch = original;
  }
}
/** A connected page that follows a job, shows a result and holds an upload receipt. */
async function held() {
  store.clear();
  const connection = new Connection();
  connection.token = HELD;
  await connection.connect();
  const tracker = new JobTracker(connection, { pending: null, createdKey: '' } as never);
  tracker.own('job-1');
  tracker.selected = output('a');
  assetEditor.receipt = { id: 'asset-1', binding_value: 'input.png', width: 8, height: 8 };
  const poll = () => (connection as unknown as { poll(): Promise<void> }).poll();
  const kept = () =>
    tracker.follow.id === 'job-1' && tracker.selected?.id === 'a' && !!assetEditor.receipt;
  const gone = () => tracker.follow.id === null && !tracker.selected && !assetEditor.receipt;
  return { connection, poll, kept, gone };
}

test('another token accepted after the held one was refused lets go as Disconnect does', async () => {
  await withCompanion(async (companion) => {
    const { connection, poll, kept, gone } = await held();
    try {
      // The companion restarted with another owner token: the poll's 401 shows the token form.
      [companion.token, companion.instance] = [NEXT, 'second'];
      await poll();
      assert.equal(connection.connected, false);
      assert.ok(kept(), 'the refusal alone lets go of nothing');
      // A token the companion refuses changes nothing either.
      connection.token = WRONG;
      await assert.rejects(connection.connect());
      assert.ok(kept(), 'a refused token lets go of nothing');
      connection.token = NEXT;
      await connection.connect();
      assert.equal(connection.connected, true);
      assert.ok(gone(), 'the accepted new token ends the old session');
      // The new session holds its own state through its own reconnects.
      assetEditor.receipt = { id: 'asset-2', binding_value: 'next.png', width: 8, height: 8 };
      await connection.connect();
      assert.equal(assetEditor.receipt?.id, 'asset-2');
    } finally {
      connection.stop();
      assetEditor.receipt = null;
    }
  });
});

test('a held token that still passes keeps everything through a reconnect and a refusal', async () => {
  await withCompanion(async (companion) => {
    const { connection, poll, kept } = await held();
    try {
      // A synthetic instance change isolates token checks. A real restart issues a new token.
      companion.instance = 'second';
      await poll();
      assert.equal(connection.connected, true);
      assert.ok(kept(), 'a valid held token keeps the followed job');
      // Reconnect with the held token.
      await connection.connect();
      assert.ok(kept(), 'Reconnect keeps everything');
      // The held token is refused once and then passes again: the same session.
      companion.token = NEXT;
      await poll();
      assert.equal(connection.connected, false);
      companion.token = HELD;
      await connection.connect();
      assert.equal(connection.connected, true);
      assert.ok(kept(), 'the held token passing again keeps everything');
    } finally {
      connection.stop();
      assetEditor.receipt = null;
    }
  });
});

test('one holder that throws does not keep the others, and a removed holder is not called', () => {
  const calls: string[] = [];
  onLeave(() => {
    throw new Error('this holder failed');
  });
  onLeave(() => calls.push('second'));
  const remove = onLeave(() => calls.push('removed'));
  remove();
  leaveSession();
  assert.deepEqual(calls, ['second']);
});

test('a tile that is gone before its turn, or as it gets it, downloads nothing', async () => {
  // A companion that answers each download only when the test says so.
  const asked: string[] = [],
    answers: (() => void)[] = [];
  const client = {
    media: (id: string) =>
      new Promise<Blob>((resolve) => {
        asked.push(id);
        answers.push(() => resolve(clip));
      }),
  };
  const turn = () => new Promise((resolve) => setImmediate(resolve));
  // Aborted before the call: it never takes a place and never asks.
  const gone = new AbortController();
  gone.abort(new Error('tile left'));
  await assert.rejects(videoPoster(client, 'gone-1', undefined, gone.signal, drawn), /tile left/);
  // Aborted in the same turn as the call, after it took a free place.
  const leaving = new AbortController();
  const poster = videoPoster(client, 'gone-2', undefined, leaving.signal, drawn);
  leaving.abort(new Error('tile left'));
  await assert.rejects(poster, /tile left/);
  assert.deepEqual(asked, []);
  // Both places are free again: two more videos start at once.
  const live = new AbortController().signal;
  const busy = ['gone-3', 'gone-4'].map((id) => videoPoster(client, id, undefined, live, drawn));
  await turn();
  assert.deepEqual(asked, ['gone-3', 'gone-4']);
  // A tile already gone while every place is taken is turned away at once, not queued.
  let settled = '';
  const late = videoPoster(client, 'gone-5', undefined, gone.signal, drawn).then(
    () => (settled = 'drawn'),
    () => (settled = 'left'),
  );
  await turn();
  assert.equal(settled, 'left', 'it does not wait for a place it will never use');
  answers.forEach((answer) => answer());
  for (const result of await Promise.all(busy)) assert.equal(result.problem, '');
  await late;
  assert.deepEqual(asked, ['gone-3', 'gone-4']);
});
