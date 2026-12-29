import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError, StudioClient } from './api.ts';
import type { RecordData, StoredRecord } from './contracts.ts';
import {
  persistRecord,
  putRecord,
  RECORD_SAVED_EARLIER,
  RecordSession,
  removeRecord,
} from './recordPersistence.ts';
import { componentFunctions } from './renderHarness.js';

/** A companion that commits a PUT and can lose the reply, as a client timeout does. */
function companion() {
  const rows = new Map<string, StoredRecord>();
  let loseReply = false;
  const client = {
    async request(path: string, body?: { revision: number; data: RecordData }, method?: string) {
      if (method === 'PUT') {
        const id = decodeURIComponent(path.split('/').at(-1)!);
        const old = rows.get(id);
        if ((old?.revision ?? 0) !== body!.revision)
          throw new ApiError(
            409,
            'A newer version exists; reload before saving.',
            'revision_conflict',
          );
        const value = {
          id,
          revision: body!.revision + 1,
          data: { ...body!.data, grid_snapshot: { cells: [] } },
        };
        rows.set(id, value);
        if (loseReply) {
          loseReply = false;
          throw new Error('The operation was aborted.');
        }
        return value;
      }
      return { records: [...rows.values()].reverse(), next_offset: null };
    },
  } as unknown as StudioClient;
  return {
    rows,
    client,
    loseNextReply: () => {
      loseReply = true;
    },
  };
}

test('a retry after a lost reply reads the committed record back instead of duplicating it', async () => {
  const server = companion();
  const session = new RecordSession();
  const data = { name: 'Alpha', grid_id: 'grid-1', project_ids: ['p'] };
  server.loseNextReply();
  await assert.rejects(
    putRecord(server.client, 'experiments', data, session.id('grid-1')),
    /aborted/,
  );
  const notices: string[] = [];
  const saved = await persistRecord(
    server.client,
    async () => {},
    (text) => notices.push(text),
    'experiments',
    data,
    session.id('grid-1'),
  );
  assert.equal(server.rows.size, 1);
  assert.equal(saved.data.name, 'Alpha');
  assert.deepEqual(notices, ['experiments record was already saved by an earlier attempt.']);
});

test('a refresh failure after a committed save is a notice, not a failed save', async () => {
  const server = companion();
  const notices: string[] = [];
  const saved = await persistRecord(
    server.client,
    async () => {
      throw new Error('This catalog exceeds the 8 MiB browser limit.');
    },
    (text) => notices.push(text),
    'presets',
    { name: 'kept' },
    'kept-id',
  );
  assert.equal(saved.id, 'kept-id');
  assert.match(notices[0], /^presets record saved\. The view did not refresh: .*8 MiB/);
});

test('a kept identity saved with other content, or any other refusal, is not treated as saved', async () => {
  const server = companion();
  const session = new RecordSession();
  const id = session.id('presets');
  server.loseNextReply();
  await assert.rejects(putRecord(server.client, 'presets', { name: 'first' }, id));
  await assert.rejects(
    putRecord(server.client, 'presets', { name: 'renamed' }, session.id('presets')),
    (cause: unknown) => {
      session.failed(cause);
      return cause instanceof ApiError && cause.code === RECORD_SAVED_EARLIER;
    },
  );
  assert.notEqual(session.id('presets'), id, 'the used identity starts a new form session');
  const limited = {
    request: async () => {
      throw new ApiError(409, 'The library holds 2000 presets records.', 'record_limit');
    },
  } as unknown as StudioClient;
  await assert.rejects(putRecord(limited, 'presets', { name: 'x' }, 'new'), /holds 2000/);
  const edited = companion();
  edited.rows.set('r', { id: 'r', revision: 2, data: { name: 'theirs' } });
  await assert.rejects(
    putRecord(edited.client, 'presets', { name: 'theirs' }, 'r', 1),
    /newer version/,
  );
});

test('a form session keeps its identity until a confirmed save', () => {
  let minted = 0;
  const session = new RecordSession(() => `id-${++minted}`);
  assert.equal(session.id('grid-a'), 'id-1');
  session.failed(new Error('timeout'));
  assert.equal(session.id('grid-a'), 'id-1', 'an unknown outcome keeps the identity');
  assert.equal(session.id('grid-b'), 'id-2', 'naming another grid starts a new session');
  session.settle();
  assert.equal(session.id('grid-b'), 'id-3');
});

// Run the shipped ExperimentLibrary save handler against the companion fake.
const saveCode = await componentFunctions('./components/ExperimentLibrary.svelte', ['save']);
const libraryHarness = new Function(
  'client',
  'putRecord',
  'RecordSession',
  `'use strict';
  let departed = false, gridId = 'grid-1', name = 'Alpha', projectId = 'p', selected = '', notice = '', refreshed = 0;
  const session = new RecordSession();
  async function refresh() { refreshed++; }
  ${saveCode}
  return { save, state: () => ({ name, selected, notice, refreshed }), rename: (value) => { name = value; } };`,
);

test('ExperimentLibrary keeps one record identity across a retried save', async () => {
  const server = companion();
  const library = libraryHarness(server.client, putRecord, RecordSession);
  server.loseNextReply();
  await assert.rejects(library.save(), /aborted/);
  assert.equal(library.state().name, 'Alpha', 'an unknown outcome keeps the form');
  await library.save();
  assert.equal(server.rows.size, 1);
  assert.equal(library.state().selected, [...server.rows.keys()][0]);
  assert.match(library.state().notice, /already saved this grid/);
  library.rename('Beta');
  await library.save();
  assert.equal(server.rows.size, 2, 'a confirmed save starts a new form session');
});

test('putRecord sends and reconciles 9007199254740993 exactly and distinguishes it from 9007199254740992', async () => {
  const realFetch = globalThis.fetch;
  const sentBodies: string[] = [];
  let storedJson = '';
  let conflictNext = false;
  globalThis.fetch = async (input, init) => {
    const url = String(input);
    if (init?.method === 'PUT') {
      sentBodies.push(String(init.body));
      if (conflictNext) {
        return new Response(
          '{"error":{"code":"revision_conflict","message":"A newer version exists."}}',
          { status: 409 },
        );
      }
      storedJson = `{"id":"wf-big","revision":1,"data":${JSON.stringify(JSON.parse(String(init.body)).data)}}`;
      // Preserve exact numeric digits in companion reply without JS double rounding.
      const dataPart = String(init.body)
        .replace(/^\{"revision":\d+,"data":/, '')
        .replace(/\}$/, '');
      storedJson = `{"id":"wf-big","revision":1,"data":${dataPart}}`;
      return new Response(storedJson, { status: 200 });
    }
    return new Response(`{"records":[${storedJson}],"next_offset":null}`, { status: 200 });
  };
  try {
    const client = new StudioClient('tok');
    const data: RecordData = {
      name: 'Exact',
      workflow: { '1': { class_type: 'KSampler', inputs: { seed: 9007199254740993n } } },
    };
    const first = await putRecord(client, 'workflows', data, 'wf-big', 0);
    assert.match(sentBodies[0], /"seed":9007199254740993\b/);
    assert.equal(
      (first.record.data.workflow as Record<string, { inputs: { seed: unknown } }>)['1'].inputs
        .seed,
      9007199254740993n,
    );
    // Retrying the exact same BigInt content after a lost reply reconciles cleanly.
    conflictNext = true;
    const replayed = await putRecord(client, 'workflows', data, 'wf-big', 0);
    assert.equal(replayed.replayed, true);
    assert.equal(
      (replayed.record.data.workflow as Record<string, { inputs: { seed: unknown } }>)['1'].inputs
        .seed,
      9007199254740993n,
    );
    // A differing neighbor seed (9007199254740992 vs 9007199254740993) is refused as saved earlier.
    await assert.rejects(
      putRecord(
        client,
        'workflows',
        {
          name: 'Exact',
          workflow: { '1': { class_type: 'KSampler', inputs: { seed: 9007199254740992n } } },
        },
        'wf-big',
        0,
      ),
      (cause: unknown) => cause instanceof ApiError && cause.code === RECORD_SAVED_EARLIER,
    );
  } finally {
    globalThis.fetch = realFetch;
  }
});

test('a removal names the revision on screen, and one that already happened counts as done', async (t) => {
  const sent: unknown[][] = [];
  const answers = [
    new Response('{"id":"a b","revision":3,"removed":true}'),
    // The reply to the first try was lost: the record is gone when the button is pressed again.
    new Response('{"error":{"code":"not_found","message":"Record not found."}}', { status: 404 }),
  ];
  t.mock.method(globalThis, 'fetch', async (input: string, options: RequestInit) => {
    sent.push([input, options.method, options.body]);
    return answers.shift()!;
  });
  const record: StoredRecord = { id: 'a b', revision: 3, data: { name: 'Ink' } };
  const notices: string[] = [];
  let refreshed = 0;
  const remove = (refresh: () => Promise<void>) =>
    removeRecord(
      new StudioClient('token'),
      refresh,
      (text) => notices.push(text),
      'styles',
      record,
    );
  await remove(async () => void refreshed++);
  await remove(async () => {
    throw new Error('This catalog exceeds the 8 MiB browser limit.');
  });
  const request = ['/api/v1/records/styles/a%20b', 'DELETE', '{"revision":3}'];
  assert.deepEqual(sent, [request, request]);
  assert.equal(refreshed, 1);
  assert.equal(notices[0], 'styles record removed.');
  assert.match(notices[1], /^styles record removed\. The view did not refresh: .*8 MiB/);
});

test('a refused removal is a failure and refreshes nothing', async () => {
  for (const code of ['revision_conflict', 'project_in_use']) {
    const client = {
      request: async () => {
        throw new ApiError(409, 'refused', code);
      },
    } as unknown as StudioClient;
    const untouched = () => assert.fail('a refused removal changes nothing');
    await assert.rejects(
      removeRecord(client, untouched, untouched, 'projects', { id: 'p', revision: 1, data: {} }),
      (cause: unknown) => cause instanceof ApiError && cause.code === code,
    );
  }
});
