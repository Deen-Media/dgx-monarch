import test from 'node:test';
import assert from 'node:assert/strict';
import { parseExactJSON, readExactJSON } from './exactJson.ts';
import {
  REFUSAL_BYTES,
  StudioClient,
  ApiError,
  checkImportFile,
  checkRequestBody,
  requestLimit,
  statusMessage,
  DEFAULT_REQUEST_BYTES,
} from './api.ts';
const realFetch = globalThis.fetch;
test('requests bind auth and schema version to same-origin API', async () => {
  globalThis.fetch = async (input, options) => {
    assert.equal(input, '/api/v1/jobs');
    assert.equal(options?.method, 'POST');
    assert.deepEqual(options?.headers, {
      Authorization: 'Bearer test-token',
      'X-DGXM-Schema': '1.0',
      'Content-Type': 'application/json',
    });
    assert.equal(options?.body, '{"preview_id":"preview","idempotency_key":"retained"}');
    return new Response('{"id":"job"}', { status: 202 });
  };
  try {
    assert.deepEqual(
      await new StudioClient('test-token').request('/jobs', {
        preview_id: 'preview',
        idempotency_key: 'retained',
      }),
      { id: 'job' },
    );
  } finally {
    globalThis.fetch = realFetch;
  }
});
test('a request reads its response with the parser it names, plain JSON by default', async () => {
  const body = '{"seed":18446744073709551615}';
  const sent: RequestInit[] = [];
  globalThis.fetch = async (_input, options) => (sent.push(options ?? {}), new Response(body));
  try {
    const client = new StudioClient('test-token');
    assert.deepEqual(await client.request('/jobs/j'), { seed: 18446744073709552000 });
    assert.deepEqual(await client.request('/jobs/j', undefined, 'GET', parseExactJSON), {
      seed: 18446744073709551615n,
    });
    // The same request either way: the token, the schema header, the timeout signal, no cache.
    const [plain, exact] = sent.map(({ signal, ...rest }) => [signal instanceof AbortSignal, rest]);
    assert.deepEqual(exact, plain);
    assert.deepEqual(plain, [
      true,
      {
        method: 'GET',
        headers: { Authorization: 'Bearer test-token', 'X-DGXM-Schema': '1.0' },
        body: undefined,
        credentials: 'same-origin',
        cache: 'no-store',
      },
    ]);
    globalThis.fetch = async () => new Response('Bad gateway', { status: 502 });
    await assert.rejects(
      client.request('/jobs/j', undefined, 'GET', parseExactJSON),
      (e: unknown) => e instanceof ApiError && e.status === 502 && /did not answer/.test(e.message),
    );
  } finally {
    globalThis.fetch = realFetch;
  }
});
test('backend refusals remain errors with their authoritative message', async () => {
  globalThis.fetch = async () =>
    new Response('{"error":{"code":"stale_operation","message":"Configuration changed"}}', {
      status: 409,
    });
  try {
    await assert.rejects(
      new StudioClient('test-token').request('/operations/p/apply', {}),
      (e: unknown) =>
        e instanceof ApiError && e.status === 409 && e.message === 'Configuration changed',
    );
  } finally {
    globalThis.fetch = realFetch;
  }
});
test('a refused media read gives the reason the companion sent', async () => {
  const text = 'Media exceeds the 64 MiB display budget.';
  const answers = [
    new Response(JSON.stringify({ error: { code: 'media_limit', message: text } }), {
      status: 413,
    }),
    new Response('<html>bad gateway</html>', { status: 502 }),
  ];
  globalThis.fetch = async () => answers.shift()!;
  const client = new StudioClient('test-token');
  try {
    await assert.rejects(
      client.media('output'),
      (e: unknown) =>
        e instanceof ApiError && e.status === 413 && e.code === 'media_limit' && e.message === text,
    );
    await assert.rejects(client.thumbnail('output'), { status: 502, message: statusMessage(502) });
  } finally {
    globalThis.fetch = realFetch;
  }
});
test('oversized media is cancelled before reading its body', async () => {
  let cancelled = false;
  globalThis.fetch = async () =>
    new Response(
      new ReadableStream({
        cancel() {
          cancelled = true;
        },
      }),
      { headers: { 'Content-Length': String(65 * 1024 * 1024) } },
    );
  try {
    await assert.rejects(new StudioClient('test-token').media('output'), /64 MiB/);
    assert.equal(cancelled, true);
  } finally {
    globalThis.fetch = realFetch;
  }
});
test('thumbnails use an authenticated bounded endpoint independently of full media', async () => {
  let cancelled = false;
  globalThis.fetch = async (input, options) => {
    assert.equal(input, '/api/v1/artifacts/a%2Fb/thumbnail');
    assert.deepEqual(options?.headers, { Authorization: 'Bearer test-token' });
    return new Response(
      new ReadableStream({
        cancel() {
          cancelled = true;
        },
      }),
      { headers: { 'Content-Length': String(513 * 1024) } },
    );
  };
  try {
    await assert.rejects(new StudioClient('test-token').thumbnail('a/b'), /512 KiB/);
    assert.equal(cancelled, true);
  } finally {
    globalThis.fetch = realFetch;
  }
});
for (const body of ['', '{"id":', '<html>Proxy error</html>']) {
  test(`malformed successful JSON stays an uncertain failure: ${body}`, async () => {
    globalThis.fetch = async () => new Response(body, { status: 202 });
    try {
      await assert.rejects(new StudioClient('token').request('/jobs', {}), SyntaxError);
    } finally {
      globalThis.fetch = realFetch;
    }
  });
}
test('non-JSON HTTP refusal retains its HTTP status', async () => {
  globalThis.fetch = async () => new Response('Proxy unavailable', { status: 502 });
  try {
    await assert.rejects(
      new StudioClient('token').request('/jobs', {}),
      (error: unknown) =>
        error instanceof ApiError &&
        error.status === 502 &&
        /did not answer \(HTTP 502\)/.test(error.message),
    );
  } finally {
    globalThis.fetch = realFetch;
  }
});
for (const [status, body, expected] of [
  [413, '413: Request Entity Too Large', /larger than the companion accepts \(HTTP 413\)/],
  [500, '500 Internal Server Error\n\nServer got itself in trouble', /failed while handling/],
  [500, '{}', /failed while handling the request \(HTTP 500\)/],
  [401, '{"error":{}}', /refused the owner token \(HTTP 401\)/],
  [400, '{"error":{"code":"lora_binding","message":""}}', /refused the request \(HTTP 400\)/],
] as const) {
  test(`an HTTP ${status} body without a readable message gets a status-aware message: ${body}`, async () => {
    globalThis.fetch = async () =>
      new Response(body, { status, headers: { 'Content-Type': 'text/plain' } });
    try {
      await assert.rejects(new StudioClient('token').request('/workflows/inspect', {}), (error) => {
        assert.ok(error instanceof ApiError);
        assert.equal(error.status, status);
        assert.match(error.message, expected);
        assert.notEqual(error.message, '{}');
        return true;
      });
    } finally {
      globalThis.fetch = realFetch;
    }
  });
}
test('the JSON error envelope keeps its own message and code', async () => {
  globalThis.fetch = async () =>
    new Response('{"error":{"code":"request_limit","message":"Request body exceeds 4 MiB."}}', {
      status: 413,
    });
  try {
    await assert.rejects(
      new StudioClient('token').request('/workflows/inspect', {}),
      (error: unknown) =>
        error instanceof ApiError &&
        error.code === 'request_limit' &&
        error.message === 'Request body exceeds 4 MiB.',
    );
  } finally {
    globalThis.fetch = realFetch;
  }
});
test('the import limit comes from the published request ceiling', () => {
  assert.equal(requestLimit({ limits: { request_bytes: 1024 } }), 1024);
  for (const limits of [
    undefined,
    {},
    { request_bytes: 0 },
    { request_bytes: '4' },
    { request_bytes: 1.5 },
  ])
    assert.equal(requestLimit({ limits } as never), DEFAULT_REQUEST_BYTES);
  const limit = 4 * 1024 * 1024;
  // An 8 MiB file may still compact under a 4 MiB request; a larger one is not read.
  assert.doesNotThrow(() => checkImportFile(8 * 1024 * 1024, limit, 'Workflow file'));
  assert.throws(
    () => checkImportFile(8 * 1024 * 1024 + 1, limit, 'Workflow file'),
    /Workflow file is 8 MiB; files above 8 MiB are not read, because the companion accepts requests up to 4 MiB\./,
  );
  const workflow = { text: 'x'.repeat(limit) };
  assert.throws(
    () => checkRequestBody({ workflow }, limit, 'The workflow'),
    /The workflow needs a 4 MiB request; the companion accepts requests up to 4 MiB\./,
  );
  assert.doesNotThrow(() =>
    checkRequestBody({ workflow: { text: 'x'.repeat(limit - 64) } }, limit, 'W'),
  );
  // The limit counts encoded bytes, not characters.
  assert.throws(() => checkRequestBody({ text: 'é'.repeat(600) }, 1024, 'W'), /needs a/);
});

test('StudioClient sends BigInt payloads as exact numeric literals and reads exact replies', async () => {
  let sent = '';
  globalThis.fetch = async (_input, options) => {
    sent = String(options?.body ?? '');
    return new Response(sent, { status: 200 });
  };
  try {
    const reply = await new StudioClient('tok').request<{
      workflow: { '1': { inputs: { seed: unknown } } };
    }>(
      '/workflows/inspect',
      { workflow: { '1': { inputs: { seed: 9007199254740993n } } } },
      'POST',
      readExactJSON,
    );
    assert.equal(sent, '{"workflow":{"1":{"inputs":{"seed":9007199254740993}}}}');
    assert.equal(reply.workflow['1'].inputs.seed, 9007199254740993n);
  } finally {
    globalThis.fetch = realFetch;
  }
});

/** A companion that answers when the test says, and a browser that drops an aborted request. */
function slowCompanion(t: import('node:test').TestContext) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  let answer!: (text: string) => void;
  t.mock.method(
    globalThis,
    'fetch',
    (_input: string, { signal }: RequestInit) =>
      new Promise<Response>((resolve, reject) => {
        answer = (text) => resolve(new Response(text));
        signal!.addEventListener('abort', () => reject(signal!.reason));
      }),
  );
  return { client: new StudioClient('test-token'), answer: (text: string) => answer(text) };
}

test('an ordinary request ends after 20 seconds and says so in plain words', async (t) => {
  const { client } = slowCompanion(t);
  const ended = assert.rejects(client.request('/jobs/j'), {
    message: 'The companion did not answer within 20 seconds. It may still finish this request.',
  });
  t.mock.timers.tick(20_000);
  await ended;
});

test('a request without a limit waits for a review that takes minutes', async (t) => {
  const { client, answer } = slowCompanion(t);
  let settled = false;
  const review = client
    .request('/operations/preview', { action: 'setup' }, 'POST', JSON.parse, 0)
    .finally(() => (settled = true));
  t.mock.timers.tick(30 * 60_000);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(settled, false);
  answer('{"id":"plan"}');
  assert.deepEqual(await review, { id: 'plan' });
});

test('a refusal keeps its own words when it arrives as the time runs out', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const late = {
    pull(controller: ReadableStreamDefaultController) {
      t.mock.timers.tick(20_000);
      controller.enqueue(
        new TextEncoder().encode(
          '{"error":{"code":"stale_operation","message":"Configuration changed"}}',
        ),
      );
      controller.close();
    },
  };
  t.mock.method(
    globalThis,
    'fetch',
    async () => new Response(new ReadableStream(late, { highWaterMark: 0 }), { status: 409 }),
  );
  await assert.rejects(new StudioClient('test-token').request('/jobs/j'), {
    message: 'Configuration changed',
    code: 'stale_operation',
  });
});

/** A refusal that sends one part for each read, and counts the bytes read and the cancels. */
function refusalInParts(parts: Iterable<Uint8Array>, status: number) {
  const seen = { read: 0, cancels: 0 };
  const rest = parts[Symbol.iterator]();
  const body = new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        const { value, done } = rest.next();
        if (done) return controller.close();
        seen.read += value.byteLength;
        controller.enqueue(value);
      },
      cancel() {
        seen.cancels++;
      },
    },
    { highWaterMark: 0 },
  );
  return { response: new Response(body, { status }), seen };
}
/** A valid envelope of exactly this many bytes. */
const envelope = (bytes: number) => {
  const [head, tail] = ['{"error":{"code":"long","message":"', '"}}'];
  return new TextEncoder().encode(head + 'x'.repeat(bytes - head.length - tail.length) + tail);
};
function* partsOf(bytes: Uint8Array, size: number) {
  for (let at = 0; at < bytes.length; at += size) yield bytes.slice(at, at + size);
}

for (const [name, call] of [
  ['request', (client: StudioClient) => client.request('/jobs/j')],
  ['media', (client: StudioClient) => client.media('output')],
  ['thumbnail', (client: StudioClient) => client.thumbnail('output')],
] as const) {
  const refused = (t: import('node:test').TestContext, response: Response) => {
    t.mock.method(globalThis, 'fetch', async () => response);
    return call(new StudioClient('test-token')).then(
      () => assert.fail('the refusal was not reported'),
      (error: unknown) => {
        assert.ok(error instanceof ApiError);
        return error;
      },
    );
  };

  test(`${name}: a refusal in parts without a Content-Length keeps its words`, async (t) => {
    const text = 'Der Treiber läuft nicht. 驅動程式未執行。';
    const bytes = new TextEncoder().encode(
      JSON.stringify({ error: { code: 'driver_offline', message: text } }),
    );
    // Parts of one byte split every character that has more than one.
    const { response, seen } = refusalInParts(partsOf(bytes, 1), 503);
    assert.equal(response.headers.get('Content-Length'), null);
    const error = await refused(t, response);
    assert.deepEqual([error.status, error.code, error.message], [503, 'driver_offline', text]);
    assert.deepEqual(seen, { read: bytes.length, cancels: 0 });
  });

  test(`${name}: a refusal of exactly the limit is read, one byte more is not`, async (t) => {
    const whole = refusalInParts(partsOf(envelope(REFUSAL_BYTES), 4096), 400);
    assert.equal((await refused(t, whole.response)).code, 'long');
    assert.equal(whole.seen.cancels, 0);
    const over = refusalInParts(partsOf(envelope(REFUSAL_BYTES + 1), 4096), 400);
    const error = await refused(t, over.response);
    assert.deepEqual([error.message, error.code], [statusMessage(400), undefined]);
    assert.equal(over.seen.cancels, 1);
  });

  test(`${name}: a refusal without an end is cancelled one part past the limit`, async (t) => {
    const part = new Uint8Array(4096).fill(120);
    const { response, seen } = refusalInParts(
      (function* () {
        for (let sent = 0; sent < 64 * REFUSAL_BYTES; sent += part.length) yield part;
      })(),
      502,
    );
    const error = await refused(t, response);
    assert.deepEqual([error.status, error.message], [502, statusMessage(502)]);
    assert.deepEqual(seen, { read: REFUSAL_BYTES + part.length, cancels: 1 });
  });

  test(
    `${name}: a refusal keeps its status when its cancel fails or never ends`,
    { timeout: 5_000 },
    async (t) => {
      for (const cancel of [
        () => Promise.reject(new Error('the connection is gone')),
        () => new Promise<void>(() => {}),
      ]) {
        const body = new ReadableStream({
          start: (controller) => controller.enqueue(new Uint8Array(REFUSAL_BYTES + 1)),
          cancel,
        });
        const error = await refused(t, new Response(body, { status: 404 }));
        assert.deepEqual([error.status, error.message], [404, statusMessage(404)]);
      }
    },
  );

  test(`${name}: a refusal without a body gives the status sentence`, async (t) => {
    const response = new Response(null, { status: 404 });
    assert.equal(response.body, null);
    const error = await refused(t, response);
    assert.deepEqual([error.status, error.message], [404, statusMessage(404)]);
  });
}

/** A refusal whose body never comes, and a browser that drops it when the request is aborted. */
function stalledRefusal(t: import('node:test').TestContext) {
  let reading!: () => void;
  const read = new Promise<void>((resolve) => (reading = resolve));
  t.mock.method(globalThis, 'fetch', async (_input: string, { signal }: RequestInit) => {
    const body = new ReadableStream(
      {
        pull(controller) {
          signal!.addEventListener('abort', () => controller.error(signal!.reason));
          reading();
          return new Promise<void>(() => {});
        },
      },
      { highWaterMark: 0 },
    );
    return new Response(body, { status: 503 });
  });
  return read;
}

test('the time limit still ends a request whose refusal stops midway', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const reading = stalledRefusal(t);
  const ended = assert.rejects(new StudioClient('test-token').request('/jobs/j'), {
    message: 'The companion did not answer within 20 seconds. It may still finish this request.',
  });
  await reading;
  t.mock.timers.tick(20_000);
  await ended;
});

test('leaving the viewer still ends a media read whose refusal stops midway', async (t) => {
  const reading = stalledRefusal(t);
  const leave = new AbortController();
  const ended = assert.rejects(new StudioClient('test-token').media('output', leave.signal), {
    name: 'AbortError',
  });
  await reading;
  leave.abort();
  await ended;
});
