import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { ApiError } from './api.ts';
import { denials, denyCleanup } from './storageFaults.ts';
import { leaveSession } from './sessionScope.ts';
import { setup, SUBMITTED } from './submissionFixture.js';

for (const action of ['submit', 'retry', 'reconcile']) {
  for (const displaced of ['owner', 'request']) {
    for (const outcome of ['success', 'refusal']) {
      test(`an earlier ${action} ${outcome} cannot settle a different ${displaced}`, async () => {
        const { submission, connection, store } = setup();
        let refreshes = 0;
        connection.refresh = async () => {
          refreshes++;
        };
        const reply = Promise.withResolvers<unknown>();
        connection.client.request = () => reply.promise;
        if (action !== 'submit') {
          submission.pending = { key: 'old', preview_id: 'preview' };
          store.set('dgxm.studio.pending', JSON.stringify(submission.pending));
          submission.confirmedMissing = action === 'retry';
        }
        const early =
          action === 'submit'
            ? submission.submit()
            : action === 'retry'
              ? submission.retryRetained()
              : submission.reconcile();
        const old = submission.pending.key;
        if (displaced === 'owner') {
          leaveSession();
          leaveSession(); // Even a return to the first owner starts another session.
        } else {
          assert.ok(submission.observe([{ idempotency_key: old }]));
          submission.review({ id: 'fresh' });
          connection.client.request = async () => {
            throw new Error('unanswered');
          };
          await assert.rejects(submission.submit(), /unanswered/);
          assert.notEqual(submission.pending.key, old);
          refreshes = 0;
        }
        const held = { ...submission.pending };
        const banner = submission.outcome;
        if (outcome === 'success') reply.resolve({ id: 'old-job' });
        else
          reply.reject(
            action === 'reconcile'
              ? new ApiError(404, 'missing', 'not_found')
              : new ApiError(409, 'expired', 'preview_expired'),
          );
        const answer = await early.catch((error: Error) => error);
        assert.deepEqual(submission.pending, held);
        assert.deepEqual(JSON.parse(store.get('dgxm.studio.pending')!), held);
        assert.equal(submission.outcome, banner);
        assert.equal(submission.confirmedMissing, false);
        assert.equal(submission.confirmation, '');
        assert.equal(refreshes, 0);
        assert.equal(answer, undefined);
        connection.client.request = async () => ({ id: 'found' });
        assert.equal(await submission.reconcile(), true);
        assert.equal(store.size, 0);
      });
    }
  }
}

for (const denial of denials) {
  for (const method of ['submit', 'reconcile', 'retryRetained', 'observe']) {
    const outcomes =
      method === 'observe'
        ? ['success']
        : method === 'reconcile'
          ? ['success', 'missing', 'uncertain']
          : ['success', 'refusal', 'uncertain'];
    for (const outcome of outcomes) {
      test(`${method} keeps the ${outcome} result during ${denial} denial`, async () => {
        const { connection, store, submission } = setup();
        const key = 'dgxm.studio.pending';
        if (method !== 'submit') {
          submission.pending = { key: crypto.randomUUID(), preview_id: 'preview' };
          store.set(key, JSON.stringify(submission.pending));
          submission.confirmedMissing = method === 'retryRetained';
        }
        let refreshes = 0;
        connection.refresh = async () => {
          refreshes++;
        };
        const reply = Promise.withResolvers<unknown>();
        connection.client.request = () => reply.promise;
        const request = method === 'observe' ? null : submission[method]();
        const before = store.get(key)!;
        const identity = JSON.parse(before);
        assert.ok(identity.key);
        const restore = denyCleanup(denial);
        try {
          if (method === 'observe') {
            assert.equal(submission.observe([{ idempotency_key: identity.key }]), true);
          } else if (outcome === 'success') {
            reply.resolve({ id: 'accepted' });
            const result = await request;
            if (method === 'submit') {
              assert.deepEqual(result, { id: 'accepted' });
              assert.equal(submission.confirmation, SUBMITTED);
            } else if (method === 'reconcile') assert.equal(result, true);
            assert.equal(refreshes, 1);
          } else if (outcome === 'missing') {
            reply.reject(new ApiError(404, 'missing', 'not_found'));
            assert.equal(await request, false);
            assert.equal(submission.confirmedMissing, true);
          } else {
            const failure =
              outcome === 'refusal'
                ? new ApiError(409, 'real refusal', 'preview_expired')
                : new Error('lost reply');
            reply.reject(failure);
            await assert.rejects(request, (error) => error === failure);
            if (outcome === 'refusal') assert.equal(submission.preview, null);
          }
          if (outcome === 'missing' || outcome === 'uncertain') {
            assert.deepEqual(submission.pending, identity);
            assert.equal(store.get(key), before);
          } else {
            assert.equal(submission.pending, null);
            assert.equal(submission.outcome, '');
            assert.match(
              submission.storageWarning,
              outcome === 'refusal' ? /refused this submission/ : /recorded the job/,
            );
            if (denial !== 'remove')
              assert.match(submission.storageWarning, /Reloading may bring it back/);
            if (denial === 'remove') assert.notEqual(store.get(key), before);
          }
        } finally {
          restore();
        }
        if (submission.pending) {
          connection.client.request = async () => ({ id: 'found' });
          assert.equal(await submission.reconcile(), true);
        }
        submission.review({ id: 'new' });
        connection.client.request = async () => ({ id: 'new-job' });
        assert.deepEqual(await submission.submit(), { id: 'new-job' });
        assert.equal(store.size, 0);
      });
    }
  }
}

for (const action of ['submit', 'reconcile', 'retryRetained', 'observe']) {
  test(`${action} cannot erase a successor even if storage changes before cleanup`, async () => {
    const { submission, connection, store } = setup();
    if (action !== 'submit') {
      submission.pending = { key: 'old', preview_id: 'preview' };
      submission.confirmedMissing = action === 'retryRetained';
    }
    const held = Promise.withResolvers<unknown>();
    connection.client.request = () => held.promise;
    const waiting = action === 'observe' ? null : submission[action]();
    const replacement = JSON.stringify({ key: 'new', preview_id: 'later' });
    store.set('dgxm.studio.pending', replacement);
    if (action === 'observe') submission.observe([{ idempotency_key: 'old' }]);
    else {
      held.resolve({ id: 'accepted' });
      await waiting;
    }
    assert.equal(store.get('dgxm.studio.pending'), replacement);
  });
}

test('removal denial preserves the receipt and a separate visible storage warning', async () => {
  const { submission } = setup();
  sessionStorage.removeItem = () => {
    throw new Error('Removal denied');
  };
  assert.deepEqual(await submission.submit(), { id: 'job' });
  assert.equal(submission.confirmation, SUBMITTED);
  assert.match(submission.storageWarning, /storage.*remov/i);
  assert.equal(submission.pending, null);
  const status = await readFile(
    new URL('./components/StatusMessages.svelte', import.meta.url),
    'utf8',
  );
  assert.match(status, /role="alert">\s*\{submission\.storageWarning\}/);
});

test('leaving during a retained retry drops an old status error', async () => {
  const { submission, connection } = setup();
  submission.pending = { key: 'retained', preview_id: 'preview' };
  submission.confirmedMissing = true;
  connection.refresh = async () => {
    leaveSession();
    throw new Error('old status');
  };
  await assert.doesNotReject(submission.retryRetained());
});

test('leaving during the status read after acceptance does not follow the old job', async () => {
  const { submission, connection } = setup();
  connection.refresh = async () => leaveSession();
  assert.equal(await submission.submit(), undefined);
});

test('a snapshot can find the submitted job before the reply and still allow it to be followed', async () => {
  const { submission, connection } = setup();
  connection.client.request = async () => {
    assert.equal(submission.observe([{ idempotency_key: submission.pending.key }]), true);
    return { id: 'accepted' };
  };
  assert.deepEqual(await submission.submit(), { id: 'accepted' });
  assert.equal(submission.pending, null);
});

test('a lost answer reports nothing once the status read after it shows the job', async () => {
  const lost = new Error('no answer'),
    refused = new ApiError(409, 'expired', 'preview_expired');
  for (const [failure, seen, reports] of [
    [lost, true, false],
    [lost, false, true],
    [refused, false, true],
  ] as const) {
    const { submission, connection } = setup();
    connection.client.request = async () => {
      throw failure;
    };
    connection.refresh = async () => {
      const key = submission.pending?.key;
      if (seen) assert.equal(submission.observe([{ idempotency_key: key }]), true);
    };
    if (reports) await assert.rejects(submission.submit(), (error) => error === failure);
    else assert.equal(await submission.submit(), undefined);
    assert.equal(!!submission.pending, failure === lost && !seen);
    assert.equal(!!submission.outcome, failure === lost && !seen);
  }
});

test('clearing unreadable request remains visibly blocked when storage removal fails', () => {
  const { submission, store } = setup();
  store.set('dgxm.studio.pending', '{');
  submission.recoveryError = 'Unreadable request';
  sessionStorage.removeItem = () => {
    throw new Error('Storage denied');
  };
  assert.doesNotThrow(() => submission.clearUnreadableRequest());
  assert.match(submission.recoveryError, /remain blocked/);
  assert.equal(store.get('dgxm.studio.pending'), '{');
  assert.throws(() => submission.review({ id: 'next' }), /remain blocked/);
  sessionStorage.removeItem = (key) => {
    store.delete(key);
  };
  submission.clearUnreadableRequest();
  assert.equal(submission.recoveryError, '');
  assert.equal(store.has('dgxm.studio.pending'), false);
});
