import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError } from './api.ts';
import { readFile } from 'node:fs/promises';
import { parseExactJSON, readExactJSON } from './exactJson.ts';
import { validOperation } from './sessionRecovery.ts';
import { panel, plan, settle } from './operationsFixture.js';

test('a review is read, saved, restored and shown with every digit of a large seed', async () => {
  const text =
    '{"id":"plan-gate","digest":"d","action":"driver.restart","parameters":{},"available":true,' +
    '"requires_confirmation":false,"adapter_plan":{"seed":18446744073709551615}}';
  const first = panel();
  first.view.choose('driver.restart');
  const reviewing = first.view.review();
  // The companion answers with text, as over the wire.
  first.calls[0].answer(text);
  await reviewing;
  assert.equal(first.view.state().preview.adapter_plan.seed, 18446744073709551615n);
  assert.match(first.view.planText(), /"seed": 18446744073709551615\b/);
  // A reload: another panel over the same session store.
  const second = panel(first.saved);
  second.view.restoreReview();
  assert.equal(second.view.state().preview.adapter_plan.seed, 18446744073709551615n);
  assert.match(second.view.planText(), /"seed": 18446744073709551615\b/);
  assert.equal(
    second.view.planShown(),
    true,
    'the restored plan belongs to the restored selection',
  );
  assert.equal(second.view.applyOff(), false);
  const applied = second.view.apply();
  assert.equal(second.calls[0].path, '/operations/plan-gate/apply');
  second.calls[0].answer({ id: 'operation-1' });
  await applied;
});

test('a restored pending request can be reconciled, and a field that holds a BigInt does not throw', async () => {
  const first = panel();
  first.view.choose('driver.restart');
  const reviewed = first.view.review();
  first.calls[0].answer(plan('plan-restart', 'driver.restart'));
  await reviewed;
  const applied = first.view.apply();
  first.calls[1].refuse(new Error('network'));
  await applied;
  assert.equal(first.view.state().pending, true);
  const second = panel(first.saved);
  second.view.restoreReview();
  assert.equal(second.view.state().pending, true);
  assert.equal(second.view.applyOff(), false, 'Reconcile is on after the reload');
  const again = second.view.apply();
  assert.deepEqual(second.calls[0].body, first.calls[1].body, 'the same plan under the same key');
  second.calls[0].answer({ id: 'operation-1' });
  await again;
  // A saved field read exactly may be a BigInt: the selection is still written.
  const stored = new Map([
    [
      'review',
      '{"action":"reap.apply","parameters":{"grace_s":18446744073709551615},"pending":false,' +
        '"requestKey":"key-1","request":"","preview":{"id":"p","digest":"d","action":"reap.apply",' +
        '"parameters":{"grace_s":18446744073709551615},"available":true,"requires_confirmation":false}}',
    ],
  ]);
  const third = panel(stored);
  third.view.restoreReview();
  assert.equal(third.view.state().parameters.grace_s, 18446744073709551615n);
  assert.equal(third.view.planShown(), true);
});

test('a request asked for while an outcome is pending opens once that is settled, and only then', async () => {
  const asked = { id: 'later', action: 'reap.apply', parameters: { grace_s: 5 } };
  for (const refusal of [null, new ApiError(409, 'Already used.', 'operation_consumed')]) {
    const first = panel();
    first.view.choose('driver.restart');
    const reviewed = first.view.review();
    first.calls[0].answer(plan('plan-restart', 'driver.restart'));
    await reviewed;
    const applied = first.view.apply();
    first.calls[1].refuse(new Error('network'));
    await applied;
    // Operations opens anew with the later request: the retained operation comes first.
    const { view, calls } = panel(first.saved, asked);
    view.restoreReview();
    view.takeRequest();
    assert.equal(view.state().action, 'driver.restart');
    const again = view.apply();
    if (refusal) calls[0].refuse(refusal);
    else calls[0].answer({ id: 'operation-1' });
    await again;
    view.takeRequest();
    assert.equal(view.state().action, 'reap.apply');
    assert.deepEqual(view.state().parameters, { grace_s: 5 });
    if (refusal) assert.match(view.state().error, /^Already used\. The retry was refused/);
    // It is opened once: what the user chooses after it stays.
    view.choose('driver.restart');
    view.takeRequest();
    assert.equal(view.state().action, 'driver.restart');
  }
});

test('Use its key and id does nothing while an apply is in flight or its outcome is pending', async () => {
  const { view, calls } = panel();
  view.choose('driver.restart');
  const reviewed = view.review();
  calls[0].answer(plan('plan-restart', 'driver.restart'));
  await reviewed;
  const applied = view.apply();
  view.useCard({ key: 'k', id: 'i' });
  assert.equal(view.state().preview.id, 'plan-restart', 'in flight: the plan stays');
  calls[1].refuse(new Error('network'));
  await applied;
  view.useCard({ key: 'k', id: 'i' });
  assert.equal(view.state().preview.id, 'plan-restart', 'pending: the plan stays to reconcile');
  assert.equal(view.applyOff(), false);
  const again = view.apply();
  calls[2].answer({ id: 'operation-1' });
  await again;
  // With nothing in flight it fills the fields and asks for a new review.
  const next = view.review();
  calls[3].answer(plan('plan-2', 'driver.restart'));
  await next;
  view.useCard({ key: 'k', id: 'i' });
  assert.equal(view.state().preview, null);
  assert.deepEqual(view.state().parameters, { key: 'k', id: 'i' });
});

for (const [status, refusal] of [
  [404, 'not_found'],
  [409, 'operation_consumed'],
  [409, 'operation_review'],
  [409, 'idempotency_conflict'],
] as const)
  test(`a ${refusal} refusal releases the panel and points at the receipts`, async () => {
    const { view, calls, saved } = panel();
    view.choose('driver.restart');
    const reviewed = view.review();
    calls[0].answer(plan('plan-restart', 'driver.restart'));
    await reviewed;
    const applied = view.apply();
    assert.equal(view.state().pending, true);
    assert.ok(saved.has('review'));
    calls[1].refuse(new ApiError(status, 'The companion refused it', refusal));
    await applied;
    const state = view.state();
    assert.equal(state.pending, false, 'no retry of this request can ever be accepted');
    assert.equal(state.preview, null);
    assert.equal(state.busy, false);
    assert.equal(saved.has('review'), false, 'a reload does not bring the lock back');
    assert.match(state.error, /The companion refused it\. This request was not applied.*receipts/);
    assert.equal(state.refreshed, 1, 'the receipts are read again');
    // The panel takes a new review at once.
    void view.review();
    await settle();
    assert.equal(calls.length, 3);
  });

test('a refused retry of a request whose outcome is unknown does not say it was not applied', async () => {
  for (const [status, refusal, says] of [
    [404, 'not_found', /holds no record of the request.*check the host itself/],
    [409, 'operation_consumed', /Check the receipts below and the host itself/],
  ] as const) {
    const { view, calls, saved } = panel();
    view.choose('driver.restart');
    const reviewed = view.review();
    calls[0].answer(plan('plan-restart', 'driver.restart'));
    await reviewed;
    const applied = view.apply();
    calls[1].refuse(new Error('Failed to fetch'));
    await applied;
    assert.equal(view.state().pending, true);
    // Reconcile: the companion, perhaps restarted on a new state folder, refuses the retry.
    const again = view.apply();
    calls[2].refuse(new ApiError(status, 'The companion refused it', refusal));
    await again;
    const state = view.state();
    assert.equal(state.pending, false, 'the panel is released');
    assert.equal(state.preview, null);
    assert.equal(saved.has('review'), false);
    assert.doesNotMatch(state.error, /was not applied/);
    assert.match(state.error, /Whether the earlier attempt was applied cannot be told from here/);
    assert.match(state.error, says);
  }
});

test("the companion's words end in one full stop before the panel's own sentence", async () => {
  // Most of the companion's messages end with a full stop ("Record not found."); some do not.
  for (const words of ['Record not found.', 'Record not found']) {
    for (const [first, second, shown] of [
      [
        new ApiError(409, words, 'stale_operation'),
        null,
        'Record not found. The operation was not accepted; review a new plan.',
      ],
      [
        new ApiError(404, words, 'not_found'),
        null,
        'Record not found. This request was not applied and cannot be retried.',
      ],
      [
        new Error('Failed to fetch'),
        new ApiError(404, words, 'not_found'),
        'Record not found. The retry was refused and cannot be sent again.',
      ],
      [
        new ApiError(502, words),
        null,
        'Operation result: Record not found. Inspect the receipts before retrying;',
      ],
    ] as const) {
      const { view, calls } = panel();
      view.choose('driver.restart');
      const reviewed = view.review();
      calls[0].answer(plan('plan-restart', 'driver.restart'));
      await reviewed;
      const applied = view.apply();
      calls[1].refuse(first);
      await applied;
      if (second) {
        const again = view.apply();
        calls[2].refuse(second);
        await again;
      }
      const { error } = view.state();
      assert.ok(error.startsWith(shown), error);
      assert.doesNotMatch(error, /\.\./);
    }
  }
});

for (const [words, expected] of [
  ['  Try again?  ', 'Try again?'],
  ['Check now!', 'Check now!'],
  ['Version 1.2 failed', 'Version 1.2 failed.'],
  ['It said "Not found."', 'It said "Not found."'],
  ['No answer (try again!)', 'No answer (try again!)'],
  ['No answer [retry?]', 'No answer [retry?]'],
  ['No answer (timeout)', 'No answer (timeout).'],
  ['', 'No error details were provided.'],
  ['   ', 'No error details were provided.'],
])
  test(`an uncertain result separates the advice from ${JSON.stringify(words)}`, async () => {
    const { view, calls } = panel();
    view.choose('driver.restart');
    const reviewing = view.review();
    calls[0].answer(plan('plan-restart', 'driver.restart'));
    await reviewing;
    const applying = view.apply();
    calls[1].refuse(new Error(words));
    await applying;
    assert.equal(
      view.state().error,
      `Operation result: ${expected} Inspect the receipts before retrying; the same request identity is retained.`,
    );
  });

test('a server failure that carries a refusal code keeps the request', async () => {
  const { view, calls, saved } = panel();
  view.choose('driver.restart');
  const reviewed = view.review();
  calls[0].answer(plan('plan-restart', 'driver.restart'));
  await reviewed;
  const applied = view.apply();
  calls[1].refuse(new ApiError(500, 'The companion failed', 'not_found'));
  await applied;
  assert.equal(view.state().pending, true, 'a 5xx is not a definite refusal');
  assert.ok(saved.has('review'));
});

test('the guide names the Operations buttons as the page labels them', async () => {
  const guide = await readFile(new URL('../../docs/STUDIO.md', import.meta.url), 'utf8');
  const start = guide.indexOf('A reviewed management\noperation is single-use');
  const passage = guide.slice(start, guide.indexOf('The capabilities response', start));
  assert.ok(start > 0 && passage.length > 200, 'the Operations passage is where the test looks');
  const page = (
    await readFile(new URL('./components/Operations.svelte', import.meta.url), 'utf8')
  ).replace(/\s+/g, ' ');
  const quoted = [...passage.replace(/\s+/g, ' ').matchAll(/"([^"]+)"/g)].map((match) => match[1]);
  assert.ok(quoted.includes('Reconcile retained operation'));
  for (const name of quoted) assert.ok(page.includes(name), `no control reads "${name}"`);
});

test('a plan that holds a seed above 2**53 - 1 is kept, saved and restored with every digit', async () => {
  const { view, calls, saved } = panel();
  view.choose('driver.restart');
  const reviewing = view.review();
  calls[0].answer(
    parseExactJSON(
      '{"id":"plan-gate","digest":"d","action":"driver.restart","parameters":{},"available":true,' +
        '"requires_confirmation":false,"adapter_plan":{"prompt":{"3":{"inputs":{"seed":18446744073709551615}}}}}',
    ),
  );
  await reviewing;
  assert.equal(view.state().error, '');
  assert.equal(view.state().preview.adapter_plan.prompt['3'].inputs.seed, 18446744073709551615n);
  const stored = readExactJSON(saved.get('review')!) as Record<string, any>;
  assert.ok(validOperation(stored));
  assert.equal(stored.preview.adapter_plan.prompt['3'].inputs.seed, 18446744073709551615n);
  // The apply request saves the pending state too, and is sent.
  void view.apply();
  await settle();
  assert.equal(view.state().error, '');
  assert.equal(calls[1].path, '/operations/plan-gate/apply');
});

test('an unreadable apply outcome keeps the request identity for a reconciling retry', async () => {
  for (const cause of [
    new ApiError(502, 'no answer'),
    new ApiError(404, 'The companion has no such record or route (HTTP 404).'),
    new Error('network'),
  ]) {
    const { view, calls, saved } = panel();
    view.choose('driver.restart');
    const reviewed = view.review();
    calls[0].answer(plan('plan-restart', 'driver.restart'));
    await reviewed;
    const applied = view.apply();
    calls[1].refuse(cause);
    await applied;
    assert.equal(view.state().pending, true);
    assert.equal(view.state().preview.id, 'plan-restart');
    assert.ok(saved.has('review'));
    // The retry sends the same plan under the same key.
    const again = view.apply();
    assert.deepEqual(calls[2].body, calls[1].body);
    calls[2].answer({ id: 'operation-1' });
    await again;
    assert.equal(view.state().pending, false);
  }
});
