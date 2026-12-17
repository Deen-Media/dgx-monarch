import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError } from './api.ts';
import { readFile } from 'node:fs/promises';
import * as exact from './exactJson.ts';
import { parseExactJSON, readExactJSON } from './exactJson.ts';
import * as recovery from './sessionRecovery.ts';
import { validOperation } from './sessionRecovery.ts';
import { componentFunctions } from './renderHarness.js';

// Run the shipped Operations handlers against plain state and a client the test answers by hand.
const code = await componentFunctions('./components/Operations.svelte', [
  'defaults',
  'open',
  'selection',
  'offered',
  'planShown',
  'useCard',
  'rememberReview',
  'planText',
  'sentence',
  'applyOff',
  'restoreReview',
  'review',
  'apply',
]);
const OPTIONS = [
  { id: 'driver.restart', available: true, parameters: [] },
  { id: 'reap.apply', available: true, parameters: [{ name: 'grace_s', default: 30 }] },
];
interface Call {
  path: string;
  body: Record<string, any>;
  answer: (value: unknown) => void;
  refuse: (cause: unknown) => void;
}
/** A panel over `saved`, the tab's session store; `request` is the request the page opened with. */
function panel(
  saved = new Map<string, string>(),
  request: unknown = null,
  options: {
    id: string;
    parameters: { name: string; default: unknown }[];
    available?: boolean;
  }[] = OPTIONS,
) {
  const calls: Call[] = [];
  let uuid = 0;
  // The real session reader reads the global store.
  globalThis.sessionStorage = {
    getItem: (key: string) => saved.get(key) ?? null,
    setItem: (key: string, text: string) => void saved.set(key, text),
    removeItem: (key: string) => void saved.delete(key),
  } as Storage;
  const view = new Function(
    'options',
    'calls',
    'request',
    'ApiError',
    'nextKey',
    'exact',
    'recovery',
    `'use strict';
    let action = '', parameters = {}, preview = null, confirmed = false, consent = null,
      appliedId = '', error = '', busy = false, pending = false, recoveryBlocked = false,
      requestKey = '', reviewTicket = 0, reviewedFor = '', refreshed = 0;
    const reviewStorageKey = 'review', departed = false;
    const crypto = { randomUUID: nextKey };
    const { writeBody, readExactJSON, showExactJSON } = exact;
    const { restoreSession, settleAttempt, validOperation, keepsReview } = recovery;
    const onrefresh = () => refreshed++, requireRecordIdentity = (value) => value;
    // The companion's answer is text: it is read with the reader the handler passes, as api.ts does.
    const client = {
      request: (path, body, _method, parse = JSON.parse) =>
        new Promise((answer, refuse) => calls.push({
          path, body, refuse,
          answer: (value) => answer(typeof value === 'string' ? parse(value) : value),
        })),
    };
    ${code}
    return {
      open, review, apply, planShown, useCard, planText, applyOff, restoreReview,
      choose: (id) => { action = id; parameters = defaults(id); preview = null; },
      force: (next) => { preview = next; },
      field: (name, value) => { parameters = { ...parameters, [name]: value }; },
      tick: () => { confirmed = true; },
      state: () => ({ action, parameters, preview, busy, pending, error, requestKey, refreshed }),
    };`,
  )(options, calls, request, ApiError, () => `key-${++uuid}`, exact, recovery);
  return { view, calls, saved };
}
const plan = (id: string, action: string, parameters = {}) => ({
  id,
  digest: `digest-${id}`,
  action,
  parameters,
  available: true,
  requires_confirmation: false,
});
const settle = () => new Promise((resolve) => setTimeout(resolve));

for (const where of ['live', 'restored', 'pending']) {
  test(`a ${where} review for another grace period cannot authorize the shown operation`, async () => {
    const preview = plan('other', 'reap.apply', { grace_s: 5 });
    const { view, calls, saved } = panel();
    if (where === 'live') {
      view.choose('reap.apply');
      const reviewing = view.review();
      assert.deepEqual(calls[0].body.parameters, { grace_s: 30 });
      calls[0].answer(preview);
      await reviewing;
    } else {
      saved.set(
        'review',
        JSON.stringify({
          action: 'reap.apply',
          parameters: { grace_s: 30 },
          preview,
          requestKey: 'original',
          pending: where === 'pending',
          request: '',
        }),
      );
      view.restoreReview();
    }
    view.tick();
    void view.apply();
    await settle();
    assert.equal(calls.length, where === 'live' ? 1 : 0, 'no apply sent');
    assert.equal(view.planShown(), false);
    assert.equal(view.applyOff(), true);
    if (where === 'pending') {
      assert.ok(saved.get('review')?.includes('original'), 'retain the uncertain identity');
      void view.review();
      await settle();
      assert.equal(calls.length, 0, 'a fresh review cannot replace an uncertain operation');
    }
  });
}

test('one pending consent supplies both displayed fields and restores with the same plan', async () => {
  const options = [
    {
      id: 'consent.apply',
      available: true,
      parameters: [
        { name: 'key', default: '' },
        { name: 'id', default: '' },
      ],
    },
  ];
  const { view, calls, saved } = panel(new Map(), null, options);
  view.choose('consent.apply');
  const reviewing = view.review();
  const card = { key: 'one', id: 'chosen' };
  calls[0].answer({
    ...plan('one', 'consent.apply', { id: card.id, key: card.key }),
    adapter_plan: { pending_count: 1, card },
    requires_confirmation: true,
  });
  await reviewing;
  assert.deepEqual(view.state().parameters, card);
  assert.equal(view.planShown(), true);
  assert.equal(view.applyOff(), true);
  const restored = panel(saved, null, options);
  restored.view.restoreReview();
  assert.deepEqual(restored.view.state().parameters, card);
  assert.equal(restored.view.planShown(), true);
});

test('a receipt can be expanded for review but cannot be replaced with another file', async () => {
  const options = [
    { id: 'doctor.repair', available: true, parameters: [{ name: 'receipt', default: '' }] },
  ];
  const { view, calls } = panel(new Map(), null, options);
  view.choose('doctor.repair');
  view.field('receipt', '~/reports/./saved');
  const first = view.review();
  calls[0].answer(plan('one', 'doctor.repair', { receipt: '/example/reports/saved' }));
  await first;
  assert.equal(view.planShown(), true);
  assert.equal(view.state().parameters.receipt, '/example/reports/saved');
  const second = view.review();
  calls[1].answer(plan('two', 'doctor.repair', { receipt: '/example/reports/other' }));
  await second;
  assert.equal(view.planShown(), false);
  assert.equal(view.state().parameters.receipt, '/example/reports/saved');
});

test('uncertain operations that disappeared stay retained without sending again', async () => {
  const saved = new Map([
    [
      'review',
      JSON.stringify({
        action: 'removed',
        parameters: {},
        preview: plan('previous', 'removed'),
        requestKey: 'original',
        pending: true,
      }),
    ],
  ]);
  const { view, calls } = panel(saved);
  view.restoreReview();
  void view.apply();
  view.choose('driver.restart');
  void view.review();
  await settle();
  assert.equal(calls.length, 0);
  assert.ok(saved.get('review')?.includes('original'));
});

test('the palette cannot request a review of an action the companion does not list', async () => {
  const { view, calls } = panel();
  view.open({ id: 'stale', action: 'removed.action' });
  void view.review();
  await settle();
  assert.equal(calls.length, 0);
});

test('a restored selection cannot review or apply an action no longer offered', async () => {
  const first = panel();
  first.view.choose('driver.restart');
  const reviewing = first.view.review();
  first.calls[0].answer(plan('previous', 'driver.restart'));
  await reviewing;
  const { view, calls } = panel(first.saved, null, OPTIONS.slice(1));
  view.restoreReview();
  assert.equal(view.applyOff(), true);
  void view.apply();
  void view.review();
  await settle();
  assert.equal(calls.length, 0);
});

test('a listed but unavailable action cannot be reviewed', async () => {
  const options = OPTIONS.map((option) => ({ ...option, available: false }));
  const { view, calls } = panel(new Map(), null, options);
  view.choose('driver.restart');
  void view.review();
  await settle();
  assert.equal(calls.length, 0);
});

test('withdrawing an offered action before Apply prevents a new request', async () => {
  const options = [...OPTIONS];
  const { view, calls } = panel(new Map(), null, options);
  view.choose('driver.restart');
  const reviewing = view.review();
  calls[0].answer(plan('earlier', 'driver.restart'));
  await reviewing;
  assert.equal(view.applyOff(), false);
  options.shift();
  void view.apply();
  await settle();
  assert.equal(calls.length, 1);
  assert.equal(view.applyOff(), true);
});

test('a review that answers after another operation was chosen is dropped, not shown', async () => {
  const { view, calls, saved } = panel();
  view.choose('driver.restart');
  const first = view.review();
  // The palette opens another operation while the first review is still on its way.
  view.open({ id: 'request-2', action: 'reap.apply' });
  assert.equal(view.state().action, 'reap.apply');
  assert.equal(view.state().busy, false, 'the new operation can be reviewed at once');
  calls[0].answer(plan('plan-restart', 'driver.restart'));
  await first;
  assert.equal(view.state().preview, null, 'the late plan belongs to another operation');
  assert.equal(saved.size, 0, 'nothing is saved for a dropped plan');
  void view.apply();
  await settle();
  assert.equal(calls.length, 1, 'Apply sends nothing without a plan for the shown operation');
});

test('of two reviews the one for the operation on screen wins, whichever answers last', async () => {
  const { view, calls, saved } = panel();
  view.choose('driver.restart');
  const first = view.review();
  view.open({ id: 'request-2', action: 'reap.apply' });
  const second = view.review();
  assert.deepEqual(calls[1].body, { action: 'reap.apply', parameters: { grace_s: 30 } });
  calls[1].answer(plan('plan-reap', 'reap.apply', { grace_s: 30 }));
  await second;
  calls[0].answer(plan('plan-restart', 'driver.restart'));
  await first;
  assert.equal(view.state().preview.id, 'plan-reap');
  assert.equal(view.state().busy, false);
  // The saved session pairs the operation with its own plan, so a reload restores it.
  const stored = JSON.parse(saved.get('review')!);
  assert.equal(stored.action, 'reap.apply');
  assert.equal(stored.preview.id, 'plan-reap');
  assert.ok(validOperation(stored));
  const applied = view.apply();
  assert.equal(calls[2].path, '/operations/plan-reap/apply');
  assert.equal(calls[2].body.digest, 'digest-plan-reap');
  calls[2].answer({ id: 'operation-1' });
  await applied;
});

test('an earlier review that fails late leaves the newer review and its state alone', async () => {
  const { view, calls } = panel();
  view.choose('driver.restart');
  const first = view.review();
  view.open({ id: 'request-2', action: 'reap.apply' });
  const second = view.review();
  calls[0].refuse(new Error('the first review timed out'));
  await first;
  assert.equal(view.state().error, '', 'a superseded failure is not reported');
  assert.equal(view.state().busy, true, 'the newer review is still running');
  calls[1].answer(plan('plan-reap', 'reap.apply', { grace_s: 30 }));
  await second;
  assert.equal(view.state().preview.id, 'plan-reap');
});

test('Apply refuses a plan that is not the plan of the operation on screen', async () => {
  const { view, calls } = panel();
  view.choose('reap.apply');
  const reviewed = view.review();
  calls[0].answer(plan('plan-reap', 'reap.apply', { grace_s: 30 }));
  await reviewed;
  assert.equal(view.planShown(), true);
  // A plan for another operation under this selection, however it got there, is never sent.
  view.force(plan('plan-restart', 'driver.restart'));
  assert.equal(view.planShown(), false);
  assert.equal(view.applyOff(), true, 'the button is off too');
  // Not awaited: an apply that wrongly sends would wait for an answer that never comes.
  void view.apply();
  await settle();
  assert.equal(calls.length, 1);
  assert.equal(view.state().pending, false);
});

test('a plan reviewed for other values is not the plan on screen, and Apply stays off', async () => {
  const { view, calls } = panel();
  view.choose('reap.apply');
  const reviewed = view.review();
  calls[0].answer(plan('plan-reap', 'reap.apply', { grace_s: 30 }));
  await reviewed;
  assert.equal(view.applyOff(), false);
  // The same action with another value, however the plan stayed on screen.
  view.field('grace_s', 5);
  assert.equal(view.planShown(), false);
  assert.equal(view.applyOff(), true);
  void view.apply();
  await settle();
  assert.equal(calls.length, 1, 'nothing is sent for values the plan was not reviewed for');
  view.field('grace_s', 30);
  assert.equal(view.planShown(), true);
  // A value that changes while the review is on its way: the plan is for the values asked.
  const late = view.review();
  view.field('grace_s', 7);
  calls[1].answer(plan('plan-late', 'reap.apply', { grace_s: 30 }));
  await late;
  assert.equal(view.planShown(), false, 'the plan was asked for 30, the screen shows 7');
  assert.equal(view.applyOff(), true);
});

test('Apply is off without confirmation, while a request runs and for an unavailable plan', async () => {
  const { view, calls } = panel();
  view.choose('driver.restart');
  const reviewed = view.review();
  calls[0].answer({ ...plan('plan-restart', 'driver.restart'), requires_confirmation: true });
  await reviewed;
  assert.equal(view.applyOff(), true, 'the plan asks for a confirmation');
  view.tick();
  assert.equal(view.applyOff(), false);
  // An apply on its way: the button is off until it answers. This one's outcome is unknown,
  // so the plan stays and the button comes back for the retry.
  const applying = view.apply();
  assert.equal(view.state().busy, true);
  assert.equal(view.applyOff(), true, 'a request is running');
  calls[1].refuse(new TypeError('Failed to fetch'));
  await applying;
  assert.equal(view.state().pending, true);
  assert.equal(view.applyOff(), false, 'the retry can be pressed');
  view.force({ ...plan('plan-restart', 'driver.restart'), available: false });
  assert.equal(view.applyOff(), true, 'an unavailable plan cannot be applied');
});

test('the panel and the library transfer call the tested functions where the page uses them', async () => {
  // A check of the source text, not of a rendered page: the plan, its buttons and the listed
  // requests exist only after the component mounts, which a server render does not do.
  const source = (name: string) =>
    readFile(new URL(`./components/${name}.svelte`, import.meta.url), 'utf8');
  const operations = await source('Operations');
  assert.match(operations, /\n {2}onMount\(restoreReview\);\n/);
  assert.match(operations, /<pre>\{planText\(\)\}<\/pre>/);
  assert.match(
    operations,
    /<button class="primary" disabled=\{applyOff\(\)\} onclick=\{apply\}\s*>\{pending \? 'Reconcile retained operation' : 'Apply reviewed plan'\}<\/button/,
  );
  assert.match(
    operations,
    /<button disabled=\{pending\} onclick=\{\(\) => useCard\(card\)\}>Use its key and id<\/button>/,
  );
  assert.match(await source('LibraryTransfer'), /\n {2}onMount\(restorePending\);\n/);
});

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
