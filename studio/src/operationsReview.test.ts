import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validOperation } from './sessionRecovery.ts';
import { OPTIONS, panel, plan, settle } from './operationsFixture.js';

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

test('another operation starts without the message of the last one', async () => {
  for (const go of ['list', 'request']) {
    const { view, calls } = panel();
    const next = () =>
      go === 'list'
        ? view.choose('driver.restart')
        : view.open({ id: 'r2', action: 'driver.restart', parameters: {} });
    view.choose('reap.apply');
    const reviewing = view.review();
    calls[0].refuse(new Error('A Worker is busy.'));
    await reviewing;
    assert.match(view.state().error, /A Worker is busy/);
    next();
    assert.equal(view.state().error, '', go);
    // What the browser's storage said belongs to no operation and stays.
    view.choose('reap.apply');
    view.warn('The saved review could not be removed.');
    next();
    assert.match(view.state().error, /saved review/);
  }
});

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
  assert.match(operations, /<PlanChanges plan=\{preview\} \/>\s*<pre>\{planText\(\)\}<\/pre>/);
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

test('a review waits as long as the hosts need, and says what it waits for', async () => {
  const { view, calls } = panel();
  view.choose('driver.restart');
  const reviewing = view.review();
  assert.deepEqual([calls[0].path, calls[0].limit], ['/operations/preview', 0]);
  // One press at a time: a second review would meet the first one's lock on the host.
  void view.review();
  assert.equal(calls.length, 1);
  calls[0].answer(plan('one', 'driver.restart'));
  await reviewing;
  void view.apply();
  await settle();
  // The companion accepts an apply at once and runs it on its own, so the usual limit stays.
  assert.deepEqual([calls[1].path, calls[1].limit], ['/operations/one/apply', undefined]);
  const panelSource = await readFile(
    new URL('./components/Operations.svelte', import.meta.url),
    'utf8',
  );
  const [, waiting] = panelSource.match(/\{#if busy && !pending\}<p role="status">([^<]*)<\/p>/)!;
  assert.match(
    waiting.replace(/\s+/g, ' '),
    /can take minutes\. Stay on this page: Studio can apply/,
  );
});
