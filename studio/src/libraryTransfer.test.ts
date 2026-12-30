import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError } from './api.ts';
import * as library from './libraryImport.ts';
import { file, reviewed, transfer } from './libraryTransferFixture.js';

/** Choose library A, review it and tick the confirmation. */
async function confirmedImport() {
  const context = transfer();
  await context.view.read(file('{"records":{"presets":[]}}', 'a.json'));
  const reviewing = context.view.review();
  context.calls[0].answer(reviewed('plan-a'));
  await reviewing;
  context.view.confirm();
  return context;
}

for (const [label, broken] of [
  ['a file that is not JSON', file('{"records":', 'b.json')],
  ['a file too large to read', file('{}', 'b.json', library.LIBRARY_FILE_BYTES + 1)],
  ['a library over the limit', file(`{"pad":"${'x'.repeat(library.LIBRARY_BYTES)}"}`, 'b.json')],
] as const)
  test(`choosing ${label} leaves nothing of the earlier library to import`, async () => {
    const { view, calls } = await confirmedImport();
    await view.read(broken);
    const state = view.state();
    assert.notEqual(state.error, '');
    assert.equal(state.plan, null, 'the earlier plan is gone');
    assert.equal(state.confirmed, false);
    assert.equal(state.document, null);
    assert.equal(state.name, '');
    assert.equal(state.reading, false);
    await view.apply();
    assert.equal(calls.length, 1, 'Import sends nothing');
  });

test('the file choice is cleared after each read, so the same file can be chosen again', async () => {
  const { view } = transfer();
  const input = { files: [file('{"records":', 'a.json')], value: 'C:\\fakepath\\a.json' };
  await view.choose(input);
  assert.match(view.state().error, /JSON/);
  assert.equal(input.value, '');
  // The corrected file, chosen under the same name, is read.
  const again = { files: [file('{"records":{}}', 'a.json')], value: 'C:\\fakepath\\a.json' };
  await view.choose(again);
  assert.equal(again.value, '');
  assert.deepEqual(view.state().document, { records: {} });
  assert.equal(view.state().error, '');
});

test('an earlier file or review that fails late writes no error over the newer source', async () => {
  const { view, calls } = transfer();
  let failRead!: (cause: unknown) => void;
  const slow = {
    name: 'slow.json',
    size: 10,
    text: () => new Promise<string>((_resolve, reject) => (failRead = reject)),
  };
  const first = view.read(slow);
  await view.read(file('{"records":{}}', 'new.json'));
  failRead(new Error('the first file could not be read'));
  await first;
  assert.equal(view.state().error, '');
  assert.equal(view.state().name, 'new.json');
  // A review of the earlier source that fails after another file was chosen is not reported.
  const reviewing = view.review();
  await view.read(file('{"records":{"styles":[]}}', 'newer.json'));
  calls[0].refuse(new ApiError(409, 'The first review failed', 'library_schema'));
  await reviewing;
  assert.equal(view.state().error, '');
  assert.equal(view.state().name, 'newer.json');
});

test('a confirmation during review cannot approve a new list of repairs', async () => {
  const { view, calls, saved } = await confirmedImport();
  const reviewing = view.review();
  assert.equal(view.state().busy, true);
  assert.equal(view.state().confirmed, false);
  view.confirm();
  const changed = {
    ...reviewed('plan-b'),
    repair_list: [{ artifact_id: 'missing', reason: 'source_artifact_missing' }],
  };
  calls[1].answer(changed);
  await reviewing;
  assert.deepEqual(view.state().plan, changed);
  const premature = view.apply();
  assert.equal(calls.length, 2, 'only the two reviews were sent');
  await premature;
  assert.equal(view.state().confirmed, false);
  assert.equal(saved.size, 0);
  view.confirm();
  const applying = view.apply();
  assert.equal(calls[2].path, '/library/import');
  assert.equal(calls[2].body?.preview_id, changed.id);
  assert.equal(calls[2].body?.digest, changed.digest);
  assert.equal(calls[2].body?.idempotency_key, 'import-key-2');
  calls[2].refuse(new ApiError(502, 'unknown outcome'));
  await applying;
  const retry = view.apply();
  assert.deepEqual(calls[3].body, calls[2].body);
  calls[3].answer({ id: 'receipt', imported: 1, repair_list: changed.repair_list });
  await retry;
  assert.match(view.state().notice, /1 unresolved source references/);
});

test('a failed second review leaves no earlier plan to confirm', async () => {
  const { view, calls } = await confirmedImport();
  const reviewing = view.review();
  calls[1].refuse(new Error('review unavailable'));
  await reviewing;
  assert.match(view.state().error, /review unavailable/);
  assert.equal(view.state().plan, null);
  view.confirm();
  const applying = view.apply();
  assert.equal(calls.length, 2);
  await applying;
});

test('a late successful review cannot replace a newer file or enable its import', async () => {
  const { view, calls } = await confirmedImport();
  const reviewing = view.review();
  await view.read(file('{"records":{"styles":[]}}', 'new.json'));
  calls[1].answer(reviewed('late'));
  await reviewing;
  assert.equal(view.state().name, 'new.json');
  assert.equal(view.state().plan, null);
  assert.equal(view.state().confirmed, false);
  assert.equal(view.state().busy, false);
});

test('Import sends nothing while a review or another import is in flight', async () => {
  for (const action of ['review', 'apply']) {
    const { view, calls } = await confirmedImport();
    const running = view[action]();
    view.confirm();
    const duplicate = view.apply();
    assert.equal(calls.length, 2, action);
    calls[1].answer(
      action === 'review' ? reviewed('new') : { id: 'ok', imported: 1, repair_list: [] },
    );
    await Promise.all([running, duplicate]);
  }
});

test('a second review waits for the first and a new file cannot replace an active import', async () => {
  const { view, calls, saved } = await confirmedImport();
  const reviewing = view.review();
  const duplicate = view.review();
  assert.equal(calls.length, 2);
  assert.equal(view.state().plan, null);
  calls[1].answer(reviewed('second'));
  await Promise.all([reviewing, duplicate]);
  view.confirm();
  const applying = view.apply();
  const identity = saved.get('pending');
  await view.read(file('{"records":{"styles":[]}}', 'other.json'));
  assert.equal(view.state().name, 'a.json');
  assert.equal(view.state().plan.id, 'second');
  assert.equal(saved.get('pending'), identity);
  calls[2].refuse(new Error('no answer'));
  await applying;
  assert.equal(view.state().uncertain, true);
  assert.equal(saved.get('pending'), identity);
});

test('a refused import takes its plan and tick with it, so Import is off until a new review', async () => {
  const { view, calls, saved } = await confirmedImport();
  const applying = view.apply();
  assert.ok(saved.has('pending'));
  calls[1].refuse(new ApiError(409, 'The reviewed plan expired', 'library_preview'));
  await applying;
  const state = view.state();
  assert.match(state.error, /Review the import again before retrying\.$/);
  assert.equal(state.uncertain, false);
  assert.equal(state.plan, null);
  assert.equal(state.confirmed, false);
  assert.deepEqual(state.document, { records: { presets: [] } }, 'the file stays for a new review');
  assert.equal(saved.has('pending'), false);
  await view.apply();
  assert.equal(calls.length, 2, 'a second click sends nothing');
});

const conflict = (id: string, revision: number) => ({
  ...reviewed(id),
  ready: false,
  conflicts: [
    { key: 'presets:p1', kind: 'presets', id: 'p1', revision, current: {}, incoming: {} },
  ],
});
const changed = () => new ApiError(409, 'Conflict resolution is stale', 'revision_conflict');
const sent = (call: { body?: Record<string, unknown> }) => call.body?.choices;

test('an import refused over a changed record asks for each choice anew at the next review', async () => {
  const { view, calls } = transfer();
  await view.read(file('{"records":{"presets":[]}}', 'a.json'));
  let step = view.review();
  calls[0].answer(conflict('plan-a', 3));
  await step;
  view.resolve('presets:p1', 'replace', 3);
  step = view.review();
  assert.deepEqual(sent(calls[1]), { 'presets:p1': { action: 'replace', revision: 3 } });
  calls[1].answer(reviewed('plan-b'));
  await step;
  view.confirm();
  step = view.apply();
  calls[2].refuse(changed());
  await step;
  assert.match(view.state().error, /Review the import again/);
  step = view.review();
  assert.deepEqual(sent(calls[3]), {}, 'the old revision is not sent again');
  calls[3].answer(conflict('plan-c', 4));
  await step;
  assert.equal(view.state().error, '');
  assert.equal(view.state().plan.conflicts[0].revision, 4);
});

test('a conflict set back to the blank option sends no choice at the next review', async () => {
  const { view, calls } = await confirmedImport();
  view.resolve('presets:p1', 'skip', 3);
  view.resolve('styles:s1', 'replace', 2);
  view.confirm();
  view.resolve('presets:p1', '', 3);
  assert.equal(view.state().confirmed, false);
  const reviewing = view.review();
  assert.deepEqual(sent(calls[1]), { 'styles:s1': { action: 'replace', revision: 2 } });
  calls[1].answer(conflict('plan-b', 3));
  await reviewing;
  assert.equal(view.state().plan.conflicts.length, 1, 'the conflict is offered again');
});

test('an import refused for another reason keeps the choices that were made', async () => {
  const { view, calls } = await confirmedImport();
  view.resolve('presets:p1', 'skip', 3);
  view.confirm();
  const applying = view.apply();
  calls[1].refuse(new ApiError(409, 'The reviewed plan expired', 'library_preview'));
  await applying;
  assert.deepEqual(view.state().choices, { 'presets:p1': { action: 'skip', revision: 3 } });
});

test('a review refused over a changed record is made again without the choices, once', async () => {
  const answered = [
    () => conflict('plan-b', 4),
    () => {
      throw changed();
    },
  ];
  for (const [index, second] of answered.entries()) {
    const { view, calls } = await confirmedImport();
    view.resolve('presets:p1', 'replace', 3);
    const reviewing = view.review();
    calls[1].refuse(changed());
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(sent(calls[2]), {});
    try {
      calls[2].answer(second());
    } catch (cause) {
      calls[2].refuse(cause);
    }
    await reviewing;
    const state = view.state();
    assert.equal(calls.length, 3, 'never a third time');
    assert.deepEqual(state.choices, {});
    assert.equal(state.busy, false);
    if (index) assert.match(state.error, /stale/);
    else {
      assert.equal(state.error, '');
      assert.equal(state.notice, library.CHOOSE_AGAIN);
      assert.equal(state.plan.conflicts[0].revision, 4);
    }
  }
});

test('a download that works takes the message of a failed one away, but not that of an open import', async () => {
  const { view, calls, exported } = transfer();
  let step = view.download(false);
  calls[0].refuse(new Error('no answer'));
  await step;
  assert.match(view.state().error, /no answer/);
  step = view.download(false);
  calls[1].answer({ records: {} });
  await step;
  assert.equal(exported.length, 1);
  assert.equal(view.state().error, '');
  const open = await confirmedImport();
  step = open.view.apply();
  open.calls[1].refuse(new Error('no answer'));
  await step;
  step = open.view.download(false);
  open.calls[2].answer({ records: {} });
  await step;
  assert.match(open.view.state().error, /Retry uses the same import identity/);
});

test('the notice of an earlier import does not stay beside the next file', async () => {
  for (const next of [file('{"records":{}}', 'b.json'), file('{"records":', 'b.json')]) {
    const { view, calls } = await confirmedImport();
    const applying = view.apply();
    calls[1].answer({ id: 'receipt', imported: 1, repair_list: [] });
    await applying;
    assert.match(view.state().notice, /^1 records imported/);
    await view.read(next);
    assert.equal(view.state().notice, '');
  }
});

test('an import whose outcome is unknown keeps its plan and identity for the retry', async () => {
  const { view, calls, saved } = await confirmedImport();
  const applying = view.apply();
  calls[1].refuse(new ApiError(502, 'no answer'));
  await applying;
  assert.equal(view.state().uncertain, true);
  assert.equal(view.state().plan.id, 'plan-a');
  assert.ok(saved.has('pending'));
  assert.equal(calls[1].body?.idempotency_key, 'import-key-1');
  const again = view.apply();
  assert.deepEqual(calls[2].body, calls[1].body);
  calls[2].answer({ id: 'receipt', imported: 1, repair_list: [] });
  await again;
  assert.match(view.state().notice, /^1 records imported/);
});
