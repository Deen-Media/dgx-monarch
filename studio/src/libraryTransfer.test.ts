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
  const changed = { ...reviewed('plan-b'), repair_list: [{ id: 'missing-source' }] };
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
    calls[1].answer(action === 'review' ? reviewed('new') : { id: 'ok', imported: 1, repair_list: [] });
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
