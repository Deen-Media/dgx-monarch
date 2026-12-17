import test from 'node:test';
import assert from 'node:assert/strict';
import { bindingType } from './model.ts';
import { leaveSession, sessionMark } from './sessionScope.ts';
import { componentFunctions } from './renderHarness.js';

// Run the shipped upload handler against a companion that answers when the test says so.
const uploadCode = await componentFunctions('./components/AssetEditor.svelte', ['upload', 'replace']);
function editorView(bound: unknown, hold?: 'reader' | 'mask') {
  const gate = Promise.withResolvers<void>();
  const requests: unknown[] = [];
  const stages: string[] = [];
  let answer!: (receipt: unknown) => void, refuse!: (cause: unknown) => void;
  const view = new Function(
    'bindingType',
    'sessionMark',
    'bound',
    'reply',
    'io',
    `'use strict';
    const TARGET = 'root:5:image';
    const editor = { busy: false, error: '', target: TARGET, mode: 'input', generation: 3,
      name: 'input.png', width: 8, height: 8, receipt: null,
      file: { size: 10, type: 'image/png' } };
    let draft = { workflow: { nodes: [] }, values: { [TARGET]: bound, other: 1 }, parent_artifact_ids: [] };
    let bindings = [{ id: TARGET, schema: { type: 'COMBO', choices: ['old.png'] } }];
    const geometry = { valid: true }, targetAvailable = true, limit = 2 * 1024 * 1024;
    const changeDraft = (change) => { draft = { ...draft, ...change }; };
    if (io.hold === 'mask') editor.mode = 'mask';
    const maskBlob = async () => {
      io.stages.push('mask');
      if (io.hold !== 'mask') throw new Error('no mask in this test');
      await io.gate.promise;
      return { size: 10, type: 'image/png' };
    };
    class FileReader {
      readAsDataURL() {
        io.stages.push('reader');
        this.result = 'data:image/png;base64,AAAA';
        if (io.hold === 'reader') io.gate.promise.then(() => this.onload());
        else queueMicrotask(() => this.onload());
      }
    }
    const client = { request: (path, body) => { io.requests.push({ path, body }); return reply; } };
    ${uploadCode}
    return {
      upload,
      replace,
      clear: () => changeDraft({ values: { ...draft.values, [TARGET]: '' } }),
      type: (value) => changeDraft({ values: { ...draft.values, [TARGET]: value } }),
      edit: () => changeDraft({ values: { ...draft.values, other: 2 } }),
      state: () => ({ bound: draft.values[TARGET], parents: draft.parent_artifact_ids,
        error: editor.error, receipt: editor.receipt, busy: editor.busy,
        choices: bindings[0].schema.choices }),
    };`,
  )(
    bindingType,
    sessionMark,
    bound,
    new Promise((resolve, reject) => ((answer = resolve), (refuse = reject))),
    { hold, gate, requests, stages },
  );
  return { view, answer, refuse, gate, requests, stages };
}
const receipt = { id: 'asset-1', binding_value: 'studio/input.png', width: 8, height: 8 };
const settle = () => new Promise((resolve) => setImmediate(resolve));

for (const stage of ['reader', 'mask'] as const) {
  test(`leaving the session during ${stage} preparation sends no asset`, async () => {
    const { view, answer, gate, requests, stages } = editorView('old.png', stage);
    const uploading = view.upload();
    await settle();
    assert.deepEqual(stages, [stage]);
    assert.deepEqual(requests, []);
    assert.equal(view.state().busy, true);
    leaveSession();
    view.type('new-session.png');
    const expected = { ...view.state(), busy: false };
    // Let a stray request finish too, so the assertion identifies the unwanted send.
    answer(receipt);
    gate.resolve();
    await uploading;
    assert.deepEqual(view.state(), expected);
    assert.deepEqual(requests, []);
  });

  test(`finishing ${stage} preparation in the same session sends the asset once`, async () => {
    const { view, answer, gate, requests, stages } = editorView('old.png', stage);
    const uploading = view.upload();
    await settle();
    assert.deepEqual(stages, [stage]);
    assert.deepEqual(requests, []);
    gate.resolve();
    await settle();
    assert.deepEqual(requests, [
      {
        path: '/assets',
        body: {
          filename: stage === 'mask' ? 'studio-mask.png' : 'input.png',
          media_type: 'image/png',
          data_base64: 'AAAA',
          kind: stage === 'mask' ? 'mask' : 'input',
        },
      },
    ]);
    answer(receipt);
    await uploading;
    assert.equal(view.state().bound, receipt.binding_value);
    assert.equal(view.state().receipt, receipt);
    assert.equal(view.state().busy, false);
  });
}

test('rejecting a file leaves an upload of the unchanged source valid', async () => {
  const { view, answer, requests } = editorView('old.png');
  const uploading = view.upload();
  await settle();
  assert.equal(requests.length, 1);
  await view.replace({ name: 'notes.txt', size: 10, type: 'text/plain' });
  const refusal = 'Choose a PNG, JPEG or WebP image no larger than 2 MiB.';
  assert.equal(view.state().error, refusal);
  answer(receipt);
  await uploading;
  assert.equal(view.state().receipt, receipt);
  assert.equal(view.state().bound, receipt.binding_value);
  assert.equal(view.state().error, refusal);
});

test('an upload that finishes binds its asset to the input it was sent for', async () => {
  const { view, answer } = editorView('old.png');
  const uploading = view.upload();
  await settle();
  // An edit to another input while the upload runs does not stop it.
  view.edit();
  answer(receipt);
  await uploading;
  assert.deepEqual(view.state(), {
    bound: 'studio/input.png',
    parents: ['asset-1'],
    error: '',
    receipt,
    busy: false,
    choices: ['old.png', 'studio/input.png'],
  });
});

for (const [label, change] of [
  ['cleared', (view: ReturnType<typeof editorView>['view']) => view.clear()],
  ['set by hand', (view: ReturnType<typeof editorView>['view']) => view.type('other.png')],
] as const)
  test(`an input ${label} while its upload ran is not set again by the finished upload`, async () => {
    const { view, answer } = editorView('old.png');
    const uploading = view.upload();
    await settle();
    change(view);
    const expected = view.state().bound;
    answer(receipt);
    await uploading;
    const state = view.state();
    assert.equal(state.bound, expected, 'the input keeps what the user did');
    assert.deepEqual(state.parents, []);
    assert.equal(state.receipt, null);
    assert.deepEqual(state.choices, ['old.png']);
    assert.equal(
      state.error,
      'Asset studio/input.png uploaded, but the draft or editor changed. It was not attached; select the intended input and upload again.',
    );
    assert.equal(state.busy, false);
  });

test('an upload that answers, or fails, after its session was let go writes nothing', async () => {
  const untouched = {
    bound: 'old.png',
    parents: [],
    error: '',
    receipt: null,
    busy: false,
    choices: ['old.png'],
  };
  // Disconnect, or another owner token accepted, while the upload is on its way.
  const answered = editorView('old.png');
  const uploading = answered.view.upload();
  await settle();
  assert.equal(answered.requests.length, 1);
  leaveSession();
  answered.answer(receipt);
  await uploading;
  assert.deepEqual(answered.view.state(), untouched, 'no receipt, no binding, no message');
  const failed = editorView('old.png');
  const failing = failed.view.upload();
  await settle();
  assert.equal(failed.requests.length, 1);
  leaveSession();
  failed.refuse(new Error('The companion refused the owner token (HTTP 401).'));
  await failing;
  assert.deepEqual(failed.view.state(), untouched, 'the old session’s failure is not reported');
  // A failure in the session that sent it is still reported.
  const current = editorView('old.png');
  const reporting = current.view.upload();
  await settle();
  current.refuse(new Error('The upload was refused.'));
  await reporting;
  assert.equal(current.view.state().error, 'The upload was refused.');
});
