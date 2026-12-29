import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { numberBoxBlocker, numberBoxNote, numberField } from './numberField.ts';
import { snapFrames, setDuration, type DurationGroup } from './frameCounts.ts';
import { emptyDraft } from './model.ts';
import { renderComponent } from './renderHarness.js';
import { StudioClient } from './api.ts';
import { panel as operationsPanel, plan as operationPlan } from './operationsFixture.js';
import {
  appendRowKey,
  createRowKeyState,
  dropKeysFromMap,
  moveRowKey,
  removeRowKey,
  replaceRowIdentity,
  rowKeyAt,
  syncRowKeys,
} from './rowBoxState.ts';

function makeBox(value = '', disabled = false) {
  const listeners = new Map<string, Set<() => void>>();
  const node = {
    value,
    disabled,
    validity: { badInput: false },
    ownerDocument: { activeElement: null as unknown },
    addEventListener(type: string, fn: () => void) {
      let set = listeners.get(type);
      if (!set) listeners.set(type, (set = new Set()));
      set.add(fn);
    },
    removeEventListener(type: string, fn: () => void) {
      listeners.get(type)?.delete(fn);
      if (listeners.get(type)?.size === 0) listeners.delete(type);
    },
  };
  const fire = (type: string) => {
    for (const fn of [...(listeners.get(type) ?? [])]) fn();
  };
  return {
    node,
    listeners,
    focus() {
      node.ownerDocument.activeElement = node;
      fire('focus');
    },
    input(text: string, badInput = false) {
      node.value = text;
      node.validity.badInput = badInput;
      fire('input');
    },
    change(text: string, badInput = false) {
      node.value = text;
      node.validity.badInput = badInput;
      fire('change');
    },
    blur() {
      node.ownerDocument.activeElement = null;
      fire('blur');
    },
  };
}

test('change-event number boxes report unsettled typed text without committing early and clean up listeners', () => {
  const box = makeBox();
  const committed: Array<number | null> = [];
  const states: Array<[string | null, boolean]> = [];
  const action = numberField(box.node, {
    value: 17,
    commit: (next) => committed.push(next),
    integer: 'exact',
    event: 'change',
    unsettled: (text, left) => states.push([text, left]),
  });

  box.focus();
  // Partial exponent, rounded fraction, clear, and mid-typing digits do not commit on input,
  // yet immediately mark the box unsettled so submission waits.
  box.input('', true);
  assert.deepEqual(committed, []);
  assert.deepEqual(states.at(-1), ['', false]);

  box.input('4.9999999999999999');
  assert.deepEqual(committed, []);
  assert.deepEqual(states.at(-1), ['4.9999999999999999', false]);

  box.input('');
  assert.deepEqual(committed, []);
  assert.deepEqual(states.at(-1), ['', false]);

  box.input('2');
  assert.deepEqual(committed, []);
  assert.deepEqual(states.at(-1), ['2', false]);

  // Leaving with an invalid rounded fraction restores the stored count and notifies left=true.
  box.input('4.9999999999999999');
  box.change('4.9999999999999999');
  assert.deepEqual(committed, []);
  box.blur();
  assert.equal(box.node.value, '17');
  assert.deepEqual(states.at(-1), [null, true]);

  // A valid whole number commits on change, clearing unsettled state before blur.
  box.focus();
  box.input('25');
  assert.deepEqual(committed, []);
  box.change('25');
  assert.deepEqual(committed, [25]);
  assert.deepEqual(states.at(-1), [null, false]);
  box.blur();
  assert.deepEqual(states.at(-1), [null, true]);

  action.destroy();
  assert.equal(box.listeners.size, 0);
});

test('duration snapping preserves documented grid rounding while unsettled edits warn on blur', async () => {
  const group: DurationGroup = {
    key: 'video',
    family: 'Wan',
    clip: '',
    min: 1,
    max: 121,
    grid: { base: 1, step: 4 },
    members: [
      {
        binding: { id: 'root:1:length', node_id: '1', input_name: 'length', type: 'INT' },
        node: '1',
        role: 'latent',
        input: 'length',
      } as any,
    ],
    rate: { fps: 16, reason: '' },
  };
  assert.equal(snapFrames(group, 10), 9);
  const updated = setDuration(group, snapFrames(group, 10), { 'root:1:length': 17 });
  assert.equal(updated['root:1:length'], 9);

  // Verify DurationControl wires exact integer frames, non-negative seconds, and unsettled reporting.
  const source = readFileSync(new URL('./components/DurationControl.svelte', import.meta.url), 'utf8');
  assert.match(source, /integer:\s*'exact'/);
  assert.match(source, /unsettled:\s*onFramesState/);
  assert.match(source, /unsettled:\s*onSecondsState/);

  // Drive the reactive action.update() cycle with focus retained after snapping 10 to 9.
  const box = makeBox();
  const committed: number[] = [];
  let currentValue = 17;
  let updateCalls = 0;
  let shown: string | null = null;
  let leftText: string | null = null;
  const makeOpts = (value: number) => ({
    value,
    commit: (count: number | null) => {
      if (count !== null) {
        const snapped = snapFrames(group, count);
        committed.push(snapped);
        if (snapped !== currentValue) {
          currentValue = snapped;
          updateCalls += 1;
          action.update(makeOpts(currentValue));
        }
      }
    },
    integer: 'exact' as const,
    event: 'change' as const,
    unsettled: (text: string | null, left: boolean) => {
      if (left) leftText = shown;
      else if (text !== null) leftText = null;
      shown = text;
    },
  });
  const action = numberField(box.node, makeOpts(currentValue));
  box.focus();
  box.input('10');
  assert.equal(shown, '10');
  box.change('10');
  assert.deepEqual(committed, [9]);
  assert.equal(updateCalls, 1);
  assert.equal(box.node.value, '9');
  assert.equal(shown, null);
  box.blur();
  // Reactive update after snapping while focused must not recreate a blocker or blur note.
  assert.equal(leftText, null);

  // Snapping back to the same stored count (9 to 10 to 9) skips update() and settles via microtask.
  box.focus();
  box.input('10');
  assert.equal(shown, '10');
  box.change('10');
  assert.equal(updateCalls, 1);
  assert.equal(box.node.value, '10');
  await Promise.resolve();
  assert.equal(box.node.value, '9');
  assert.equal(shown, null);
  box.blur();
  assert.equal(leftText, null);

  // Typing a rounded fraction leaves a clear rejection note on blur.
  box.focus();
  box.input('4.9999999999999999');
  box.change('4.9999999999999999');
  box.blur();
  assert.equal(leftText, '4.9999999999999999');
  assert.match(numberBoxNote('Frames', leftText, 9), /did not take 4\.9999999999999999: keeping 9/);
  action.destroy();

  // Disabled Seconds box showing null (e.g. disagreeing frame rates) must never report unsettled.
  const disabledSeconds = makeBox('', true);
  const secStates: Array<[string | null, boolean]> = [];
  const secAction = numberField(disabledSeconds.node, {
    value: null,
    commit() {},
    min: 0,
    event: 'change',
    unsettled: (text, left) => secStates.push([text, left]),
  });
  secAction.update({
    value: null,
    commit() {},
    min: 0,
    event: 'change',
    unsettled: (text, left) => secStates.push([text, left]),
  });
  assert.deepEqual(secStates, [[null, false]]);
  secAction.destroy();

  // Disagreeing blank Frames box (value: null, empty display) must not block without an edit.
  const blankFrames = makeBox('', false);
  const blankStates: Array<[string | null, boolean]> = [];
  const blankAction = numberField(blankFrames.node, {
    value: null,
    commit() {},
    integer: 'exact',
    event: 'change',
    unsettled: (text, left) => blankStates.push([text, left]),
  });
  blankAction.update({
    value: null,
    commit() {},
    integer: 'exact',
    event: 'change',
    unsettled: (text, left) => blankStates.push([text, left]),
  });
  assert.deepEqual(blankStates, [[null, false]]);
  blankAction.destroy();
});

test('a Duration box over two different counts names both, not an empty draft', () => {
  assert.equal(
    numberBoxBlocker('Frames', '13', '141 and 124', true),
    'Frames shows 13, while the draft holds 141 and 124. Enter a whole number within the browser safe integer range, or leave the box to keep the stored value.',
  );
  assert.equal(numberBoxNote('Frames', '13', '141 and 124'), 'Frames did not take 13: keeping 141 and 124.');
  assert.match(numberBoxNote('Frames', '13', 124), /: keeping 124, as the box now shows\.$/);
  assert.match(numberBoxNote('Frames', '13', null), /: keeping empty, as the box now shows\.$/);
  const source = readFileSync(new URL('./components/DurationControl.svelte', import.meta.url), 'utf8');
  for (const box of ['Frames', 'Seconds'])
    assert.equal(source.match(new RegExp(`numberBox\\w+\\('${box}', \\w+, held${box}\\b`, 'g'))?.length, 3);
});

test('LoraStack, OperationField, Operations, WorkflowLayout and Generation wire unsettled guards and render cleanly', async () => {
  const loraSrc = readFileSync(new URL('./components/LoraStack.svelte', import.meta.url), 'utf8');
  assert.match(loraSrc, /setBox\(modelKey,/);
  assert.match(loraSrc, /setBox\(clipKey,/);
  assert.match(loraSrc, /draft\.lora_stack\[idx\]\.enabled === false/);
  assert.match(loraSrc, /checked=\{lora\.enabled !== false\}/);

  const opFieldSrc = readFileSync(new URL('./components/OperationField.svelte', import.meta.url), 'utf8');
  assert.match(opFieldSrc, /integer:\s*'exact'/);
  assert.match(opFieldSrc, /min:\s*1/);
  assert.match(opFieldSrc, /unsettled:\s*\(text,\s*left\)\s*=>\s*onGpuState\(rowKey,\s*i,\s*host\.gpus,\s*text,\s*left\)/);
  assert.match(opFieldSrc, /onunsettled=\{\(reason\)\s*=>\s*onunsettled\?\.\(field\.name,\s*reason\)\}/);
  assert.match(opFieldSrc, /#each hosts as host, i \(rowKeyAt\(rows, i\)\)/);

  const opsSrc = readFileSync(new URL('./components/Operations.svelte', import.meta.url), 'utf8');
  assert.match(opsSrc, /Object\.keys\(unsettled\)\.length > 0/);
  assert.match(opsSrc, /unsettledReasons\.length > 0/);
  assert.match(opsSrc, /onunsettled=\{setUnsettled\}/);

  const layoutSrc = readFileSync(new URL('./components/WorkflowLayout.svelte', import.meta.url), 'utf8');
  assert.match(layoutSrc, /#each bindings as binding \(binding\.id\)/);
  assert.match(layoutSrc, /onOrderState\(binding\.id,\s*orderLabel,\s*binding\.order,\s*text,\s*left\)/);
  assert.match(layoutSrc, /disabled=\{orderBlocked\}/);

  const genSrc = readFileSync(new URL('./views/Generation.svelte', import.meta.url), 'utf8');
  assert.match(genSrc, /onunsettled=\{setControlUnsettled\}/);
  assert.match(genSrc, /!!controlIssues\.length/);

  // Verify blocker and note wording for min-bounded integer (Host GPUs), non-negative float (Seconds), and strengths.
  assert.match(
    numberBoxBlocker('Host 1 GPUs', '0', 1, true, 1),
    /a whole number from 1 to 9007199254740991/,
  );
  assert.match(numberBoxBlocker('Seconds', '-1', 2, false, 0), /a finite number of 0 or above/);
  assert.match(
    numberBoxNote('style.safetensors model strength', '', 0.8),
    /held no finished number when it was left: keeping 0\.8/,
  );

  // Server-render each updated component to prove templates compile and render cleanly.
  const loraHtml = await renderComponent('./components/LoraStack.svelte', {
    draft: {
      ...emptyDraft(),
      lora_stack: [{ name: 'style.safetensors', enabled: true, model_strength: 0.8, clip_strength: 0.5 }],
    },
    catalog: { loras: [] },
    connections: [],
    changeDraft() {},
  });
  assert.match(loraHtml, /Model strength/);
  assert.match(loraHtml, /Text strength/);

  const opFieldHtml = await renderComponent('./components/OperationField.svelte', {
    field: { name: 'hosts', type: 'HOSTS', required: true },
    value: [{ name: 'spark-2', fabric_ip: '198.51.100.2', gpus: 1 }],
    onchange() {},
  });
  assert.match(opFieldHtml, /Host 1/);
  assert.match(opFieldHtml, /GPUs/);

  const layoutHtml = await renderComponent('./components/WorkflowLayout.svelte', {
    draft: emptyDraft(),
    bindings: [{ id: 'root:1:seed', node_id: '1', input_name: 'seed', type: 'INT', order: 2 }],
    rawWorkflow: '{}',
    changeDraft() {},
    inspect: async () => {},
    fail() {},
  });
  assert.match(layoutHtml, /Order/);
  assert.match(layoutHtml, /Validate edited workflow/);

  const opsHtml = await renderComponent('./components/Operations.svelte', {
    client: new StudioClient('tok'),
    capabilities: {
      operations: [
        {
          id: 'update',
          label: 'Update',
          available: true,
          parameters: [{ name: 'hosts', type: 'HOSTS', required: true }],
        },
      ],
    },
    operations: [],
    onrefresh() {},
  });
  assert.match(opsHtml, /Review operation/);
});

test('Operations refuses review and apply while any numeric box is unsettled and clears on switch', async () => {
  const { view, calls } = operationsPanel();
  view.choose('reap.apply');
  view.setUnsettled('grace_s', 'grace_s holds "abc": enter a finite number or leave the box.');
  await view.review();
  assert.equal(calls.length, 0);

  // Clear unsettled, review a plan, then mark unsettled again: apply must stay off and send nothing.
  view.setUnsettled('grace_s', null);
  const pending = view.review();
  assert.equal(calls.length, 1);
  calls[0].answer(operationPlan('p1', 'reap.apply', { grace_s: 30 }));
  await pending;
  assert.equal(view.applyOff(), false);
  view.setUnsettled('grace_s', 'grace_s holds "99999999999999999": enter a whole number.');
  assert.equal(view.applyOff(), true);
  await view.apply();
  assert.equal(calls.length, 1);

  // Switching to another operation clears unsettled state.
  view.open({ id: 'req-2', action: 'driver.restart' });
  assert.deepEqual(view.state().unsettled, {});
});

test('row-keyed box state prevents blur notes and pending edits from migrating across rows', () => {
  // Start with two LoRAs; reject a value on the first row, then remove it.
  let rows = syncRowKeys(createRowKeyState(), ['a\0first.safetensors', 'b\0second.safetensors']).state;
  const firstKey = rowKeyAt(rows, 0);
  const secondKey = rowKeyAt(rows, 1);
  assert.notEqual(firstKey, secondKey);
  let leftText: Record<string, string> = { [`${firstKey}:model`]: 'abc' };
  let shown: Record<string, string> = { [`${secondKey}:model`]: '1e' };

  const removed = removeRowKey(rows, 0, ['b\0second.safetensors']);
  rows = removed.state;
  leftText = dropKeysFromMap(leftText, [removed.removed]).next;
  shown = dropKeysFromMap(shown, [removed.removed]).next;
  // Surviving second row keeps its own key and inherits zero rejection notes from the removed row.
  assert.equal(rowKeyAt(rows, 0), secondKey);
  assert.deepEqual(leftText, {});
  assert.equal(shown[`${secondKey}:model`], '1e');

  // Reordering keeps each row's key attached to the same item.
  rows = syncRowKeys(rows, ['b\0second.safetensors', 'c\0third.safetensors']).state;
  const thirdKey = rowKeyAt(rows, 1);
  rows = moveRowKey(rows, 0, 1, ['c\0third.safetensors', 'b\0second.safetensors']);
  assert.equal(rowKeyAt(rows, 0), thirdKey);
  assert.equal(rowKeyAt(rows, 1), secondKey);

  // External replacement (such as Undo) drops stale keys for replaced slots.
  const replaced = syncRowKeys(rows, ['x\0other.safetensors', 'b\0second.safetensors']);
  assert.deepEqual(replaced.dropped, [thirdKey]);
  assert.notEqual(rowKeyAt(replaced.state, 0), thirdKey);
  assert.equal(rowKeyAt(replaced.state, 1), secondKey);

  // Removing row 0 and appending another row before sync must produce distinct keys (never duplicate r1).
  let two = syncRowKeys(createRowKeyState(), ['a', 'b']).state;
  const afterRemove = removeRowKey(two, 0, ['b']).state;
  assert.equal(rowKeyAt(afterRemove, 0), 'r1');
  assert.equal(rowKeyAt(afterRemove, 1), 'r2');
  const afterAppend = appendRowKey(afterRemove, 'c');
  assert.deepEqual(afterAppend.keys, ['r1', 'r2']);
  assert.equal(new Set(afterAppend.keys).size, 2);

  // Same-length external host replacement drops stale row keys while in-place edits keep the key.
  let hosts = syncRowKeys(createRowKeyState(), ['spark-1\u0000198.51.100.1\u00001\u0000\u0000', 'spark-2\u0000198.51.100.2\u00001\u0000\u0000']).state;
  const h0 = rowKeyAt(hosts, 0);
  const h1 = rowKeyAt(hosts, 1);
  hosts = replaceRowIdentity(hosts, 0, 'spark-1\u0000198.51.100.1\u00002\u0000\u0000');
  assert.equal(rowKeyAt(hosts, 0), h0);
  const swappedHosts = syncRowKeys(hosts, ['spark-2\u0000198.51.100.2\u00001\u0000\u0000', 'spark-1\u0000198.51.100.1\u00002\u0000\u0000']);
  assert.deepEqual(swappedHosts.dropped, [h0, h1]);
  assert.notEqual(rowKeyAt(swappedHosts.state, 0), h0);
  assert.notEqual(rowKeyAt(swappedHosts.state, 1), h1);
});
