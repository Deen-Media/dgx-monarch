import test from 'node:test';
import assert from 'node:assert/strict';
import { numberBoxBlocker } from './numberField.ts';
import { componentFunctions } from './renderHarness.js';

// A number box that shows an unfinished number holds the button that would send the stored one.
// These tests run the shipped handlers of each box into the shipped receiver of its reason.
const generation = await componentFunctions('./views/Generation.svelte', [
  'setControlUnsettled',
  'controlKeyLive',
]);
/** Create's side: the reasons that hold Generate, for the controls that are still on the page. */
function create(live: { bindings?: string[]; durations?: string[]; loras?: number }) {
  return new Function(
    'live',
    `'use strict';
    let unsettledControls = {};
    const draft = { lora_stack: Array(live.loras ?? 0).fill({}) },
      liveBindingIds = new Set(live.bindings), liveDurationKeys = new Set(live.durations);
    ${generation}
    return { hold: setControlUnsettled,
      held: () => Object.entries(unsettledControls).filter(([key]) => controlKeyLive(key)) };`,
  )(live) as { hold: Hold; held: () => [string, string][] };
}
const operations = await componentFunctions('./components/Operations.svelte', ['setUnsettled']);
/** Operations' side: the reasons that hold Review and Apply. */
const operationsPanel = () =>
  new Function(
    `'use strict'; let unsettled = {}; ${operations}
    return { hold: setUnsettled, held: () => Object.entries(unsettled) };`,
  )() as ReturnType<typeof create>;
type Hold = (key: string, reason: string | null) => void;
type Box = { state: (text: string | null, left: boolean) => void; note: () => string | null };

/** One component's handler over plain state. */
async function box(path: string, handler: string, state: string, call: string, note: string) {
  const code = await componentFunctions(path, [handler]);
  return (onunsettled: Hold) =>
    new Function(
      'onunsettled',
      'numberBoxBlocker',
      `'use strict'; ${state} ${code}
      return { state: (text, left) => ${call}, note: () => ${note} };`,
    )(onunsettled, numberBoxBlocker) as Box;
}
const duration = (fps: number) =>
  `const key = 'clip', heldFrames = 17, heldSeconds = 1, rate = { fps: ${fps} };
  let framesShown = null, framesLeft = null, secondsShown = null, secondsLeft = null;`;
const DURATION = './components/DurationControl.svelte';
const boxes = [
  {
    key: 'duration:clip:frames',
    says: /^Frames shows 1e, while the draft holds 17\./,
    make: await box(
      DURATION,
      'onFramesState',
      duration(16),
      'onFramesState(text, left)',
      'framesLeft',
    ),
    receiver: () => create({ durations: ['clip'] }),
  },
  {
    key: 'duration:clip:seconds',
    says: /^Seconds shows 1e, while the draft holds 1\./,
    make: await box(
      DURATION,
      'onSecondsState',
      duration(16),
      'onSecondsState(text, left)',
      'secondsLeft',
    ),
    receiver: () => create({ durations: ['clip'] }),
  },
  {
    key: 'lora:row-1:model',
    says: /^a\.safetensors model strength shows 1e, while the draft holds 0\.8\./,
    make: await box(
      './components/LoraStack.svelte',
      'setBox',
      'let shown = {}, leftText = {};',
      "setBox('row-1:model', 'a.safetensors model strength', 0.8, text, left)",
      "leftText['row-1:model'] ?? null",
    ),
    receiver: () => create({ loras: 1 }),
  },
  {
    key: 'layout:main:6:text:order',
    says: /^Prompt order shows 1e, while the draft holds 3\./,
    make: await box(
      './components/WorkflowLayout.svelte',
      'onOrderState',
      'let orderShown = {}, orderLeft = {};',
      "onOrderState('main:6:text', 'Prompt order', 3, text, left)",
      "orderLeft['main:6:text'] ?? null",
    ),
    receiver: () => create({ bindings: ['main:6:text'] }),
  },
  {
    key: 'hosts:row-2:gpus',
    says: /^Host 2 GPUs shows 1e, while the draft holds 1\. Enter a whole number from 1 to/,
    make: await box(
      './components/OperationField.svelte',
      'onGpuState',
      "const field = { name: 'hosts' }; let gpuShown = {}, gpuLeft = {};",
      "onGpuState('row-2', 1, 1, text, left)",
      "gpuLeft['row-2'] ?? null",
    ),
    receiver: operationsPanel,
  },
];

for (const { key, says, make, receiver } of boxes)
  test(`an unfinished number in ${key} holds the button until it is settled`, () => {
    const page = receiver();
    const view = make(page.hold);
    view.state('1e', false);
    assert.deepEqual(
      page.held().map(([held]) => held),
      [key],
    );
    assert.match(page.held()[0][1], says);
    // The box is left with that text: the stored number stands again, and a note says so.
    view.state(null, true);
    assert.deepEqual(page.held(), []);
    assert.equal(view.note(), '1e');
    // Typing again takes the note away, and a finished number holds nothing.
    view.state('1e2', false);
    assert.equal(view.note(), null);
    assert.equal(page.held().length, 1);
    view.state(null, false);
    assert.deepEqual(page.held(), []);
  });

test('a box that has left the page holds Generate no longer', () => {
  for (const key of ['duration:clip:frames', 'lora:row-1:model', 'layout:main:6:text:order']) {
    const page = create({ bindings: ['other'], durations: ['other'], loras: 0 });
    page.hold(key, 'unfinished');
    assert.deepEqual(page.held(), [], key);
  }
});

test('the Seconds box holds nothing while the clip has no one frame rate', async () => {
  const page = create({ durations: ['clip'] });
  const make = await box(
    DURATION,
    'onSecondsState',
    duration(0),
    'onSecondsState(text, left)',
    'secondsLeft',
  );
  make(page.hold).state('1e', false);
  assert.deepEqual(page.held(), []);
});
