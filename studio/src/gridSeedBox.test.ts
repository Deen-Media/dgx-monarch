import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { componentFunctions } from './renderHarness.js';
import * as gridState from './gridState.ts';
import { GridReviewGuard } from './gridReview.ts';
import { numberField } from './numberField.ts';

// The grid's Base seed box takes each whole number as it is typed and keeps the typed text while
// it has focus. The page never sends a seed other than the one it shows: while the box shows
// another text the page names it and holds the request back.

/** A stand-in Base seed box, wired as the grid definition wires it: `type` is one keystroke's text. */
function seedBox(start: number | null, { late = false, nullable = false } = {}) {
  const listeners = new Map<string, () => void>();
  const node = {
    value: String(start ?? ''),
    validity: { badInput: false },
    ownerDocument: { activeElement: null as unknown },
    addEventListener: (type: string, listener: () => void) => void listeners.set(type, listener),
    removeEventListener: (type: string) => void listeners.delete(type),
  };
  const state = { held: start, told: null as string | null, left: null as string | null };
  // As the definition's seedShown: a text the box was left with is kept until the next report.
  const restored: string[] = [];
  const tell = (text: string | null, left: boolean) => {
    if (left) restored.push(node.value);
    [state.left, state.told] = [left ? state.told : null, text];
  };
  const options = () => ({
    value: state.held,
    integer: 'exact' as const,
    min: 0,
    nullable,
    // The page hands the box its new options after the keystroke's handler has returned.
    commit: (value: number | null) => (value !== null || nullable) && store(value, !late),
    unsettled: tell,
  });
  /** Store a seed, as a keystroke the box takes does, or as another part of the page does. */
  const store = (value: number | null, shown = true) => {
    state.held = value;
    if (shown) action.update(options());
  };
  const action = numberField(node, options());
  const fire = (type: string) => listeners.get(type)?.();
  const type = (text: string, reported = true) => {
    // A browser reports "" with badInput for an entry it cannot read as a number, such as "1e".
    [node.value, node.validity.badInput] = [reported ? text : '', !reported];
    fire('input');
  };
  /** What the box shows, the seed the grid holds, the text the page names, and the text left. */
  const read = () => [node.value, state.held, state.told, state.left];
  const [focus, blur] = [() => fire('focus'), () => fire('blur')];
  return { type, read, focus, blur, store, restored, destroy: () => action.destroy() };
}
const SEED_BOX_TAKES =
  'The box takes a whole number from 0 to 9007199254740991: type one, or leave the box to see the seed in use.';

const prepareCode = await componentFunctions('./views/Grids.svelte', [
  'prepare',
  'remember',
  'fail',
]);
/** The shipped Validate every cell handler for an incrementing grid, and the bodies it sends. */
function validate(baseSeed: unknown) {
  const sent: string[] = [];
  const client = {
    request: async (_path: string, body: unknown) => {
      sent.push(JSON.stringify(body));
      return { id: 'review-1', digest: 'd', ready: true, cells: [] };
    },
  };
  const prepare = new Function(
    'client',
    'gridState',
    'GridReviewGuard',
    'baseSeed',
    `'use strict';
    let departed = false, recoveryBlocked = false, dispatchPending = false, retryPending = false, loadGeneration = 0;
    let busy = false, error = '', confirmed = false, preview = null, grid = null, selected = [];
    let cellPage = 0, requestKey = '', retryKey = '', retryIndices = [], reviewedFields = null;
    let reviewedKey = null;
    let fields = { ...gridState.defaultGridFields(), axisA: '8.steps', valuesA: '[20, 30, 40]',
      seedPolicy: 'increment', seedBinding: '8.seed', baseSeed };
    const draft = { workflow: { id: 'w' } }, storage = 'dgxm.studio.grid.v1';
    const sessionStorage = { setItem() {} };
    const definition = gridState.gridDefinitionKey(draft, fields);
    const reviewGuard = new GridReviewGuard();
    const $state = { snapshot: (value) => structuredClone(value) };
    ${prepareCode}
    return async () => { await prepare(); return error; };`,
  )(client, gridState, GridReviewGuard, baseSeed);
  return { sent, prepare };
}

test('1.5 typed into the Base seed box is named beside the button, and no other seed is sent', async () => {
  const box = seedBox(7);
  box.focus();
  for (const text of ['', '1', '1.', '1.5']) box.type(text);
  // The box shows 1.5 and the grid holds 1, the whole number the typing passed through. The
  // page is told the text, so it can say so and hold Validate every cell back.
  assert.deepEqual(box.read(), ['1.5', 1, '1.5', null]);
  assert.equal(
    gridState.seedBoxBlocker('1.5', 1),
    `The Base seed box shows 1.5, but the grid's base seed is 1. ${SEED_BOX_TAKES}`,
  );
  // Once the box is left it shows the seed the grid holds, the page keeps saying which text it
  // did not take, and the request carries the seed on screen.
  box.blur();
  assert.deepEqual(box.read(), ['1', 1, null, '1.5']);
  assert.equal(gridState.seedBoxBlocker(null, 1), '');
  assert.equal(
    gridState.seedBoxNote('1.5', 1),
    "The Base seed box did not take 1.5: the grid's base seed is 1, as the box now shows.",
  );
  const { sent, prepare } = validate(box.read()[1]);
  assert.equal(await prepare(), '');
  assert.match(sent[0], /"seed_policy":"increment","base_seed":1,"seed_binding":"8\.seed"/);
});

test('the Base seed box is named whenever its text is not the seed held, and only then', () => {
  const box = seedBox(123);
  box.focus();
  assert.deepEqual(box.read(), ['123', 123, null, null]);
  // A text the box does not take: the seed stays, and the page is told the text.
  for (const text of ['', '-', '-1', '9007199254740993', '1e400']) {
    box.type(text);
    assert.deepEqual(box.read(), [text, 123, text, null]);
  }
  box.type('12e', false);
  assert.deepEqual(box.read(), ['', 123, '', null]);
  // Left so, the box shows the seed again and the page keeps the text; the next key drops it.
  box.blur();
  assert.deepEqual(box.read(), ['123', 123, null, '']);
  box.focus();
  assert.deepEqual(box.read(), ['123', 123, null, '']);
  box.type('1234');
  assert.deepEqual(box.read(), ['1234', 1234, null, null]);
  // A whole number is taken as typed, in any spelling of it, and nothing is said.
  for (const [text, seed] of [
    ['4', 4],
    ['42', 42],
    ['42.', 42],
    ['42.0', 42],
    ['4e1', 40],
  ] as const) {
    box.type(text);
    assert.deepEqual(box.read(), [text, seed, null, null]);
  }
  box.type('40.5');
  assert.deepEqual(box.read(), ['40.5', 40, '40.5', null]);
  // A box left showing the seed it holds leaves no line behind.
  box.type('40');
  box.blur();
  assert.deepEqual(box.read(), ['40', 40, null, null]);
  // A seed stored from elsewhere while the box has focus: the box keeps its text, so it is named.
  box.focus();
  box.store(9);
  assert.deepEqual(box.read(), ['40', 9, '40', null]);
  box.blur();
  assert.deepEqual(box.read(), ['9', 9, null, '40']);
  // The box writes a stored -0 as 0, which is the same seed and is not named.
  box.store(-0);
  assert.deepEqual(box.read(), ['0', -0, null, null]);
  box.store(9);
  // A text that arrives while the box has no focus is named as well, and leaving the box ends it.
  box.type('1.5');
  assert.deepEqual(box.read(), ['1.5', 9, '1.5', null]);
  box.focus();
  box.blur();
  assert.deepEqual(box.read(), ['9', 9, null, '1.5']);
  // A box that leaves the page takes its line with it.
  box.destroy();
  assert.deepEqual(box.read(), ['9', 9, null, null]);
  // A seed the box takes is not named in the moment before the page hands the box its options.
  const late = seedBox(7, { late: true });
  late.focus();
  late.type('12');
  assert.deepEqual(late.read(), ['12', 12, null, null]);
  late.store(12);
  assert.deepEqual(late.read(), ['12', 12, null, null]);
  // A box that may be empty stands for its empty value when emptied, and is named for the rest.
  const empty = seedBox(null, { nullable: true });
  empty.focus();
  empty.type('');
  assert.deepEqual(empty.read(), ['', null, null, null]);
  empty.type('-');
  assert.deepEqual(empty.read(), ['-', null, '-', null]);
  empty.type('5');
  empty.type('');
  assert.deepEqual(empty.read(), ['', null, null, null]);
});

for (const [text, start] of [
  ['4.9999999999999999', 7],
  ['4503599627370497.5', 7],
  ['9007199254740990.5', 7],
  ['1.0000000000000001', 1],
  ['1e-400', 0],
  ['-1e-400', 7],
  ['9007199254740992', 7],
  ['90071992547409911e-1', 7],
] as const)
  test(`pasting ${text} never commits a rounded Base seed`, () => {
    const box = seedBox(start);
    box.focus();
    box.type(text);
    assert.deepEqual(box.read(), [text, start, text, null]);
    assert.ok(gridState.seedBoxBlocker(text, start).includes(text));
    box.store(start);
    assert.deepEqual(box.read(), [text, start, text, null]);
    box.blur();
    assert.deepEqual(box.read(), [String(start), start, null, text]);
    assert.ok(gridState.seedBoxNote(text, start).includes('did not take ' + text));
  });

for (const [text, prefix] of [
  ['4.9999999999999999', 4],
  ['4503599627370497.5', 4503599627370497],
  ['1.0000000000000001', 1],
] as const)
  test(`typing ${text} retains the last whole prefix in the request after blur`, async () => {
    const box = seedBox(7);
    box.focus();
    for (let end = 1; end <= text.length; end++) box.type(text.slice(0, end));
    assert.deepEqual(box.read(), [text, prefix, text, null]);
    box.blur();
    assert.deepEqual(box.read(), [String(prefix), prefix, null, text]);
    const { sent, prepare } = validate(box.read()[1]);
    assert.equal(await prepare(), '');
    assert.equal(JSON.parse(sent[0]).base_seed, prefix);
  });

test('whole decimal spellings still work and a large exponent never needs that many digits', () => {
  const box = seedBox(6);
  box.focus();
  const zeros = '0'.repeat(20000);
  const huge = '9'.repeat(20000);
  for (const [text, seed] of [
    ['007', 7], ['+5', 5], ['42.', 42], ['42.0', 42], ['1e3', 1000],
    ['1.5e1', 15], ['.5E+1', 5], ['-0', -0], ['90071992547409910e-1', Number.MAX_SAFE_INTEGER],
    [`3${zeros}e-20000`, 3], [`1e+${zeros}2`, 100], [`0e${huge}`, 0],
  ] as const) {
    box.type(text);
    assert.deepEqual(box.read(), [text, seed, null, null]);
  }
  for (const text of [`1e-${huge}`, `1e${huge}`, `0.${zeros}1`, '1e-', '.', '0x4']) {
    box.type(text);
    assert.deepEqual(box.read(), [text, 0, text, null]);
  }
});

test('only blur reports a restored seed, after the box shows it', () => {
  const box = seedBox(2);
  box.focus();
  box.type('1.5');
  box.store(9);
  assert.deepEqual(box.read(), ['1.5', 9, '1.5', null]);
  box.blur();
  assert.deepEqual(box.restored, ['9']);
  box.focus();
  box.type('2.5');
  box.destroy();
  assert.deepEqual(box.read(), ['2.5', 9, null, null]);
  assert.deepEqual(box.restored, ['9']);
  const next = seedBox(null);
  next.focus();
  next.type('');
  assert.deepEqual(next.read(), ['', null, '', null]);
});

test('the lines for the Base seed box name the box, its text and the seed in use', () => {
  assert.equal(
    gridState.seedBoxBlocker('-1', 123),
    `The Base seed box shows -1, but the grid's base seed is 123. ${SEED_BOX_TAKES}`,
  );
  // An emptied box, or an entry the browser does not report, has no text to name.
  assert.equal(
    gridState.seedBoxBlocker(' ', 123),
    `The Base seed box shows no finished number, but the grid's base seed is 123. ${SEED_BOX_TAKES}`,
  );
  assert.equal(gridState.seedBoxBlocker(null, 123), '');
  assert.equal(
    gridState.seedBoxNote(' 9007199254740993 ', 900719925474099),
    "The Base seed box did not take 9007199254740993: the grid's base seed is 900719925474099, as the box now shows.",
  );
  assert.equal(
    gridState.seedBoxNote('', 123),
    "The Base seed box held no finished number when it was left: the grid's base seed is 123, as the box now shows.",
  );
  assert.equal(gridState.seedBoxNote(null, 123), '');
});

test('the grid definition holds Validate every cell back while the Base seed box is named', async () => {
  const editor = readFileSync(
    new URL('./components/GridDefinition.svelte', import.meta.url),
    'utf8',
  );
  // The box reports its text, and the line for it comes before every other reason.
  assert.match(
    editor,
    /use:numberField=\{\{\s+value: baseSeed,\s+commit: commitSeed,\s+integer: 'exact',\s+min: 0,\s+unsettled: seedShown,\s+\}\}/,
  );
  assert.match(
    editor,
    /\$derived\(\s+seedBoxBlocker\(seedBox, baseSeed\) \|\|\s+validateBlocker\(/,
  );
  assert.match(editor, /disabled=\{blocked \|\| !!reason\}/);
  // A text the box was left with keeps its own line, which holds nothing back.
  assert.match(
    editor,
    /\{#if seedLeft !== null\}<small id="grid-seed-note" class="warning validate-reason"\s+>\{seedBoxNote\(seedLeft, baseSeed\)\}<\/small\s+>\{\/if\}/,
  );
  const code = await componentFunctions('./components/GridDefinition.svelte', ['seedShown']);
  const held = new Function(`'use strict'; let seedBox = null, seedLeft = null; ${code}
    return { seedShown, read: () => [seedBox, seedLeft] };`)();
  held.seedShown('1.', false);
  held.seedShown('1.5', false);
  assert.deepEqual(held.read(), ['1.5', null]);
  held.seedShown(null, true);
  assert.deepEqual(held.read(), [null, '1.5']);
  held.seedShown(null, false);
  assert.deepEqual(held.read(), [null, null]);
});
