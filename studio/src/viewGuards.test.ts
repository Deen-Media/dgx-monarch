import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshot } from 'svelte/internal/client';
import { writeBody } from './exactJson.ts';
import { readFileSync } from 'node:fs';
import { StudioClient, mediaType } from './api.ts';
import { emptyDraft, fieldChoices } from './model.ts';
import { componentFunctions, renderComponent } from './renderHarness.js';

// --- The command palette on the Connect screen ------------------------------------------------

const keyCode = await componentFunctions('./App.svelte', ['onKey', 'openPalette']);
function keys(connected: boolean) {
  return new Function(
    'connected',
    `'use strict';
    let presentation = true, opened = 0, prevented = 0;
    const connection = { connected };
    const palettePanel = { open: () => opened++ };
    ${keyCode}
    const press = (key, ctrlKey = true) => onKey({ key, ctrlKey, metaKey: false, preventDefault: () => prevented++ });
    return { press, state: () => ({ opened, prevented, presentation }) };`,
  )(connected);
}

test('Ctrl+K opens the command palette only once a token is accepted', () => {
  const connect = keys(false);
  connect.press('k');
  connect.press('K');
  // On the Connect screen the key stays the browser's own.
  assert.deepEqual(connect.state(), { opened: 0, prevented: 0, presentation: true });
  connect.press('Escape', false);
  assert.equal(connect.state().presentation, false, 'Escape still works');
  const app = keys(true);
  app.press('k');
  assert.deepEqual(app.state(), { opened: 1, prevented: 1, presentation: true });
});

// --- A dropdown whose value is no longer offered ----------------------------------------------

const combo = (options: unknown[]) => ({
  id: 'root:4:ckpt_name',
  node_id: '4',
  input_name: 'ckpt_name',
  class_type: 'CheckpointLoaderSimple',
  resolved: true,
  schema: { type: 'COMBO', choices: options },
});
const optionsOf = (body: string) =>
  [...body.matchAll(/<option([^>]*)>([^<]*)<\/option>/g)].map(([, attributes, text]) => ({
    text,
    value: /value="([^"]*)"/.exec(attributes)?.[1],
    selected: /\bselected\b/.test(attributes),
    disabled: /\bdisabled\b/.test(attributes),
  }));
const field = (options: unknown[], value: unknown) =>
  renderComponent('./components/Field.svelte', {
    binding: combo(options),
    value,
    onchange() {},
  });

const chooseCode = await componentFunctions('./components/Field.svelte', ['choose']);
const changeCode = await componentFunctions('./views/Generation.svelte', ['fieldChange']);

for (const pair of [
  [1, '1'],
  ['1', 1],
  [true, 'true'],
  ['true', true],
]) {
  test(`choices with matching text preserve the selected ${typeof pair[0]} and ${typeof pair[1]} values ${pair[0]}`, async () => {
    const values = [...pair, '', 'ordinary', '__unavailable__'];
    const draft = emptyDraft();
    const binding = combo(values);
    const updates: unknown[] = [];
    const choose = new Function(
      'choices',
      'draft',
      'binding',
      'updates',
      `
      'use strict';
      const changeDraft = (patch) => {
        Object.assign(draft, patch);
        updates.push(draft.values[binding.id]);
      };
      const onchange = (value) => fieldChange(binding, value);
      ${changeCode}
      ${chooseCode}
      return choose;
    `,
    )(fieldChoices(values), draft, binding, updates);
    for (const current of values) {
      const rows = optionsOf(await field(values, current));
      assert.equal(rows.length, values.length);
      assert.equal(new Set(rows.map((row) => row.value)).size, rows.length);
      assert.deepEqual(
        rows.map((row) => row.selected),
        values.map((item) => item === current),
      );
      assert.notEqual(rows[0].text, rows[1].text);
      assert.match(
        rows[0].text,
        new RegExp(typeof pair[0] === 'string' ? 'text|string' : typeof pair[0], 'i'),
      );
      assert.equal(rows[2].text, '');
      assert.equal(rows[3].text, 'ordinary');
      choose(rows.find((row) => row.selected)!.value);
      const sent = JSON.parse(writeBody(snapshot(draft)));
      assert.equal(sent.values[binding.id], current, 'the serialized draft keeps the chosen type');
      assert.equal(draft.values[binding.id], current);
    }
    const missing = optionsOf(await field(values, 'gone'));
    assert.equal(missing.filter((row) => row.selected).length, 1);
    assert.ok(missing[0].selected && missing[0].disabled);
    assert.equal(new Set(missing.map((row) => row.value)).size, missing.length);
    choose(missing[0].value);
    choose('unknown-key');
    assert.deepEqual(updates, values);
  });
}

// HTML option text strips and collapses ASCII whitespace. Compare the names a
// person sees, including the disabled row offered for a missing saved value.
const optionText = (text: string) => text.replace(/[\t\n\f\r ]+/g, ' ').replace(/^ | $/g, '');

const colliding = [
  1,
  '1',
  '1 (number)',
  '1 (string)',
  '1 (number) (2)',
  '1 (number) (3)',
  true,
  'true',
  'true (boolean)',
  'true (string)',
  'true (boolean) (2)',
  'Choose an available value',
  '  Choose\tan available value ',
  '__unavailable__',
  '__unavailable__1',
  '',
  ' \t ',
  'plain text',
  'plain  text',
  'ordinary',
  '1',
  true,
  'ordinary',
  '',
];

for (const [order, values] of [
  ['forward', colliding],
  ['reverse', [...colliding].reverse()],
] as const) {
  test('generated labels and option keys distinguish literal choices ' + order, async () => {
    const options = [...values];
    const { rows, placeholder } = fieldChoices(options);
    assert.deepEqual(
      rows.map((row) => row.option),
      values,
    );
    assert.equal(new Set([placeholder, ...rows.map((row) => row.key)]).size, values.length + 1);
    const missing = optionsOf(await field(options, 'gone'));
    assert.equal(missing.length, values.length + 1);
    assert.ok(missing[0].selected && missing[0].disabled);
    const names = new Map<string, unknown>();
    const labels = new Map<unknown, string>();
    names.set(optionText(missing[0].text), null);
    for (const [i, row] of rows.entries()) {
      const name = optionText(missing[i + 1].text);
      assert.equal(name, optionText(row.label));
      if (names.has(name)) assert.equal(names.get(name), row.option, name);
      if (labels.has(row.option)) assert.equal(labels.get(row.option), name);
      names.set(name, row.option);
      labels.set(row.option, name);
      assert.equal(missing[i + 1].value, row.key);
    }
    const seen: unknown[] = [];
    const choose = new Function(
      'choices',
      'onchange',
      "'use strict';\n" + chooseCode + '\nreturn choose;',
    )({ rows, placeholder }, (option: unknown) => seen.push(option));
    for (const row of rows) choose(row.key);
    choose(placeholder);
    assert.deepEqual(seen, values);
    for (const value of new Set(values)) {
      const shown = optionsOf(await field(options, value));
      assert.equal(shown.length, values.length);
      const selected = shown.filter((row) => row.selected);
      assert.equal(selected.length, 1);
      assert.equal(names.get(optionText(selected[0].text)), value);
    }
  });
}

test('a single literal matching the missing value hint has its own visible name', async () => {
  for (const value of ['Choose an available value', ' Choose an available\tvalue ']) {
    const [hint, literal] = optionsOf(await field([value], 'gone'));
    assert.ok(hint.selected && hint.disabled);
    assert.ok(!literal.selected && !literal.disabled);
    assert.notEqual(optionText(literal.text), optionText(hint.text));
    assert.equal(literal.value, value);
  }
});

test('a long run of literal suffixes and repeated choices uses bounded input visits', () => {
  let visits = 0;
  const values = [
    1,
    '1',
    ...Array.from({ length: 4096 }, (_, i) => '1 (number) (' + (i + 1) + ')'),
    ...Array(4096).fill('1'),
    '1 (number)',
    'ordinary',
  ];
  const counted = new Proxy(values, {
    get(target, key, receiver) {
      if (typeof key === 'string' && /^\d+$/.test(key)) {
        if (++visits > 8 * values.length) assert.fail('rescanned the option list');
      }
      return Reflect.get(target, key, receiver);
    },
  });
  const { rows, placeholder } = fieldChoices(counted);
  assert.equal(rows.length, values.length);
  assert.equal(new Set([placeholder, ...rows.map((row) => row.key)]).size, rows.length + 1);
  assert.equal(rows.at(-1)?.label, 'ordinary');
  const names = new Map<string, unknown>();
  for (const row of rows) {
    const name = optionText(row.label);
    if (names.has(name)) assert.equal(names.get(name), row.option, name);
    names.set(name, row.option);
  }
});

test('no selection keeps the held choice, while selecting empty text changes the draft', () => {
  const source = readFileSync(new URL('./components/Field.svelte', import.meta.url), 'utf8');
  const expression = source.match(/<select\b[\s\S]*?onchange=\{([\s\S]+?)\}\s+aria-invalid=/);
  assert.ok(expression);
  const choices = fieldChoices(['ordinary', '', '__unavailable__', 'Choose an available value']);
  for (const held of ['ordinary', 'gone']) {
    const offered = choices.rows.find((row) => row.option === held);
    const changes: unknown[] = [];
    const change = new Function(
      'choices',
      'offered',
      'onchange',
      "'use strict';\n" + chooseCode + '\nreturn (' + expression[1] + ');',
    )(choices, offered, (option: unknown) => changes.push(option));
    const select = { selectedIndex: -1, value: '' };
    change({ currentTarget: select });
    assert.deepEqual(changes, [], 'an unselected control also reports the empty string');
    assert.equal(select.value, offered?.key ?? choices.placeholder);
    if (!offered) {
      change({ currentTarget: { selectedIndex: 0, value: choices.placeholder } });
      assert.deepEqual(changes, []);
    }
    change({ currentTarget: { selectedIndex: offered ? 1 : 2, value: choices.rows[1].key } });
    assert.deepEqual(changes, ['']);
  }
});

test('a dropdown whose saved value is gone shows its placeholder chosen, not a blank box', async () => {
  const gone = optionsOf(await field(['a.safetensors', 'b.safetensors'], 'removed.safetensors'));
  assert.deepEqual(gone[0], {
    text: 'Choose an available value',
    value: '__unavailable__',
    selected: true,
    disabled: true,
  });
  assert.deepEqual(
    gone.slice(1).map((option) => [option.value, option.selected]),
    [
      ['a.safetensors', false],
      ['b.safetensors', false],
    ],
  );
  // An unset value shows the same placeholder.
  for (const value of [undefined, null, '']) {
    const unset = optionsOf(await field(['a.safetensors'], value));
    assert.equal(unset[0].selected, true, String(value));
    assert.equal(unset.length, 2);
  }
  // An offered value is chosen and has no placeholder.
  const offered = optionsOf(await field(['a.safetensors', 'b.safetensors'], 'b.safetensors'));
  assert.deepEqual(
    offered.map((option) => [option.value, option.selected]),
    [
      ['a.safetensors', false],
      ['b.safetensors', true],
    ],
  );
});

test('a real choice named like the placeholder is distinct and selectable', async () => {
  const values = ['', '__unavailable__', '__unavailable__1', 'euler'];
  const [placeholder, ...choices] = optionsOf(await field(values, 'gone'));
  assert.ok(placeholder.disabled && placeholder.selected);
  assert.deepEqual(
    choices.map((choice) => choice.value),
    values,
  );
  assert.ok(choices.every((choice) => !choice.disabled && !choice.selected));
  assert.ok(choices.every((choice) => choice.value !== placeholder.value));
  const selected = optionsOf(await field(values, '__unavailable__')).filter(
    (choice) => choice.selected,
  );
  assert.equal(selected.length, 1);
  assert.equal(selected[0].value, '__unavailable__');
  assert.equal(selected[0].disabled, false);
});

test('an empty-text option is never doubled by the placeholder', async () => {
  // The value is gone and the options hold '': the placeholder is chosen, and only one option
  // carries the empty value.
  const gone = optionsOf(await field(['', 'euler'], 'removed'));
  assert.deepEqual(
    gone.map((option) => [option.value, option.selected]),
    [
      ['__unavailable__', true],
      ['', false],
      ['euler', false],
    ],
  );
  // '' is itself an offered value: it is chosen, with no placeholder.
  const empty = optionsOf(await field(['', 'euler'], ''));
  assert.deepEqual(
    empty.map((option) => [option.value, option.selected]),
    [
      ['', true],
      ['euler', false],
    ],
  );
});

// --- Media types ------------------------------------------------------------------------------

test('a media reply keeps its type only when it is a raster image, a video or audio', async () => {
  for (const kept of ['image/png', 'image/jpeg', 'image/webp', 'video/mp4', 'audio/flac'])
    assert.equal(mediaType(kept), kept);
  assert.equal(mediaType('Image/PNG; charset=binary'), 'image/png');
  assert.equal(mediaType('video/mp4;codecs="avc1"'), 'video/mp4');
  for (const refused of [
    'text/html',
    'text/html; charset=utf-8',
    'image/svg+xml',
    'application/xhtml+xml',
    'application/pdf',
    'text/javascript',
    'image/png, text/html',
    'video/',
    '',
    null,
  ])
    assert.equal(mediaType(refused), 'application/octet-stream', String(refused));
  // The client applies it to what it hands the page.
  const realFetch = globalThis.fetch;
  const reply = (type: string) =>
    new Response('<svg xmlns="http://www.w3.org/2000/svg"/>', {
      headers: { 'Content-Type': type },
    });
  try {
    globalThis.fetch = async () => reply('image/svg+xml');
    assert.equal((await new StudioClient('t').media('a')).type, 'application/octet-stream');
    globalThis.fetch = async () => reply('text/html');
    assert.equal((await new StudioClient('t').thumbnail('a')).type, 'application/octet-stream');
    globalThis.fetch = async () => reply('image/webp');
    assert.equal((await new StudioClient('t').media('a')).type, 'image/webp');
  } finally {
    globalThis.fetch = realFetch;
  }
});

// --- Undo after a render ----------------------------------------------------------------------

const undoCode = await componentFunctions('./App.svelte', [
  'changeDraft',
  'undo',
  'importDraft',
  'submitPreview',
  'withBusy',
  'setNotice',
  'fail',
]);
test('the last draft change can still be undone after a render', async () => {
  const app = new Function(
    `'use strict';
    let draft = { values: { seed: 1 }, workflow: null, workflowName: '' }, undoDraft = null;
    let dirty = false, error = '', notice = '', workflowId = '', undoWorkflowId = '', undoText = '', pendingActions = 0, busy = false;
    const typedJSON = () => ''; // these tests type no JSON
    let bindings = [], connections = [], bindingErrors = [], rawWorkflow = '';
    const guard = { edit() {} }, tracker = { own() {} }, connection = { fromLink: false };
    const submission = { preview: null, submit: async () => ({ id: 'job-1' }) };
    const $state = { snapshot: (value) => value };
    const errorText = (cause) => String(cause);
    const inspect = async () => {};
    ${undoCode}
    return { changeDraft, undo, submitPreview, state: () => ({ draft, dirty, canUndo: !!undoDraft, notice }) };`,
  )();
  assert.equal(app.state().canUndo, false);
  app.changeDraft({ values: { seed: 2 } });
  await app.submitPreview();
  assert.equal(app.state().dirty, false, 'a render settles the draft');
  assert.equal(app.state().canUndo, true, 'the earlier draft is still held');
  await app.undo();
  assert.deepEqual(app.state().draft.values, { seed: 1 });
  assert.equal(app.state().notice, 'Draft change undone.');
  // An edit made while the request is out is not in the job, so the draft stays marked as edited.
  const sending = app.submitPreview();
  app.changeDraft({ values: { seed: 3 } });
  await sending;
  assert.equal(app.state().dirty, true);
});

test('the Undo button follows the held draft, not whether the draft has unrendered changes', async () => {
  const app = readFileSync(new URL('./App.svelte', import.meta.url), 'utf8');
  // The held draft is state, so the button's condition follows it.
  assert.match(app, /undoDraft = \$state\.raw<Draft \| null>\(null\)[,;]/);
  assert.match(app, /undo=\{undoDraft \? undo : undefined\}/);
  const generationProps = (overrides: Record<string, unknown>) => ({
    client: {},
    draft: { ...emptyDraft(), workflow: { nodes: [] }, workflowName: 'w', values: {} },
    bindings: [],
    rawWorkflow: '',
    controlTab: 'inputs',
    bindingErrors: [],
    catalog: {},
    connections: [],
    workflows: [],
    workflowId: '',
    requestLimit: 4 * 1024 * 1024,
    busy: false,
    pending: false,
    driverState: 'connected',
    changeDraft() {},
    inspect: async () => {},
    fail() {},
    prepareJob: async () => {},
    ...overrides,
  });
  const button = (body: string) => /<button[^>]*>Undo<\/button>/.exec(body)?.[0];
  const held = await renderComponent(
    './views/Generation.svelte',
    generationProps({ dirty: false, undo() {} }),
  );
  assert.equal(button(held), '<button>Undo</button>');
  const none = await renderComponent(
    './views/Generation.svelte',
    generationProps({ dirty: true, undo: undefined }),
  );
  assert.equal(button(none), '<button disabled="">Undo</button>');
});
