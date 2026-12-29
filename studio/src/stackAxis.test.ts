import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { componentLogic, flushSync } from './componentLogic.js';
import { defaultGridFields } from './gridState.ts';
import { emptyDraft, type Binding, type Lora } from './model.ts';
import { renderComponent, visibleText } from './renderHarness.js';
import { stackedInputs } from './stackAxis.ts';

const LORA: Lora = { id: 'a.safetensors', name: 'a', enabled: true, model_strength: 0.8 };
const input = (node_id: string, input_name: string, changes: Partial<Binding> = {}): Binding => ({
  id: `root:${node_id}:${input_name}`,
  graph_id: 'root',
  instance_path: [],
  node_id,
  input_name,
  resolved: true,
  ...changes,
});
const workflow = {
  '2': { class_type: 'LoraLoaderModelOnly', inputs: { lora_name: 'a', strength_model: 1 } },
  // Another node may have an input of the same name, which no stack writes.
  '3': { class_type: 'Render', inputs: { steps: 20, strength_model: 1 } },
};
const name = input('2', 'lora_name'),
  strength = input('2', 'strength_model'),
  steps = input('3', 'steps'),
  other = input('3', 'strength_model');
const bindings = [name, strength, steps, other];
const draft = (stack: Lora[]) => ({ ...emptyDraft(), workflow, lora_stack: stack });

test('a LoRA stack holds the inputs of each LoRA loader, also with every entry off', () => {
  assert.deepEqual([...stackedInputs(draft([]), bindings).keys()], []);
  for (const stack of [[LORA], [{ ...LORA, enabled: false }]])
    assert.deepEqual(
      [...stackedInputs(draft(stack), bindings)],
      [name, strength].map(({ id, input_name }) => [
        id,
        `${input_name} of node 2 (LoraLoaderModelOnly)`,
      ]),
    );
});

test('a loader inside a subgraph is held in the instance that runs it', () => {
  const graph = {
    id: 'main',
    nodes: [
      { id: 5, type: 'sub', inputs: [], outputs: [] },
      { id: 6, type: 'sub', mode: 4, inputs: [], outputs: [] },
    ],
    links: [],
    definitions: {
      subgraphs: [
        { id: 'sub', nodes: [{ id: 9, type: 'LoraLoader', inputs: [], outputs: [] }], links: [] },
      ],
    },
  };
  const held = (path: string) =>
    input('9', 'strength_clip', { id: `${path}/9`, graph_id: 'sub', instance_path: [path] });
  assert.deepEqual(
    [...stackedInputs({ workflow: graph, lora_stack: [LORA] }, [held('5'), held('6')])],
    [['5/9', 'strength_clip of node 5/9 (LoraLoader)']],
  );
});

test('a primitive that feeds a loader is held with it, and one that feeds another node is not', () => {
  const node = (id: number, type: string, sockets: [string, number][]) => ({
    id,
    type,
    inputs: sockets.map(([name, link]) => ({ name, link, widget: { name } })),
    outputs: [],
  });
  const graph = {
    id: 'root',
    nodes: [
      node(1, 'PrimitiveNode', []),
      node(2, 'LoraLoaderModelOnly', [['strength_model', 1]]),
      node(3, 'Render', [['steps', 2]]),
      node(4, 'PrimitiveNode', []),
    ],
    links: [
      [1, 1, 0, 2, 0, 'FLOAT'],
      [2, 4, 0, 3, 0, 'INT'],
    ],
  };
  const fed = { ...strength, resolved: false };
  const held = stackedInputs({ workflow: graph, lora_stack: [LORA] }, [
    input('1', 'value'),
    fed,
    { ...steps, resolved: false },
    input('4', 'value'),
  ]);
  assert.deepEqual([...held.keys()], [fed.id, 'root:1:value']);
  assert.equal(held.get('root:1:value'), 'strength_model of node 2 (LoraLoaderModelOnly)');
});

const definition = (props: Record<string, unknown>) =>
  renderComponent('./components/GridDefinition.svelte', {
    client: { request: async () => ({ records: [], next_offset: null }) },
    editable: bindings,
    ...defaultGridFields(),
    hasWorkflow: true,
    busy: false,
    blocked: false,
    onvalidate() {},
    ...props,
  });

test('an axis that the stack writes over says so at the axis and holds Validate back', async () => {
  const axes = { axisA: steps.id, valuesA: '[20, 30]', axisB: strength.id, valuesB: '[0.2, 1]' };
  const body = await definition({ ...axes, stacked: stackedInputs(draft([LORA]), bindings) });
  const [first, second] = body.split('<h3>Axis B (optional)</h3>');
  assert.doesNotMatch(visibleText(first), /LoRA stack/, 'nothing is wrong with Axis A');
  assert.match(
    visibleText(second),
    /An axis cannot set strength_model of node 2 \(LoraLoaderModelOnly\): this draft has a LoRA stack/,
  );
  assert.match(visibleText(second), /Axis B varies an input that the LoRA stack sets\./);
  const button = (html: string) =>
    html.slice(html.lastIndexOf('<button', html.indexOf('Validate every cell')));
  assert.match(button(body), /^<button[^>]* disabled/);
  // The button does not ask for values of an axis that no value could make usable.
  const empty = await definition({
    ...axes,
    valuesB: '',
    stacked: stackedInputs(draft([LORA]), bindings),
  });
  assert.match(visibleText(empty), /Axis B varies an input that the LoRA stack sets\./);
  assert.doesNotMatch(visibleText(empty), /List the values for Axis B/);
  const free = await definition({ ...axes, stacked: stackedInputs(draft([]), bindings) });
  assert.doesNotMatch(visibleText(free), /LoRA stack/);
  assert.doesNotMatch(button(free), /^<button[^>]* disabled/);
});

test('Grids finds the held axis as soon as a LoRA joins the draft', async () => {
  const kept = [globalThis.sessionStorage, globalThis.document];
  Object.assign(globalThis, {
    sessionStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    document: { hidden: true },
  });
  const props = { client: { request: async () => ({}) }, draft: draft([]), bindings, fail() {} };
  const view = await componentLogic('./views/Grids.svelte', props, { held: '[...stacked.keys()]' });
  try {
    assert.deepEqual(view.held(), []);
    view.set({ draft: draft([LORA]) });
    flushSync();
    assert.deepEqual(view.held(), [name.id, strength.id]);
    view.set({ draft: draft([]) });
    flushSync();
    assert.deepEqual(view.held(), []);
  } finally {
    view.stop();
    Object.assign(globalThis, { sessionStorage: kept[0], document: kept[1] });
  }
  const source = readFileSync(new URL('./views/Grids.svelte', import.meta.url), 'utf8');
  assert.match(source, /<GridDefinition\s+\{client\}\s+\{editable\}\s+\{stacked\}/);
});
