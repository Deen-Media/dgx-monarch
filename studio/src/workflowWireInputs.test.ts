import test from 'node:test';
import assert from 'node:assert/strict';
import { workflowGraph } from './workflowGraph.ts';

type Path = 'host' | 'bypass';

/** A separate source slot and reader for every input. Count name or type lookups on
 * the intermediate node, independently of visits to ordinary unlinked sockets.
 */
function wide(path: Path, width: number) {
  let visits = 0;
  const source = { id: 1, type: 'Source' };
  const inputs = Array.from({ length: width }, (_, i) => ({
    get name() {
      if (path === 'host') visits++;
      return 'in' + i;
    },
    get type() {
      if (path === 'bypass') visits++;
      return 'type' + i;
    },
    link: i + 1,
  }));
  const links = inputs.map((_, i) => [i + 1, 1, i, 2, i, 'type' + i]);
  const consumer = {
    id: 3,
    type: 'Consumer',
    inputs: inputs.map((_, i) => ({ name: 'read' + i, link: width + i + 1 })),
  };
  const wires = inputs.map((_, i) => [
    width + i + 1,
    path === 'host' ? -10 : 2,
    i,
    3,
    i,
    'type' + i,
  ]);
  const inner = {
    id: 'inner',
    inputs: inputs.map((_, i) => ({ name: 'in' + i })),
    nodes: [consumer],
    links: wires,
  };
  const bridge = {
    id: 2,
    type: 'Bypass',
    mode: 4,
    inputs,
    outputs: inputs.map((_, i) => ({ type: 'type' + i })),
  };
  const graph = workflowGraph(
    path === 'host'
      ? {
          id: 'root',
          nodes: [source, { id: 2, type: 'inner', inputs }],
          links,
          definitions: { subgraphs: [inner] },
        }
      : { id: 'root', nodes: [source, bridge, consumer], links: [...links, ...wires] },
  );
  assert.equal(graph.note, '');
  const producer = graph.nodes.find((node) => node.type === 'Source')!;
  const reader = graph.nodes.find((node) => node.type === 'Consumer')!;
  assert.equal(reader.sources.size, width);
  assert.equal(producer.used.size, width);
  for (let i = 0; i < width; i++) {
    const found = reader.sources.get('read' + i);
    assert.equal(found?.key, producer.key);
    assert.equal(found?.slot, i);
  }
  return visits;
}

for (const path of ['host', 'bypass'] as const) {
  test(`${path} inputs are indexed once across distinct slots`, () => {
    for (const width of [8, 64]) {
      const count = wide(path, width);
      assert.ok(count >= width && count <= 2 * width, `${width} inputs took ${count} lookups`);
    }
  });

  test(`${path} input visits stay linear for forty thousand wires`, () => {
    // Stop at the small count whenever the index is absent.
    assert.ok(wide(path, 32) <= 64, 'the small fixture must have a bounded visit count');
    const count = wide(path, 40000);
    assert.ok(count <= 80000, `40000 inputs took ${count} lookups`);
  });
}

test('sockets of one name belong to the inputs of that name in their order, wired or not', () => {
  const inner = {
    id: 'inner',
    inputs: [{ name: 'value' }, { name: 'value' }],
    nodes: [
      {
        id: 5,
        type: 'Consumer',
        inputs: [
          { name: 'one', link: 7 },
          { name: 'two', link: 8 },
        ],
      },
    ],
    links: [
      [7, -10, 0, 5, 0, 'X'],
      [8, -10, 1, 5, 1, 'X'],
    ],
  };
  const hosts = [0, null, 1].map((first, i) => ({
    id: i + 2,
    type: 'inner',
    inputs: [
      { name: 'value', link: first },
      { name: 'value', link: 2 },
    ],
  }));
  const graph = workflowGraph({
    id: 'root',
    nodes: [{ id: 1, type: 'Source' }, ...hosts],
    links: [
      [0, 1, 0, 2, 0, 'X'],
      [1, 1, 1, 4, 0, 'X'],
      [2, 1, 2, 3, 1, 'X'],
    ],
    definitions: { subgraphs: [inner] },
  });
  const producer = graph.nodes.find((node) => node.type === 'Source')!;
  // ComfyUI's page pairs them by place (SubgraphNode's slot binding and ExecutableNodeDTO's
  // resolveInput), so the second input keeps its own wire and never fills in for the first.
  for (const [host, first] of [
    ['2', 0],
    ['3', null],
    ['4', 1],
  ] as const) {
    const consumer = graph.nodes.find((node) => node.path[0] === host)!;
    assert.deepEqual(
      [...consumer.sources.values()],
      [first === null ? null : { key: producer.key, slot: first }, { key: producer.key, slot: 2 }],
    );
  }
});

test('a bypass hands on the input at the place of its output, else the first of the type, wired or not', () => {
  for (const count of [0, 1, 2, 3]) {
    const inputs = Array.from({ length: count }, (_, i) => ({ type: 'X', link: i }));
    const graph = workflowGraph({
      id: 'root',
      nodes: [
        { id: 1, type: 'Source' },
        {
          id: 2,
          type: 'Bypass',
          mode: 4,
          inputs: [{ type: 'X', link: null }, ...inputs, { type: 'Y', link: 3 }],
          outputs: [{ type: 'X' }, { type: 'X' }, { type: 'Y' }],
        },
        {
          id: 3,
          type: 'Consumer',
          inputs: [
            { name: 'a', link: 4 },
            { name: 'b', link: 5 },
            { name: 'c', link: 6 },
          ],
        },
      ],
      links: [
        ...inputs.map((_, i) => [i, 1, i, 2, i + 1, 'X']),
        [3, 1, 3, 2, count + 1, 'Y'],
        [4, 2, 0, 3, 0, 'X'],
        [5, 2, 1, 3, 1, 'X'],
        [6, 2, 2, 3, 2, 'Y'],
      ],
    });
    const producer = graph.nodes.find((node) => node.type === 'Source')!;
    const consumer = graph.nodes.find((node) => node.type === 'Consumer')!;
    const second = count ? { key: producer.key, slot: 0 } : null;
    assert.deepEqual(
      [...consumer.sources.values()],
      [null, second, { key: producer.key, slot: 3 }],
    );
  }
});

test('of two inputs with one name a bypassed instance hands on the one at its place', () => {
  const read = (inputs: string[], outputs: string[]) => {
    const graph = workflowGraph({
      id: 'root',
      nodes: [
        { id: 1, type: 'Source' },
        {
          id: 2,
          type: 'inner',
          mode: 4,
          inputs: inputs.map((type, i) => ({ name: 'value', type, link: i })),
        },
        {
          id: 3,
          type: 'Consumer',
          inputs: outputs.map((type, i) => ({ name: 'read' + i, type, link: 10 + i })),
        },
      ],
      links: [
        ...inputs.map((type, i) => [i, 1, i, 2, i, type]),
        ...outputs.map((type, i) => [10 + i, 2, i, 3, i, type]),
      ],
      definitions: {
        subgraphs: [
          {
            id: 'inner',
            inputs: inputs.map((type) => ({ name: 'value', type })),
            outputs: outputs.map((type, i) => ({ name: 'out' + i, type })),
            nodes: [],
            links: [],
          },
        ],
      },
    });
    const reader = graph.nodes.find((node) => node.type === 'Consumer')!;
    return [...reader.sources.values()].map((source) => source?.slot);
  };
  assert.deepEqual(read(['X', 'X'], ['X', 'X']), [0, 1]);
  assert.deepEqual(read(['IMAGE', 'MODEL'], ['IMAGE']), [0]);
  assert.deepEqual(read(['IMAGE', 'MODEL'], ['MODEL']), [1]);
});

test('a bypassed instance hands on an input whose own name holds a dot', () => {
  const read = (names: string[], saved: string[]) => {
    const graph = workflowGraph({
      id: 'root',
      nodes: [
        { id: 1, type: 'Source' },
        {
          id: 2,
          type: 'inner',
          mode: 4,
          inputs: saved.map((name, i) => ({ name, type: 'X', link: i })),
        },
        { id: 3, type: 'Consumer', inputs: names.map((_, i) => ({ name: `r${i}`, link: 10 + i })) },
      ],
      links: [
        ...saved.map((_, i) => [i, 1, i, 2, i, 'X']),
        ...names.map((_, i) => [10 + i, 2, i, 3, i, 'X']),
      ],
      definitions: {
        subgraphs: [
          {
            id: 'inner',
            inputs: names.map((name) => ({ name, type: 'X' })),
            outputs: names.map((_, i) => ({ name: `o${i}`, type: 'X' })),
            nodes: [],
            links: [],
          },
        ],
      },
    });
    const reader = graph.nodes.find((node) => node.type === 'Consumer')!;
    return [...reader.sources.values()].map((source) => source?.slot);
  };
  assert.deepEqual(read(['resize_type.image'], ['resize_type.image']), [0]);
  // The name before the dot may be an input of its own; each keeps its own socket and its place.
  const three = ['resize_type', 'mask', 'resize_type.image'];
  assert.deepEqual(read(three, three), [0, 1, 2]);
  assert.deepEqual(read(three, [three[0], three[2], three[1]]), [0, 2, 1]);
});

// The companion's compiler has the same cases in tests/test_studio_subgraphs.py.
test('a bypass counts the inputs that the node declares, and hands on no primitive', () => {
  const text = ['STRING', {}];
  const info = {
    Caption: {
      input: { required: { text, extra: ['STRING', { forceInput: true }] } },
      output: ['STRING'],
    },
    Apply: {
      input: { required: { positive: ['COND'], strength: ['FLOAT', {}], negative: ['COND'] } },
      output: ['COND', 'COND', 'COND'],
    },
    Reader: { input: { required: { a: ['COND'], b: ['COND'], c: ['COND'], label: text } } },
  };
  const read = (nodes: any[], links: any[]) => {
    const graph = workflowGraph({ id: 'root', nodes, links }, info);
    const found = graph.nodes.find((node) => node.type === 'Reader')!.sources;
    return Object.fromEntries(
      [...found].map(([name, source]) => [name, source && [source.key, source.slot]]),
    );
  };
  const source = { id: 1, type: 'Source' };
  const reader = (...names: string[]) => ({
    id: 9,
    type: 'Reader',
    inputs: names.map((name, i) => ({ name, link: 10 + i })),
  });
  // The file has two sockets, the page three: the widget between them counts too.
  const apply = {
    id: 2,
    type: 'Apply',
    mode: 4,
    inputs: [
      { name: 'positive', type: 'COND', link: 1 },
      { name: 'negative', type: 'COND', link: 2 },
    ],
  };
  const wires = [
    [1, 1, 0, 2, 0, 'COND'],
    [2, 1, 1, 2, 1, 'COND'],
  ];
  assert.deepEqual(
    read(
      [source, apply, reader('a', 'b', 'c')],
      [...wires, ...[0, 1, 2].map((slot) => [10 + slot, 2, slot, 9, slot, 'COND'])],
    ),
    { a: ['["1"]', 0], b: ['["1"]', 0], c: ['["1"]', 1] },
  );
  // Two bypassed nodes in a row.
  const second = {
    ...apply,
    id: 3,
    inputs: apply.inputs.map((input, i) => ({ ...input, link: 5 + i })),
  };
  assert.deepEqual(
    read(
      [source, apply, second, reader('a', 'c')],
      [
        ...wires,
        [5, 2, 0, 3, 0, 'COND'],
        [6, 2, 2, 3, 1, 'COND'],
        [10, 3, 0, 9, 0, 'COND'],
        [11, 3, 2, 9, 1, 'COND'],
      ],
    ),
    { a: ['["1"]', 0], c: ['["1"]', 1] },
  );
  // The unwired text widget, which the file leaves out, stands at the output's place.
  const caption = (name: string, mode = 4) => ({
    id: 2,
    type: 'Caption',
    mode,
    inputs: [{ name, type: 'STRING', link: 1 }],
  });
  const label = [
    [1, 1, 0, 2, 0, 'STRING'],
    [10, 2, 0, 9, 0, 'STRING'],
  ];
  assert.deepEqual(read([source, caption('extra'), reader('label')], label), { label: null });
  assert.deepEqual(read([source, caption('text'), reader('label')], label), {
    label: ['["1"]', 0],
  });
  const primitive = { id: 1, type: 'PrimitiveNode', mode: 2, widgets_values: ['typed'] };
  assert.deepEqual(read([primitive, caption('text'), reader('label')], label), { label: null });
  assert.deepEqual(read([primitive, reader('label')], [[10, 1, 0, 9, 0, 'STRING']]), {
    label: ['["1"]', 0],
  });
});
