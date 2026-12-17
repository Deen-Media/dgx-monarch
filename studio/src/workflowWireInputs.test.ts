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

test('each host keeps its own first input of a name even when that input is unlinked', () => {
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
  for (const [host, slot] of [
    ['2', 0],
    ['3', null],
    ['4', 1],
  ] as const) {
    const consumer = graph.nodes.find((node) => node.path[0] === host)!;
    const expected = slot === null ? null : { key: producer.key, slot };
    assert.deepEqual([...consumer.sources.values()], [expected, expected]);
  }
});

test('a bypass follows only one linked input of the requested type, across repeated slots', () => {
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
    const expected = count === 1 ? { key: producer.key, slot: 0 } : null;
    assert.deepEqual(
      [...consumer.sources.values()],
      [expected, expected, { key: producer.key, slot: 3 }],
    );
  }
});
