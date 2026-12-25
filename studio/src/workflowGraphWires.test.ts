import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  GRAPH_WIRE_BUDGET,
  GRAPH_LIMITED,
  GRAPH_WIRES_LIMITED,
  workflowGraph,
} from './workflowGraph.ts';
import { instancesOf } from './workflowGraphFixture.ts';

test('unlinked sockets are scanned per definition even when many instances use it', () => {
  function reads(instances: number) {
    let count = 0;
    const inputs = Array.from({ length: 32 }, (_, i) => ({
      name: String(i),
      type: 'INT',
      get link() {
        count++;
        return null;
      },
    }));
    const definition = { id: 'wide', links: [], nodes: [{ id: 1, type: 'KSampler', inputs }] };
    const graph = workflowGraph(instancesOf(instances, definition));
    assert.equal(graph.note, '');
    assert.equal(graph.nodes.length, instances);
    for (const node of graph.nodes) {
      assert.equal(node.inputTypes.size, inputs.length);
      assert.equal(node.sources.size, 0);
    }
    return count;
  }
  const twice = reads(2);
  assert.ok(twice >= 32);
  assert.equal(reads(50), twice);
});

test('many instances of a definition with many links read its links once', () => {
  // First on a small file, by a count: the definition's links are read as often for fifty
  // instances as for two. Only then the large files, which would fill the heap if they were
  // read again for each instance.
  const reads = (instances: number) => {
    let count = 0;
    const rows = Array.from({ length: 20 }, (_value, id) => [id, 1, 0, 1, 0, 'X']);
    const counted = {
      id: 'wide',
      nodes: [{ id: 1, type: 'KSampler' }],
      get links() {
        count++;
        return rows;
      },
    };
    assert.equal(workflowGraph(instancesOf(instances, counted)).nodes.length, instances);
    return count;
  };
  assert.ok(reads(2) > 0, 'the links are read');
  assert.equal(reads(50), reads(2), 'fifty instances read the links as often as two');
  // The shape that took seconds, then gigabytes: links read again for every instance.
  for (const [instances, links, milliseconds] of [
    [1000, 20_000, 1000],
    [3000, 50_000, 2000],
  ] as const) {
    const wide = {
      id: 'wide',
      nodes: [{ id: 1, type: 'KSampler' }],
      links: Array.from({ length: links }, (_value, id) => [id, 1, 0, 1, 0, 'X']),
    };
    const workflow = instancesOf(instances, wide);
    globalThis.gc?.();
    const before = process.memoryUsage().heapUsed,
      start = performance.now();
    const graph = workflowGraph(workflow);
    const took = performance.now() - start,
      grew = process.memoryUsage().heapUsed - before;
    assert.equal(graph.note, '');
    assert.equal(graph.nodes.length, instances);
    assert.ok(took < milliseconds, `${instances} instances of ${links} links took ${took} ms`);
    // Unshared, the smaller case alone held 20 million link rows.
    assert.ok(grew < 256 * 1024 * 1024, `the heap grew by ${grew} bytes`);
  }
});

test('an output of a subgraph instance is still read through the link into its output node', () => {
  const inner = {
    id: 'inner',
    outputNode: { id: -20 },
    nodes: [{ id: 5, type: 'CLIPTextEncode', outputs: [{ type: 'CONDITIONING' }] }],
    links: [
      [1, 5, 0, -20, 0, 'CONDITIONING'],
      [2, 5, 0, -20, 1, 'CONDITIONING'],
      [3, 5, 0, 99, 0, 'CONDITIONING'],
    ],
  };
  const workflow = {
    id: 'root',
    nodes: [
      { id: 1, type: 'inner' },
      { id: 2, type: 'KSampler', inputs: [{ name: 'positive', type: 'CONDITIONING', link: 7 }] },
      { id: 3, type: 'KSampler', inputs: [{ name: 'positive', type: 'CONDITIONING', link: 8 }] },
    ],
    links: [
      [7, 1, 0, 2, 0, 'CONDITIONING'],
      [8, 1, 2, 3, 0, 'CONDITIONING'],
    ],
    definitions: { subgraphs: [inner] },
  };
  const graph = workflowGraph(workflow);
  const encoder = graph.nodes.find((node) => node.type === 'CLIPTextEncode')!;
  const [first, second] = graph.nodes.filter((node) => node.type === 'KSampler');
  assert.deepEqual(first.sources.get('positive'), { key: encoder.key, slot: 0 });
  assert.equal(second.sources.get('positive'), null, 'slot 2 has no link into the output node');
});

test('root inputs count toward the wire limit and a smaller later instance can still fit', () => {
  const inputs = (length: number) =>
    Array.from({ length }, (_, i) => ({ name: 'in' + i, link: 1 }));
  const child = (id: string, count: number) => ({
    id,
    nodes: [{ id: 1, type: id + 'Leaf', inputs: inputs(count) }],
    links: [],
  });
  const wide = child('wide', 1000);
  const root = { id: 200, type: 'RootNode', inputs: inputs(1000) };
  const workflow = instancesOf(199, wide);
  workflow.nodes.push(root);
  const count = (graph: ReturnType<typeof workflowGraph>, type: string) =>
    graph.nodes.filter((node) => node.type === type).length;
  // The root and 199 instances use exactly 200,000 wired inputs.
  const exact = workflowGraph(workflow);
  assert.equal(exact.note, '');
  assert.equal(count(exact, 'wideLeaf'), 199);
  root.inputs.push({ name: 'extra', link: 1 });
  const over = workflowGraph(workflow);
  assert.equal(over.note, GRAPH_WIRES_LIMITED);
  assert.equal(count(over, 'wideLeaf'), 198);
  assert.equal(count(over, 'wide'), 1);
  // The unopened instance spent nothing. Another 999 wires fit, then no more.
  workflow.definitions.subgraphs.push(child('small', 999), child('last', 1));
  workflow.nodes.push({ id: 201, type: 'small' }, { id: 202, type: 'last' });
  const partial = workflowGraph(workflow);
  assert.equal(partial.note, GRAPH_WIRES_LIMITED);
  assert.equal(count(partial, 'smallLeaf'), 1);
  assert.equal(count(partial, 'last'), 1);
  workflow.definitions.subgraphs.push({
    id: 'many',
    nodes: Array.from({ length: 9700 }, (_, id) => ({ id, type: 'KSampler' })),
    links: [],
  });
  workflow.nodes.push({ id: 203, type: 'many' });
  assert.equal(workflowGraph(workflow).note, GRAPH_LIMITED);
});

test('the wire warning includes the root and explains what Studio skips', () => {
  assert.match(GRAPH_WIRES_LIMITED, /counting the root and each open instance/i);
  assert.match(GRAPH_WIRES_LIMITED, /(?:^|\. )Smaller subgraphs may still fit\./);
  assert.match(GRAPH_WIRES_LIMITED, /200,000 wired inputs/);
  assert.match(GRAPH_WIRES_LIMITED, /skip.*subgraph/i);
  assert.match(GRAPH_WIRES_LIMITED, /field names and prompt roles.*incomplete/);
  assert.match(GRAPH_WIRES_LIMITED, /workflow.*sent whole/i);
  assert.doesNotMatch(GRAPH_WIRES_LIMITED, /first of them only|refuse|does not run/i);
});

test('many instances of a definition with many wired inputs stop at the wire budget', () => {
  const wired = {
    id: 'wired',
    links: [[1, 2, 0, 1, 0, 'X']],
    nodes: [
      {
        id: 1,
        type: 'KSampler',
        inputs: Array.from({ length: 1000 }, (_value, id) => ({ name: `in${id}`, link: 1 })),
      },
    ],
  };
  const under = workflowGraph(instancesOf(GRAPH_WIRE_BUDGET / 1000, wired));
  assert.equal(under.note, '');
  assert.equal(under.nodes.length, GRAPH_WIRE_BUDGET / 1000);
  const start = performance.now();
  const over = workflowGraph(instancesOf(GRAPH_WIRE_BUDGET / 1000 + 300, wired));
  assert.ok(performance.now() - start < 2000);
  assert.equal(over.limited, true);
  assert.equal(over.note, GRAPH_WIRES_LIMITED);
  assert.equal(
    over.nodes.filter((node) => node.type === 'KSampler').length,
    GRAPH_WIRE_BUDGET / 1000,
  );
  // This workflow has few nodes, so the note does not claim the companion refuses it.
  assert.doesNotMatch(GRAPH_WIRES_LIMITED, /does not run/);
});

/** `length` Reroutes in a row after a Source, and one node whose `wide` inputs read the row's end. */
function row(length: number, wide: number, onStep = () => {}) {
  const reroute = (id: number) => ({
    id,
    type: 'Reroute',
    // Read each time a wire is followed through this node.
    get inputs() {
      if (id === length) onStep();
      return [{ name: '', link: id }];
    },
  });
  return {
    id: 'row',
    nodes: [
      { id: 0, type: 'Source', outputs: [{ type: 'X' }] },
      ...Array.from({ length }, (_value, id) => reroute(id + 1)),
      {
        id: 9000,
        type: 'KSampler',
        inputs: Array.from({ length: wide }, (_value, id) => ({
          name: `in${id}`,
          link: length + 1,
        })),
      },
    ],
    // Link n runs from node n - 1 into node n; the last link runs from the last Reroute.
    links: [
      ...Array.from({ length }, (_value, id) => [id + 1, id, 0, id + 1, 0, 'X']),
      [length + 1, length, 0, 9000, 0, 'X'],
    ],
  };
}

test('a long row of reroutes read by many inputs is followed once for each instance', () => {
  // By a count first: the row's last Reroute is passed as often for 400 readers as for one.
  const steps = (wide: number) => {
    let count = 0;
    const graph = workflowGraph(
      instancesOf(
        3,
        row(50, wide, () => count++),
      ),
    );
    const samplers = graph.nodes.filter((node) => node.type === 'KSampler');
    assert.equal(samplers.length, 3);
    for (const sampler of samplers) {
      assert.equal(sampler.sources.size, wide);
      const source = JSON.stringify([...sampler.path, '0']);
      for (const found of sampler.sources.values())
        assert.deepEqual(found, { key: source, slot: 0 });
    }
    return count;
  };
  assert.ok(steps(1) > 0, 'the row is followed');
  assert.equal(steps(400), steps(1), '400 readers follow the row as often as one');
  // Each of 39 copies has 252 inner nodes and one instance node at the root.
  // That totals 9,867 nodes and 39 times 5,050 wired inputs, 196,950.
  const workflow = instancesOf(39, row(250, 4800));
  const start = performance.now();
  const graph = workflowGraph(workflow);
  const took = performance.now() - start;
  assert.equal(graph.note, '');
  assert.equal(graph.nodes.filter((node) => node.type === 'KSampler').length, 39);
  assert.ok(took < 1000, `the row took ${took} ms`);
});

test('an unresolved row is followed just as often for one reader as for many', () => {
  const reads = (width: number) => {
    let steps = 0;
    const chain = row(8, width, () => steps++);
    chain.links.shift();
    const sampler = workflowGraph(chain).nodes.find((node) => node.id === '9000')!;
    assert.deepEqual([...sampler.sources.values()], Array(width).fill(null));
    return steps;
  };
  assert.ok(reads(1) > 0);
  assert.equal(reads(32), reads(1));
});

test('a wire reads nothing past 257 slots, whichever wire is followed first', () => {
  // Each tap reads the row at one place: the Source is 256 slots from Reroute 256.
  for (const taps of [
    [300, 257, 256, 1],
    [1, 256, 257, 300],
  ]) {
    const { nodes, links } = row(300, 0);
    nodes.push({
      id: 9001,
      type: 'KSampler',
      inputs: taps.map((at) => ({ name: `at${at}`, link: 1000 + at })),
    });
    for (const at of taps) links.push([1000 + at, at, 0, 9001, 0, 'X']);
    const sampler = workflowGraph({ id: 'root', nodes, links }).nodes.find(
      (node) => node.id === '9001',
    )!;
    const source = { key: JSON.stringify(['0']), slot: 0 };
    assert.deepEqual(sampler.sources.get('at1'), source);
    assert.deepEqual(sampler.sources.get('at256'), source);
    assert.equal(sampler.sources.get('at257'), null);
    assert.equal(sampler.sources.get('at300'), null);
  }
});

test('a row that turns back on itself reads nothing, from any place on it', () => {
  const loop = {
    id: 'root',
    nodes: [
      { id: 1, type: 'Reroute', inputs: [{ name: '', link: 2 }] },
      { id: 2, type: 'Reroute', inputs: [{ name: '', link: 1 }] },
      {
        id: 3,
        type: 'KSampler',
        inputs: [
          { name: 'a', link: 3 },
          { name: 'b', link: 4 },
        ],
      },
    ],
    links: [
      [1, 1, 0, 2, 0, 'X'],
      [2, 2, 0, 1, 0, 'X'],
      [3, 2, 0, 3, 0, 'X'],
      [4, 1, 0, 3, 1, 'X'],
    ],
  };
  // In a process of its own, with a small heap and a time limit: a reader that followed the
  // row for ever would hold this test file, where here it ends the child and fails the test.
  const script = `import(${JSON.stringify(new URL('./workflowGraph.ts', import.meta.url).href)}).then(
    ({ workflowGraph }) => {
      const reader = workflowGraph(${JSON.stringify(loop)}).nodes.find((node) => node.id === '3');
      console.log(JSON.stringify([...reader.sources.values()]));
    })`;
  const run = spawnSync(
    process.execPath,
    ['--experimental-strip-types', '--max-old-space-size=64', '-e', script],
    { encoding: 'utf8', timeout: 5000 },
  );
  assert.equal(
    run.stdout.trim(),
    '[null,null]',
    `the reader ended with ${run.status ?? run.signal}`,
  );
});
