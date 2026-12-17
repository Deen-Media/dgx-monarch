import test from 'node:test';
import assert from 'node:assert/strict';
import { emptyDraft, restoreDraft } from './model.ts';
import { readFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import {
  GRAPH_NODE_BUDGET,
  GRAPH_WIRE_BUDGET,
  GRAPH_LIMITED,
  GRAPH_WIRES_LIMITED,
  workflowGraph,
} from './workflowGraph.ts';
import { renderComponent, visibleText } from './renderHarness.js';

/** A workflow of `levels` definitions, each holding two instances of the next: 2**levels samplers. */
function nested(levels: number) {
  const subgraphs = Array.from({ length: levels }, (_value, level) => {
    const next = level + 1 < levels ? `g${level + 1}` : 'KSampler';
    return {
      id: `g${level}`,
      nodes: [
        { id: 1, type: next },
        { id: 2, type: next },
      ],
      links: [],
    };
  });
  return { id: 'root', nodes: [{ id: 1, type: 'g0' }], links: [], definitions: { subgraphs } };
}

test('a workflow that nests reused subgraphs a few deep expands whole, as before', () => {
  const graph = workflowGraph(nested(3));
  assert.equal(graph.limited, false);
  assert.equal(graph.nodes.length, 8);
  assert.deepEqual(
    graph.nodes.map((node) => node.type),
    Array(8).fill('KSampler'),
  );
  assert.deepEqual(graph.nodes[0].path, ['1', '1', '1']);
  assert.deepEqual(graph.nodes[7].path, ['1', '2', '2']);
  // Twelve levels is 4096 samplers and 8191 node instances: still under the budget.
  const large = workflowGraph(nested(12));
  assert.equal(large.limited, false);
  assert.equal(large.nodes.length, 4096);
});

test('a small file that doubles its work at each level stops at the budget and says so', () => {
  // Under 3 KB of JSON; unbounded, 28 levels would be about 270 million nodes and hang the page.
  for (const levels of [16, 18, 28]) {
    const workflow = nested(levels);
    assert.ok(JSON.stringify(workflow).length < 3000);
    const graph = workflowGraph(workflow);
    assert.equal(graph.limited, true, `${levels} levels`);
    assert.equal(graph.note, GRAPH_LIMITED);
    // An instance that would pass the budget is not opened, so the count never passes it.
    assert.ok(graph.nodes.length <= GRAPH_NODE_BUDGET, `${graph.nodes.length} nodes`);
    // What was opened is still there: the first branch is followed to the budget.
    assert.ok(graph.nodes.length > 0);
  }
  // A flat workflow with more nodes than the budget skips nothing, so it is not limited.
  const flat = {
    id: 'root',
    links: [],
    nodes: Array.from({ length: GRAPH_NODE_BUDGET + 50 }, (_value, id) => ({
      id,
      type: 'KSampler',
    })),
  };
  const graph = workflowGraph(flat);
  assert.equal(graph.limited, false);
  assert.equal(graph.nodes.length, GRAPH_NODE_BUDGET + 50);
});

/** `count` instances, at the root, of one definition. */
const instancesOf = (count: number, definition: Record<string, unknown>) => ({
  id: 'root',
  links: [],
  nodes: Array.from({ length: count }, (_value, id) => ({ id, type: definition.id })),
  definitions: { subgraphs: [definition] },
});

test('the budget counts nodes as the companion does, the root and every instance, not instances', () => {
  const hundred = {
    id: 'big',
    links: [],
    nodes: Array.from({ length: 100 }, (_value, id) => ({ id, type: 'KSampler' })),
  };
  // 99 root nodes and 99 times 100: 9,999 nodes, which the companion compiles.
  const under = workflowGraph(instancesOf(99, hundred));
  assert.equal(under.note, '');
  assert.equal(under.nodes.length, 9900);
  // 100 root nodes and 100 times 100: 10,100 nodes, which the companion refuses.
  const over = workflowGraph(instancesOf(100, hundred));
  assert.equal(over.note, GRAPH_LIMITED);
  // 99 instances fit (100 + 9,900 nodes); the last would pass the bound and stays one node.
  assert.equal(over.nodes.filter((node) => node.type === 'KSampler').length, 9900);
  assert.equal(over.nodes.filter((node) => node.type === 'big').length, 1);
});

test('a workflow one node past the bound shows the note, as the companion refuses it', () => {
  const hundred = {
    id: 'big',
    links: [],
    nodes: Array.from({ length: 100 }, (_value, id) => ({ id, type: 'KSampler' })),
  };
  // 99 instances and two plain nodes at the root: 101 and 99 times 100 is 10,001 nodes.
  const workflow = instancesOf(99, hundred);
  workflow.nodes.push({ id: 200, type: 'KSampler' }, { id: 201, type: 'KSampler' });
  const over = workflowGraph(workflow);
  assert.equal(over.note, GRAPH_LIMITED);
  assert.equal(over.nodes.filter((node) => node.type === 'big').length, 1);
  // One plain node fewer is 10,000 nodes, which the companion compiles.
  workflow.nodes.pop();
  assert.equal(workflowGraph(workflow).note, '');
});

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

test('expansion stops at depth 32 or the first repeated ancestor on each path', () => {
  const subgraphs = Array.from({ length: 33 }, (_, i) => ({
    id: `level${i}`,
    nodes: [{ id: 1, type: `level${i + 1}` }],
    links: [],
  }));
  const root = instancesOf(2, subgraphs[0]);
  root.definitions.subgraphs = subgraphs;
  const leaves = () => workflowGraph(root).nodes.map((node) => [node.path.length, node.type]);
  assert.deepEqual(leaves(), [[32, 'level32'], [32, 'level32']]);
  subgraphs[2].nodes[0].type = 'level0';
  assert.deepEqual(leaves(), [[3, 'level0'], [3, 'level0']]);
});

test('a definition skipped for its wires counts descendants only to the usual depth and cycle', () => {
  const subgraphs = Array.from({ length: 33 }, (_, i) => ({
    id: `level${i}`,
    nodes: [{ id: 1, type: `level${i + 1}`, inputs: [] as { link: number }[] }],
    links: [],
  }));
  subgraphs[0].nodes[0].inputs = Array(GRAPH_WIRE_BUDGET + 1).fill({ link: 1 });
  const root = instancesOf(1, subgraphs[0]);
  root.definitions.subgraphs = subgraphs;
  // The root and 32 opened definitions fit exactly. Counting a 33rd would claim a refusal.
  for (let id = 1; id < GRAPH_NODE_BUDGET - 32; id++) root.nodes.push({ id, type: 'Plain' });
  assert.equal(workflowGraph(root).note, GRAPH_WIRES_LIMITED);
  root.nodes.push({ id: 10001, type: 'Plain' });
  assert.equal(workflowGraph(root).note, GRAPH_LIMITED);
  subgraphs[2].nodes[0].type = 'level0';
  assert.equal(workflowGraph(root).note, GRAPH_WIRES_LIMITED);
});

test('a later wire limit cannot hide a node refusal or require further descendant lookups', () => {
  let reads = 0;
  const oversized = {
    id: 'oversized',
    nodes: Array.from({ length: GRAPH_NODE_BUDGET }, (_, id) => ({ id, type: 'Plain' })),
  };
  const wide = {
    id: 'wide',
    nodes: [
      { id: 1, type: 'tail', inputs: Array(GRAPH_WIRE_BUDGET + 1).fill({ link: 1 }) },
    ],
  };
  const tail = {
    id: 'tail',
    nodes: [{ id: 1, type: 'Plain' }],
    get links() {
      reads++;
      return [];
    },
  };
  const root = instancesOf(1, oversized);
  root.nodes.push({ id: 1, type: 'wide' });
  root.definitions.subgraphs.push(wide, tail);
  assert.equal(workflowGraph(root).note, GRAPH_LIMITED);
  assert.equal(reads, 0);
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

test('a workflow past both budgets shows the note for the bound the companion refuses at', () => {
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
  // One instance of a definition that holds 9,000 instances of `wired`: 18,001 nodes.
  const holder = {
    id: 'holder',
    links: [],
    nodes: Array.from({ length: 9000 }, (_value, id) => ({ id, type: 'wired' })),
  };
  const flat = workflowGraph({
    id: 'root',
    links: [],
    nodes: [{ id: 1, type: 'holder' }],
    definitions: { subgraphs: [holder, wired] },
  });
  assert.equal(flat.note, GRAPH_LIMITED);
  // The nodes past the bound sit one level under an instance left unopened for its wires:
  // 200 instances of `wired` reach the wire budget, then `deep` holds one wire and two
  // instances of a definition of `size` nodes.
  const nested = (size: number, mode = 0, plain = 0) => {
    const block = {
      id: 'block',
      links: [],
      nodes: Array.from({ length: size }, (_value, id) => ({ id, type: 'KSampler' })),
    };
    const deep = {
      id: 'deep',
      links: [[1, 2, 0, 1, 0, 'X']],
      nodes: [
        { id: 1, type: 'KSampler', inputs: [{ name: 'in', link: 1 }] },
        { id: 2, type: 'block', mode },
        { id: 3, type: 'block', mode },
      ],
    };
    const root = instancesOf(GRAPH_WIRE_BUDGET / 1000, wired);
    root.nodes.push({ id: 5000, type: 'deep' });
    for (let id = 0; id < plain; id++) root.nodes.push({ id: 6000 + id, type: 'KSampler' });
    root.definitions.subgraphs.push(deep, block);
    return workflowGraph(root);
  };
  // 201 at the root, 200 in the opened instances, 3 in `deep` and twice 4,798: 10,000 nodes.
  assert.equal(nested(4798).note, GRAPH_WIRES_LIMITED);
  // One plain node more at the root is 10,001, which the companion refuses.
  assert.equal(nested(4798, 0, 1).note, GRAPH_LIMITED);
  // One node more in each block is 10,002, which it refuses too.
  assert.equal(nested(4799).note, GRAPH_LIMITED);
  // A bypassed instance opens nothing in the companion either, so it is not counted.
  assert.equal(nested(4799, 4).note, GRAPH_WIRES_LIMITED);
});

test('a restored graph can exceed the stored limit before expansion is checked', async () => {
  const nodes = (count: number) =>
    Array.from({ length: count }, (_, id) => ({ id, type: 'Plain' }));
  const graph = (workflow: unknown) =>
    workflowGraph(restoreDraft({ workflowName: 'restored.json', workflow }).workflow);

  // Neither an oversized flat graph nor an unused definition leaves a gap in this view.
  for (const count of [10_000, 10_001]) {
    const flat = graph({ nodes: nodes(count) });
    assert.equal(flat.nodes.length, count);
    assert.equal(flat.limited, false);
    assert.equal(flat.note, '');
  }
  const unused = { id: 'unused', nodes: nodes(10_000) };
  const complete = graph({ nodes: nodes(1), definitions: { subgraphs: [unused] } });
  assert.equal(complete.nodes.length, 1);
  assert.equal(complete.limited, false);
  assert.equal(complete.note, '');

  // Two hosts plus two instances of 4,999 nodes fit exactly. One more root node
  // exceeds only the expanded limit. The unused definition then exceeds both.
  const workflow = instancesOf(2, { id: 'shared', nodes: nodes(4_999) });
  assert.equal(graph(workflow).note, '');
  workflow.nodes.push({ id: 2, type: 'Plain' });
  assert.equal(graph(workflow).note, GRAPH_LIMITED);
  workflow.definitions.subgraphs.push(unused);
  const both = graph(workflow);
  assert.equal(both.limited, true);
  assert.equal(both.note, GRAPH_LIMITED);

  const index = await readFile(
    new URL('../../src/dgx_monarch/studio/workflows.py', import.meta.url),
    'utf8',
  );
  const stored = /WorkflowError\("(Workflow exceeds 10000 nodes)"\)/.exec(index)![1];
  assert.ok(both.note.includes(`"${stored}"`), both.note);
  assert.match(both.note, /stored/i);
  assert.doesNotMatch(both.note, /Generate and Review settings answer "Expanded/);
});

test('the note for the node bound says what the companion does with such a workflow', async () => {
  const compiler = await readFile(
    new URL('../../src/dgx_monarch/studio/subgraph_compile.py', import.meta.url),
    'utf8',
  );
  assert.ok(compiler.includes('> 10000:'), 'the companion still bounds at 10,000 nodes');
  const refusal = /WorkflowError\("(Expanded workflow exceeds 10000 nodes)"\)/.exec(compiler)![1];
  assert.ok(GRAPH_LIMITED.includes(`"${refusal}"`), 'the note quotes the companion');
  assert.match(GRAPH_LIMITED, /the companion does not run a workflow that expands past 10,000/i);
  assert.doesNotMatch(GRAPH_LIMITED, /still send/);
});

test('Create says when the workflow was too large to read whole', async () => {
  const props = (workflow: unknown) => ({
    client: {},
    draft: { ...emptyDraft(), workflow, workflowName: 'nested', values: {} },
    bindings: [],
    rawWorkflow: '',
    controlTab: 'inputs',
    bindingErrors: [],
    catalog: {},
    connections: [],
    workflows: [],
    workflowId: '',
    requestLimit: 4 * 1024 * 1024,
    dirty: false,
    busy: false,
    pending: false,
    driverState: 'connected',
    changeDraft() {},
    inspect: async () => {},
    fail() {},
    prepareJob: async () => {},
  });
  assert.match(GRAPH_LIMITED, /^This workflow nests its subgraphs into more than 10,000 nodes, /);
  const limited = await renderComponent('./views/Generation.svelte', props(nested(18)));
  assert.ok(visibleText(limited).includes(GRAPH_LIMITED));
  assert.match(limited, /<p class="warning" role="status">This workflow nests its subgraphs/);
  const ordinary = await renderComponent('./views/Generation.svelte', props(nested(3)));
  assert.equal(visibleText(ordinary).includes('nests its subgraphs'), false);
});
