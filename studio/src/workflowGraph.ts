import type { Binding } from './model.ts';

/** The driver's node schemas, as the catalog carries them: inputs, outputs and output nodes. */
export interface NodeSchema {
  input?: { required?: Record<string, unknown>; optional?: Record<string, unknown> };
  output?: unknown[];
  output_node?: boolean;
}
export type ObjectInfo = Record<string, NodeSchema>;

/** Where a wired input reads from: a running node's output slot, or a primitive's value. */
export interface Source {
  key: string;
  slot: number;
  /** The wire comes from a PrimitiveNode, which holds a value and does not run. */
  primitive?: boolean;
}

/** One node that runs, or a primitive that holds a value, in one instance of its graph. */
export interface GraphNode {
  /** The root graph's id, or the id of the subgraph definition that holds the node. */
  graphId: string;
  /** The host subgraph instance node ids from the root graph down; empty at the root. */
  path: string[];
  id: string;
  /** Unique across instances: the path and the node id. */
  key: string;
  /** The node class. */
  type: string;
  /** Each wired input's source; null when the wire reaches nothing that runs. */
  sources: Map<string, Source | null>;
  /** Output slots that a running node reads. */
  used: Set<number>;
  /** Socket types by input name, and output types by slot. */
  inputTypes: Map<string, string>;
  outputTypes: string[];
}

/** The nodes that run, as the companion compiles the graph, and who reads whom. */
export interface WorkflowGraph {
  nodes: GraphNode[];
  byKey: Map<string, GraphNode>;
  /** The nodes that read each node's outputs, by the source node's key. */
  readers: Map<string, GraphNode[]>;
  /** Some subgraph instances were left unopened, because the workflow passed a budget. */
  limited: boolean;
  /** What Create says about it: GRAPH_LIMITED, GRAPH_WIRES_LIMITED, or '' for a graph read whole. */
  note: string;
}

/**
 * How many node instances one workflow may expand to: the companion's own bound, past which it
 * refuses to compile the workflow. Each instance of a reused subgraph is opened on its own, so
 * a definition that holds two instances of the next doubles the work at every level: a file of
 * a few kilobytes can ask for millions of nodes, on the page's own thread. A real workflow that
 * nests reused subgraphs two or three deep expands to a few hundred.
 */
export const GRAPH_NODE_BUDGET = 10_000;
/**
 * When opening a subgraph, count the wired inputs at the root and in each open instance.
 * The root itself is always read. Each wired input is followed
 * to its source for every instance, so a definition with many wired inputs and many instances
 * multiplies the work without passing the node bound. Twenty wires a node at the node bound.
 */
export const GRAPH_WIRE_BUDGET = 200_000;
/** What Create says when the node budget stopped the expansion. */
export const GRAPH_LIMITED =
  'This workflow nests its subgraphs into more than 10,000 nodes, so field names and prompt roles may be incomplete. The companion does not run a workflow that expands past 10,000 nodes. It checks stored nodes first, including unused definitions ("Workflow exceeds 10000 nodes"), then expanded nodes ("Expanded workflow exceeds 10000 nodes").';
/** What Create says when the wire budget stopped the expansion. */
export const GRAPH_WIRES_LIMITED =
  'Studio skips subgraphs that would take the total past 200,000 wired inputs, counting the root and each open instance. Smaller subgraphs may still fit. Some field names and prompt roles may be incomplete. The workflow itself is sent whole.';

/** How many slots a wire may pass on its way to its source. */
const WIRE_HOPS = 257;

type Json = Record<string, any>;
type Row = [string, number, string, number];
const isObject = (value: unknown): value is Json =>
  value !== null && typeof value === 'object' && !Array.isArray(value);
const keyOf = (path: string[], id: string) => JSON.stringify([...path, id]);
const PASSIVE = new Set(['Reroute', 'Note', 'MarkdownNote']);
const inactive = (node: Json) => node.mode === 2 || node.mode === 4;

/** ComfyUI's API prompt: every entry but `extra` is a node with a class_type, as the companion reads it. */
function apiNodes(workflow: Json): [string, Json][] | null {
  const entries = Object.entries(workflow).filter(
    ([key, node]) => !(key === 'extra' && isObject(node) && !('class_type' in node)),
  );
  return entries.length &&
    entries.every(([, node]) => isObject(node) && typeof node.class_type === 'string')
    ? entries
    : null;
}

/** Every input the class declares, required and optional, with its raw schema. */
export function declaredInputs(
  info: ObjectInfo | undefined,
  type: string,
): Record<string, unknown> {
  const schema = info?.[type]?.input;
  return { ...(schema?.required ?? {}), ...(schema?.optional ?? {}) };
}

function schemaTypes(info: ObjectInfo | undefined, type: string) {
  const inputs = Object.entries(declaredInputs(info, type)).flatMap(([name, spec]) =>
    Array.isArray(spec) && typeof spec[0] === 'string' ? [[name, spec[0]] as [string, string]] : [],
  );
  const outputs = info?.[type]?.output ?? [];
  return { inputTypes: new Map(inputs), outputTypes: outputs.map(String) };
}

function link(row: unknown): [string, Row] | null {
  const values = Array.isArray(row)
    ? row.slice(0, 5)
    : isObject(row)
      ? ['id', 'origin_id', 'origin_slot', 'target_id', 'target_slot'].map((key) => row[key])
      : [];
  const [id, source, slot, target, targetSlot] = values;
  return id == null || source == null || target == null
    ? null
    : [String(id), [String(source), Number(slot), String(target), Number(targetSlot)]];
}

/** What one graph definition holds, read once and shared by every instance of it. */
interface Definition {
  nodes: Map<string, Json>;
  links: Map<string, Row>;
  /** The links into the definition's output node, by the output slot they feed. */
  exits: Map<number, Row[]>;
  /** How many inputs of its nodes carry a link. */
  wires: number;
  /** Only the linked sockets need source resolution in each instance. */
  shapes: Map<string, Pick<GraphNode, 'inputTypes' | 'outputTypes'> & { wired: Json[] }>;
}

interface Context {
  gid: string;
  graph: Json;
  path: string[];
  /** The definition's own maps: shared between its instances, never changed. */
  nodes: Map<string, Json>;
  links: Map<string, Row>;
  exits: Map<number, Row[]>;
  shapes: Definition['shapes'];
  children: Map<string, Context>;
  parent?: Context;
  host?: Json;
}

/**
 * The workflow's running nodes. A UI workflow expands only the subgraphs that an active instance
 * reaches from the root graph, as the companion's compiler does: muted and bypassed nodes neither
 * run nor open their subgraphs, and a definition no instance uses never runs. Each wired input is
 * followed through reroutes, bypassed nodes and subgraph boundaries to the node it reads.
 */
export function workflowGraph(workflow: Json | null | undefined, info?: ObjectInfo): WorkflowGraph {
  const nodes: GraphNode[] = [];
  const byKey = new Map<string, GraphNode>();
  const readers = new Map<string, GraphNode[]>();
  const add = (node: GraphNode) => {
    nodes.push(node);
    byKey.set(node.key, node);
  };
  const finish = () => {
    for (const node of nodes)
      for (const source of node.sources.values()) {
        const from = source && !source.primitive ? byKey.get(source.key) : undefined;
        if (!source || !from) continue;
        from.used.add(source.slot);
        if (!readers.has(from.key)) readers.set(from.key, []);
        readers.get(from.key)!.push(node);
      }
    return { nodes, byKey, readers, limited: !!note, note };
  };
  let note = '';
  if (!isObject(workflow)) return finish();
  const api = apiNodes(workflow);
  if (api) {
    for (const [id, raw] of api)
      add({
        graphId: 'root',
        path: [],
        id,
        key: keyOf([], id),
        type: raw.class_type,
        sources: new Map(),
        used: new Set(),
        ...schemaTypes(info, raw.class_type),
      });
    for (const [id, raw] of api)
      for (const [name, value] of Object.entries(isObject(raw.inputs) ? raw.inputs : {}))
        if (Array.isArray(value)) {
          const from = keyOf([], String(value[0]));
          byKey
            .get(keyOf([], id))!
            .sources.set(
              name,
              byKey.has(from) && Number.isInteger(value[1]) ? { key: from, slot: value[1] } : null,
            );
        }
    return finish();
  }
  // Index the graph definitions as the companion does: the root, its definitions and any graph
  // embedded in a node, each by its id or by the place that holds it.
  const graphs = new Map<string, Json>();
  const index = (graph: Json, fallback: string, depth: number) => {
    const gid = graph.id === undefined ? fallback : String(graph.id);
    if (depth > 32 || graphs.has(gid)) return;
    graphs.set(gid, graph);
    const definitions = isObject(graph.definitions) ? graph.definitions.subgraphs : undefined;
    (Array.isArray(definitions) ? definitions : []).forEach((item: unknown, i: number) => {
      if (isObject(item)) index(item, `${gid}/definition/${i}`, depth + 1);
    });
    for (const node of Array.isArray(graph.nodes) ? graph.nodes : [])
      if (isObject(node) && isObject(node.subgraph))
        index(node.subgraph, `${gid}/node/${node.id}`, depth + 1);
  };
  index(workflow, 'root', 0);
  const contexts: Context[] = [];
  // A definition's nodes and links are read once, however many instances open it: reading
  // them again for each instance let a file of many links and many instances hang the page.
  const definitions = new Map<string, Definition>();
  const definition = (gid: string): Definition => {
    const known = definitions.get(gid);
    if (known) return known;
    const graph = graphs.get(gid)!;
    const read: Definition = {
      nodes: new Map(),
      links: new Map(),
      exits: new Map(),
      wires: 0,
      shapes: new Map(),
    };
    for (const node of Array.isArray(graph.nodes) ? graph.nodes : []) {
      if (!isObject(node) || typeof node.type !== 'string') continue;
      read.nodes.set(String(node.id), node);
      for (const socket of Array.isArray(node.inputs) ? node.inputs : [])
        if (isObject(socket) && socket.link != null) read.wires++;
    }
    const exit = String(graph.outputNode?.id ?? '-20');
    for (const row of Array.isArray(graph.links) ? graph.links : []) {
      const parsed = link(row);
      if (!parsed) continue;
      read.links.set(...parsed);
    }
    for (const row of read.links.values()) {
      if (row[2] !== exit || Number.isNaN(row[3])) continue;
      if (!read.exits.has(row[3])) read.exits.set(row[3], []);
      read.exits.get(row[3])!.push(row);
    }
    definitions.set(gid, read);
    return read;
  };
  let opened = 0,
    wires = 0;
  /** The definition an active node opens as an instance, or '' when it opens none. */
  const opens = (gid: string, nid: string, node: Json, ancestry: Set<string>, depth: number) => {
    if (inactive(node)) return '';
    const child = isObject(node.subgraph)
      ? node.subgraph.id === undefined
        ? `${gid}/node/${nid}`
        : String(node.subgraph.id)
      : node.type;
    return graphs.has(child) && !ancestry.has(child) && child !== gid && depth < 32 ? child : '';
  };
  /**
   * Count an instance left unopened for its wires, and the instances under it, as the companion
   * counts them: it compiles the workflow whole, so its node bound may still refuse it.
   */
  const count = (gid: string, ancestry: Set<string>, depth: number) => {
    const { nodes } = definition(gid);
    opened += nodes.size;
    for (const [nid, node] of nodes) {
      if (note === GRAPH_LIMITED) return;
      const child = opens(gid, nid, node, ancestry, depth);
      if (!child) continue;
      if (opened + definition(child).nodes.size > GRAPH_NODE_BUDGET) note = GRAPH_LIMITED;
      else count(child, new Set([...ancestry, gid]), depth + 1);
    }
  };
  const expand = (
    gid: string,
    path: string[],
    ancestry: Set<string>,
    parent?: Context,
    host?: Json,
  ) => {
    const { nodes, links, exits, shapes, wires: own } = definition(gid);
    const context: Context = {
      gid,
      graph: graphs.get(gid)!,
      path,
      nodes,
      links,
      exits,
      shapes,
      children: new Map(),
      parent,
      host,
    };
    contexts.push(context);
    opened += nodes.size;
    wires += own;
    for (const [nid, node] of context.nodes) {
      const child = opens(gid, nid, node, ancestry, path.length);
      if (!child) continue;
      // An instance that would pass a budget stays unopened, and the result says which. The
      // node count is the companion's: every node of every instance, the root included. The
      // companion's refusal is the note that matters, so it replaces the note about wires.
      const next = definition(child);
      if (opened + next.nodes.size > GRAPH_NODE_BUDGET) note = GRAPH_LIMITED;
      else if (wires + next.wires > GRAPH_WIRE_BUDGET) {
        note ||= GRAPH_WIRES_LIMITED;
        count(child, new Set([...ancestry, gid]), path.length + 1);
      } else
        context.children.set(
          nid,
          expand(child, [...path, nid], new Set([...ancestry, gid]), context, node),
        );
    }
    return context;
  };
  expand(graphs.keys().next().value!, [], new Set());
  /** An output slot of a node in one instance, on the way to the node that makes its value. */
  interface Hop {
    context: Context;
    nid: string;
    slot: number;
  }
  const hop = (context: Context, id: unknown): Hop | null => {
    const row = context.links.get(String(id));
    return row ? { context, nid: row[0], slot: row[1] } : null;
  };
  // A host may be used by many slots. Keep its first socket for each name, even
  // when that socket is unlinked. Other instances can have different bindings.
  const hosts = new WeakMap<Json, Map<unknown, Json>>();
  function hostInput(host: Json, name: unknown) {
    let named = hosts.get(host);
    if (!named) {
      named = new Map();
      for (const input of host.inputs ?? []) {
        const key = input?.name;
        if (!named.has(key)) named.set(key, input);
      }
      hosts.set(host, named);
    }
    return named.get(name);
  }
  // A bypass carries a type through only when exactly one matching input
  // has a link. A third match must leave an ambiguous type unresolved.
  const bypasses = new WeakMap<Json, Map<unknown, Json | null>>();
  function bypassInput(node: Json, type: unknown) {
    let typed = bypasses.get(node);
    if (!typed) {
      typed = new Map();
      for (const input of node.inputs ?? []) {
        if (input?.link == null) continue;
        const key = input.type;
        typed.set(key, typed.has(key) ? null : input);
      }
      bypasses.set(node, typed);
    }
    return typed.get(type);
  }
  // Where an output slot's value comes from next, as the compiler's own source lookup decides:
  // another slot to follow, the node that makes the value, or nothing.
  const step = ({ context, nid, slot }: Hop): Hop | Source | null => {
    if (context.parent && nid === String(context.graph.inputNode?.id ?? '-10')) {
      const face = Array.isArray(context.graph.inputs) ? context.graph.inputs[slot] : undefined;
      const socket = context.host && hostInput(context.host, face?.name);
      return socket?.link != null ? hop(context.parent, socket.link) : null;
    }
    const node = context.nodes.get(nid);
    if (!node || node.mode === 2) return null;
    if (node.mode === 4) {
      const type = node.outputs?.[slot]?.type;
      const through = bypassInput(node, type);
      return through ? hop(context, through.link) : null;
    }
    const child = context.children.get(nid);
    if (child) {
      const rows = child.exits.get(slot) ?? [];
      return rows.length === 1 ? { context: child, nid: rows[0][0], slot: rows[0][1] } : null;
    }
    if (node.type === 'Reroute')
      return slot === 0 && node.inputs?.[0]?.link != null
        ? hop(context, node.inputs[0].link)
        : null;
    return {
      key: keyOf(context.path, nid),
      slot,
      ...(node.type === 'PrimitiveNode' ? { primitive: true } : {}),
    };
  };
  // Each slot is followed once, however many wires read it: its source is remembered with the
  // count of slots on the way, so a long row read by many inputs costs its length once.
  const found = new Map<string, { source: Source | null; hops: number }>();
  /** A wire's source. A way of more than WIRE_HOPS slots, or one that turns back, reads nothing. */
  const linked = (context: Context, id: unknown): Source | null => {
    const way: string[] = [];
    const seen = new Set<string>();
    let known: { source: Source | null; hops: number } | undefined;
    let at: Hop | Source | null = hop(context, id);
    while (at && 'context' in at) {
      const tag = keyOf(at.context.path, `${at.nid}#${at.slot}`);
      known = found.get(tag);
      if (known) break;
      if (seen.has(tag)) {
        at = null;
        break;
      }
      seen.add(tag);
      way.push(tag);
      at = step(at);
    }
    const end = known ?? { source: at as Source | null, hops: 0 };
    way.forEach((tag, i) =>
      found.set(tag, { source: end.source, hops: end.hops + way.length - i }),
    );
    return end.hops + way.length <= WIRE_HOPS ? end.source : null;
  };
  for (const context of contexts)
    for (const [nid, node] of context.nodes) {
      if (inactive(node) || context.children.has(nid) || PASSIVE.has(node.type)) continue;
      // A node's socket types are the same in every instance of its definition.
      let shape = context.shapes.get(nid);
      if (!shape) {
        const sockets: Json[] = (Array.isArray(node.inputs) ? node.inputs : []).filter(isObject);
        const fromSchema = schemaTypes(info, node.type);
        shape = {
          wired: sockets.filter((socket) => socket.link != null),
          inputTypes: sockets.some((socket) => socket.type)
            ? new Map(sockets.map((socket) => [String(socket.name), String(socket.type)]))
            : fromSchema.inputTypes,
          outputTypes:
            Array.isArray(node.outputs) && node.outputs.length
              ? node.outputs.map((socket: Json) => String(socket?.type))
              : fromSchema.outputTypes,
        };
        context.shapes.set(nid, shape);
      }
      add({
        graphId: context.gid,
        path: context.path,
        id: nid,
        key: keyOf(context.path, nid),
        type: node.type,
        sources: new Map(
          shape.wired.map((socket) => [String(socket.name), linked(context, socket.link)]),
        ),
        used: new Set(),
        inputTypes: shape.inputTypes,
        outputTypes: shape.outputTypes,
      });
    }
  return finish();
}

/** The running nodes of a workflow; see workflowGraph. */
export function graphNodes(workflow: Json | null | undefined, info?: ObjectInfo): GraphNode[] {
  return workflowGraph(workflow, info).nodes;
}

/**
 * A lookup of each node's bindings by input name. A binding names its node by graph id, subgraph
 * instance path and node id, so each instance of a repeated subgraph keeps its own bindings.
 */
export function bindingIndex(bindings: Binding[]): (node: GraphNode) => Map<string, Binding> {
  const index = new Map<string, Map<string, Binding>>();
  for (const binding of bindings) {
    if (!binding.node_id || !binding.input_name) continue;
    const key = `${binding.graph_id ?? ''}\u0000${keyOf(binding.instance_path ?? [], binding.node_id)}`;
    const own = index.get(key) ?? new Map<string, Binding>();
    if (!own.has(binding.input_name)) own.set(binding.input_name, binding);
    index.set(key, own);
  }
  const none = new Map<string, Binding>();
  return (node) =>
    index.get(`${node.graphId}\u0000${node.key}`) ?? index.get(`\u0000${node.key}`) ?? none;
}

/** The value a binding holds in the draft, or its graph value when the draft has none. */
export function currentValue(binding: Binding | undefined, values: Record<string, unknown>) {
  return binding ? (values[binding.id] ?? binding.value) : undefined;
}

/** A node's name for people: its id, after the subgraph instances that hold it. */
export function nodeName(node: GraphNode): string {
  return [...node.path, node.id].join('/');
}
