import type { Binding } from './model.ts';
import type { GraphNode } from './workflowGraph.ts';

/** One name for a node of one subgraph instance: the instance ids on the way to it, then its own. */
export const keyOf = (path: string[], id: string) => JSON.stringify([...path, id]);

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
