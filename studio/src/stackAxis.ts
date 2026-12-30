import { bindingIndex, nodeName } from './graphBindings.ts';
import type { Binding, Draft } from './model.ts';
import { workflowGraph } from './workflowGraph.ts';
import { LORA_SLOT_CLASSES } from './workflowInspector.ts';

/** The loader inputs a LoRA stack writes (lora_graph.apply_loras). */
const STACK_INPUTS = ['lora_name', 'strength_model', 'strength_clip'];

/**
 * The inputs that the draft's LoRA stack writes over, by binding id, each with the loader input it
 * is: the loader's own, or the value of a primitive that feeds one. The stack fills every LoRA
 * loader after a cell's values are in place, and a stack with every entry off still sets each
 * strength to 0. An axis on such an input would run equal cells under different headings, so the
 * companion refuses it (lora_graph.stack_inputs), and Grids says so before. A Python test holds
 * the two to the same inputs.
 */
export function stackedInputs(
  draft: Pick<Draft, 'lora_stack' | 'workflow'>,
  bindings: Binding[],
): Map<string, string> {
  const found = new Map<string, string>();
  if (!draft.lora_stack.length) return found;
  const inputs = bindingIndex(bindings);
  const graph = workflowGraph(draft.workflow);
  for (const node of graph.nodes) {
    if (!LORA_SLOT_CLASSES.has(node.type)) continue;
    const own = inputs(node);
    for (const name of STACK_INPUTS) {
      const binding = own.get(name);
      if (!binding) continue;
      const loader = `${name} of node ${nodeName(node)} (${node.type})`;
      found.set(binding.id, loader);
      const source = node.sources.get(name);
      const primitive = source?.primitive ? graph.byKey.get(source.key) : undefined;
      const feed = primitive && inputs(primitive).get('value');
      if (feed) found.set(feed.id, loader);
    }
  }
  return found;
}

/** What stands at an axis whose input the stack writes over, in the companion's words, or ''. */
export function stackedAxisNote(axis: string, stacked: Map<string, string>): string {
  const loader = stacked.get(axis);
  if (!loader) return '';
  return `An axis cannot set ${loader}: this draft has a LoRA stack, which writes its own file and strengths into that loader in every cell. Set them in the stack on the LoRAs tab, or take every LoRA off the stack to use this axis.`;
}

/** Why Validate every cell waits for an axis the stack writes over, or ''. */
export function stackedAxisBlocker(
  axes: { axisA: string; axisB: string },
  stacked: Map<string, string>,
): string {
  const held = [stacked.has(axes.axisA) ? 'A' : '', stacked.has(axes.axisB) ? 'B' : ''];
  const [first] = held.filter(Boolean);
  return first
    ? `Axis ${first} varies an input that the LoRA stack sets. Choose another input, or empty the stack.`
    : '';
}
