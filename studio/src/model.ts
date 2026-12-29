import { DRIVER_NOT_RUNNING } from './firstRun.ts';
import { writeBody } from './exactJson.ts';
import { bindingIndex, workflowGraph } from './workflowGraph.ts';

export interface Binding {
  id: string;
  aliases?: string[];
  label?: string;
  name?: string;
  input_name?: string;
  node_id?: string;
  /** The graph that holds the node: the root graph's id, or a subgraph definition's. */
  graph_id?: string;
  /** The subgraph instance node ids from the root graph down to the node; empty at the root. */
  instance_path?: string[];
  /** The compiled prompt node that receives this input; a subgraph instance gives it its own id. */
  execution_node_id?: string;
  type?: string;
  data_type?: string;
  value?: unknown;
  default?: unknown;
  options?: unknown[];
  enum?: unknown[];
  min?: number;
  max?: number;
  step?: number;
  description?: string;
  group?: string;
  status?: string;
  resolution_status?: string;
  resolved?: boolean;
  reason?: string | null;
  schema?: {
    type?: string;
    choices?: unknown[];
    min?: number;
    max?: number;
    step?: number;
    default?: unknown;
    /** A dynamic choice: changing it changes which child inputs the node declares. */
    dynamic?: boolean;
    /** Text the driver draws as a multi-line box, such as a prompt. */
    multiline?: boolean;
    /** Text whose {a|b} choices and comments ComfyUI's page resolves when it queues. */
    dynamicPrompts?: boolean;
    /** A number ComfyUI's page can change after each run; the schema names the first setting. */
    control_after_generate?: unknown;
  };
  required?: boolean;
  validation?: {
    min?: number;
    max?: number;
    step?: number;
    options?: unknown[];
    /** A required value may not be empty text, as management operations require. */
    nonEmpty?: boolean;
  };
  display?: {
    label?: string;
    group?: string;
    order?: number;
    prominent?: boolean;
  };
  [key: string]: unknown;
}
export interface Lora {
  id: string;
  name: string;
  enabled: boolean;
  model_strength: number;
  clip_strength?: number;
  source_node?: string;
}
export interface Draft {
  workflow: Record<string, any> | null;
  workflowName: string;
  values: Record<string, unknown>;
  operation: string;
  project_id: string;
  styles: unknown[];
  lora_stack: Lora[];
  lora_insertion?: {
    loader: string;
    model_targets: Array<{ node_id: string; input_name: string }>;
    clip_targets: Array<{ node_id: string; input_name: string }>;
  };
  style_bindings?: { prompt?: string; negative_prompt?: string };
  seed_policy: string;
  parent_artifact_ids: string[];
}
export const emptyDraft = (): Draft => ({
  workflow: null,
  workflowName: '',
  values: {},
  operation: 'image',
  project_id: '',
  styles: [],
  lora_stack: [],
  // New drafts choose their seeds at review; Fixed sends the seed fields as they are.
  seed_policy: 'random',
  parent_artifact_ids: [],
});
/**
 * What a newly loaded workflow starts with in place of the draft fields that name the previous
 * graph's inputs or nodes: its values, the inputs styles write to and the LoRA insertion targets.
 * Each key is present, so the change clears the field when it merges into the draft. Styles, the
 * LoRA stack, the project and the seed policy name no graph input, so they stay with the user.
 */
export function freshGraphFields(): Pick<Draft, 'values' | 'style_bindings' | 'lora_insertion'> {
  return { values: {}, style_bindings: undefined, lora_insertion: undefined };
}
/** The companion's policy for a request that names none, so a saved record keeps its meaning. */
const RECORDED_SEED_POLICY = 'fixed';
export function fieldLabel(b: Binding) {
  return b.display?.label ?? b.label ?? b.name ?? b.input_name ?? b.id;
}
export function bindingType(b: Binding) {
  return String(b.schema?.type ?? b.type ?? b.data_type ?? '').toUpperCase();
}
export function bindingOptions(b: Binding): unknown[] {
  return b.schema?.choices ?? b.options ?? b.enum ?? b.validation?.options ?? [];
}
// The text a browser shows in an option collapses ASCII whitespace.
const optionName = (text: string) => text.replace(/[\t\n\f\r ]+/g, ' ').replace(/^ | $/g, '');

/** Keep ordinary choices unchanged. DOM keys distinguish the rows. Display
 * names distinguish their values, even when a literal looks like a type hint.
 */
export function fieldChoices(options: unknown[]) {
  const used = new Set<string>();
  const repeated = new Set<string>();
  const names = new Set(['Choose an available value']);
  const ambiguous = new Set<string>();
  for (const option of options) {
    const text = String(option);
    if (used.has(text)) repeated.add(text);
    used.add(text);
    const name = optionName(text);
    if (names.has(name)) ambiguous.add(name);
    names.add(name);
  }
  let index = 0;
  function unused() {
    let key: string;
    do {
      key = '__unavailable__' + (index || '');
      index++;
    } while (used.has(key));
    return key;
  }
  const placeholder = unused();
  // Reserve all literal names first. Each stem visits each suffix at most
  // once, even if the list already contains a long run of numbered names.
  const labels = new Map<unknown, string>();
  const next = new Map<string, number>();
  function labelFor(option: unknown, text: string) {
    const name = optionName(text);
    if (!ambiguous.has(name)) return text;
    const known = labels.get(option);
    if (known !== undefined) return known;
    const stem = (name ? name + ' ' : '') + '(' + typeof option + ')';
    let label = stem;
    let suffix = next.get(stem) ?? 2;
    while (names.has(label)) label = stem + ' (' + suffix++ + ')';
    next.set(stem, suffix);
    names.add(label);
    labels.set(option, label);
    return label;
  }
  const rows = options.map((option) => {
    const text = String(option);
    return { key: repeated.has(text) ? unused() : text, option, label: labelFor(option, text) };
  });
  return { placeholder, rows };
}
export function bindingError(b: Binding, value: unknown): string | null {
  if (b.resolved === false)
    return b.reason ?? 'Unresolved input; repair workflow before submission.';
  const status = b.resolution_status ?? b.status;
  if (status && !['resolved', 'supported', 'ok'].includes(status))
    return `Binding ${status}; repair workflow before submission.`;
  // ComfyUI takes empty text for a required input, such as an empty negative prompt;
  // only the input's own rule refuses it.
  if (b.required && (value === undefined || (value === '' && b.validation?.nonEmpty)))
    return 'A value is required.';
  const type = bindingType(b);
  if (['INT', 'INTEGER', 'FLOAT', 'NUMBER'].includes(type)) {
    const integer = ['INT', 'INTEGER'].includes(type);
    // A BigInt, read from a file or a record, holds every digit and is sent with them. A plain
    // number beyond the safe range may have lost some.
    if (typeof value !== 'number' && !(integer && typeof value === 'bigint'))
      return 'Enter a finite number.';
    if (typeof value === 'number' && !Number.isFinite(value)) return 'Enter a finite number.';
    if (integer && typeof value === 'number' && !Number.isSafeInteger(value))
      return 'Enter a whole number within the browser safe integer range.';
    const min = b.schema?.min ?? b.min ?? b.validation?.min,
      max = b.schema?.max ?? b.max ?? b.validation?.max;
    if (min !== undefined && value < min) return `Minimum ${min}.`;
    if (max !== undefined && value > max) return `Maximum ${max}.`;
  }
  const options = bindingOptions(b);
  if (options.length && !options.includes(value)) return 'Choose an available value.';
  return null;
}
export function consumeEvents(current: number, events: any[]): { cursor: number; events: any[] } {
  const seen = new Set<number>();
  const accepted = events
    .filter((e) => {
      const seq = Number(e.sequence ?? e.seq ?? e.cursor);
      if (!Number.isSafeInteger(seq) || seq <= current || seen.has(seq)) return false;
      seen.add(seq);
      return true;
    })
    .sort(
      (a, b) => Number(a.sequence ?? a.seq ?? a.cursor) - Number(b.sequence ?? b.seq ?? b.cursor),
    );
  return { cursor: Math.max(current, ...seen), events: accepted };
}
export function boundedLog(lines: string[], lineLimit = 400, byteLimit = 128 * 1024) {
  const encoder = new TextEncoder();
  const result: string[] = [];
  let bytes = 0;
  for (const line of lines.slice(-lineLimit).reverse()) {
    const size = encoder.encode(line).length;
    if (bytes + size > byteLimit) break;
    bytes += size;
    result.push(line);
  }
  return result.reverse();
}
export function displayUnknown(value: unknown): string {
  return value === undefined || value === null
    ? 'Unknown'
    : typeof value === 'object'
      ? writeBody(value)
      : String(value);
}
export function restoreDraft(value: unknown): Draft {
  if (!value || typeof value !== 'object' || Array.isArray(value))
    throw new Error('Invalid draft record.');
  const source = value as Partial<Draft>;
  const object = (entry: unknown): entry is Record<string, unknown> =>
    entry !== null && typeof entry === 'object' && !Array.isArray(entry);
  const invalid = (field: string): never => {
    throw new Error(`Invalid draft ${field}.`);
  };
  for (const field of ['workflowName', 'operation', 'project_id', 'seed_policy'] as const)
    if (source[field] !== undefined && typeof source[field] !== 'string') invalid(field);
  if (source.workflow !== undefined && source.workflow !== null && !object(source.workflow))
    invalid('workflow');
  for (const field of ['styles', 'lora_stack'] as const)
    if (Array.isArray(source[field]) && source[field]!.some((entry) => !object(entry)))
      invalid(field);
  if (
    Array.isArray(source.parent_artifact_ids) &&
    source.parent_artifact_ids.some((id) => typeof id !== 'string')
  )
    invalid('parent_artifact_ids');
  if (
    source.style_bindings !== undefined &&
    (!object(source.style_bindings) ||
      Object.values(source.style_bindings).some((entry) => typeof entry !== 'string'))
  )
    invalid('style_bindings');
  let insertion = source.lora_insertion ?? undefined;
  if (insertion !== undefined) {
    if (!object(insertion) || typeof insertion.loader !== 'string') invalid('lora_insertion');
    insertion = { ...insertion };
    for (const field of ['model_targets', 'clip_targets'] as const) {
      const targets = insertion[field] ?? [];
      if (
        !Array.isArray(targets) ||
        targets.some(
          (entry) =>
            !object(entry) ||
            typeof entry.node_id !== 'string' ||
            typeof entry.input_name !== 'string',
        )
      )
        invalid(`lora_insertion.${field}`);
      insertion[field] = targets;
    }
  }
  return {
    ...emptyDraft(),
    ...source,
    ...(source.lora_insertion !== undefined ? { lora_insertion: insertion } : {}),
    values: object(source.values) ? source.values : {},
    lora_stack: Array.isArray(source.lora_stack) ? source.lora_stack : [],
    styles: Array.isArray(source.styles) ? source.styles : [],
    parent_artifact_ids: Array.isArray(source.parent_artifact_ids)
      ? source.parent_artifact_ids
      : [],
    seed_policy: source.seed_policy ?? RECORDED_SEED_POLICY,
  };
}

const isSeedInput = (b: Binding | undefined): boolean =>
  !!b && bindingType(b) === 'INT' && ['seed', 'noise_seed'].includes(b.input_name ?? '');

/** An integer seed input, which the Random policy replaces at review as the companion does. */
export function isSeedBinding(b: Binding): boolean {
  return b.resolved !== false && isSeedInput(b);
}

/**
 * The fields whose value the Random policy replaces, by the companion's rule: each seed input, and
 * for a node that feeds seed inputs and nothing else, its one integer that ComfyUI's page can
 * change after each run. ComfyUI's Int node and a primitive are such nodes.
 */
export function seedFields(workflow: Draft['workflow'], bindings: Binding[]): Binding[] {
  const { nodes, byKey, limited } = workflowGraph(workflow);
  const inputs = bindingIndex(bindings);
  const onlySeeds = new Map<string, boolean>();
  // A graph read in part may leave out what else a node feeds, so there only the inputs count.
  for (const node of limited ? [] : nodes)
    for (const [name, source] of node.sources) {
      const seed = isSeedInput(inputs(node).get(name));
      if (source) onlySeeds.set(source.key, seed && onlySeeds.get(source.key) !== false);
    }
  const feeding = [...onlySeeds].flatMap(([key, only]) => {
    const node = only ? byKey.get(key) : undefined;
    const own = [...(node ? inputs(node).values() : [])].filter(
      (b) => bindingType(b) === 'INT' && !!b.schema?.control_after_generate,
    );
    return own.length === 1 && own[0].resolved !== false ? own : [];
  });
  return [...new Set([...bindings.filter(isSeedBinding), ...feeding])];
}

/**
 * The draft change that puts recorded seeds into the draft's seed fields with the Fixed policy.
 * Seeds are keyed by execution identity, `node id.input name`. A single seed also fits a draft
 * with a single seed field whose node id differs. Returns the reason instead when none fits, or
 * when a seed is above 2**53 - 1.
 */
export function seedChange(
  draft: Draft,
  bindings: Binding[],
  seeds: Record<string, number | string | bigint>,
): { change: Partial<Draft>; notice: string } | { error: string } {
  const recorded = Object.entries(seeds);
  if (!draft.workflow) return { error: 'Load a workflow before using a recorded seed.' };
  if (!recorded.length) return { error: 'This output has no recorded seed.' };
  const fields = seedFields(draft.workflow, bindings);
  const byKey = new Map(
    fields.map((b) => [`${b.execution_node_id ?? b.node_id}.${b.input_name}`, b]),
  );
  let matched = recorded.flatMap(([key, seed]) => {
    const field = byKey.get(key);
    return field ? [[field.id, seed] as const] : [];
  });
  if (!matched.length && recorded.length === 1 && fields.length === 1)
    matched = [[fields[0].id, recorded[0][1]]];
  if (!matched.length)
    return {
      error: `The draft has ${fields.length} seed field(s), and none matches the node of the ${recorded.length} recorded seed(s). Reuse settings loads the workflow that made this output.`,
    };
  // Only a safe number goes in: a larger seed comes as its digits, or rounded by a plain JSON read.
  const large = matched.find(([, seed]) => !Number.isSafeInteger(seed));
  if (large)
    return {
      error: `Seed ${large[1]} is above ${Number.MAX_SAFE_INTEGER}, the largest that Use this seed takes. The draft is unchanged.`,
    };
  const left = recorded.length - matched.length;
  return {
    change: { values: { ...draft.values, ...Object.fromEntries(matched) }, seed_policy: 'fixed' },
    notice: `${matched.length === 1 ? `Seed ${matched[0][1]} is` : `${matched.length} seeds are`} now in the draft, and the seed policy is Fixed.${left ? ` ${left} recorded seed(s) matched no seed field.` : ''} Undo restores the previous draft.`,
  };
}

export function formatTime(value: unknown): string {
  if (value === undefined || value === null || value === '') return 'Unknown';
  const date = new Date(typeof value === 'number' ? value * 1000 : String(value));
  return Number.isNaN(date.getTime()) ? 'Unknown' : date.toLocaleString();
}

/** The driver label when nothing accepts a connection at the driver origin. */
export const NOT_RUNNING = 'not running';

/** The driver state with its failure code, so an unavailable driver says why. */
export function driverStatus(driver: { state?: string; code?: string } | undefined): string {
  const state = driver?.state ?? 'unknown';
  if (state !== 'connected' && driver?.code === DRIVER_NOT_RUNNING) return NOT_RUNNING;
  return state !== 'connected' && driver?.code ? `${state} (${driver.code})` : state;
}
