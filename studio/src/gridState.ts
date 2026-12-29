import type { StudioClient } from './api.ts';
import type { Job } from './contracts.ts';
import { readAxisJSON, readExactJSON, writeBody } from './exactJson.ts';
import { exactInteger } from './numberField.ts';

export interface Cell {
  index: number;
  coordinates: Record<string, unknown>;
  excluded?: boolean;
  errors?: string[];
  preview_id?: string;
  job_id?: string;
  state?: string;
  attempts?: string[];
  artifact_ids?: string[];
  /** What the driver warned about when it queued the cell's present job, as on the job's own row. */
  driver_warnings?: Job['driver_warnings'];
}
export interface Grid {
  id: string;
  state?: string;
  digest?: string;
  cells: Cell[];
  ready?: boolean;
  total?: number;
  job_count?: number;
  expires_at?: number;
}

/** Persist enough to reconcile a request, never repeated workflow/cell payloads. */
export function gridIdentity(grid: Grid | null): Grid | null {
  if (!grid) return null;
  const { id, state, digest, ready, total, job_count, expires_at } = grid;
  return { id, state, digest, ready, total, job_count, expires_at, cells: [] };
}

/** The editable grid definition fields that GridDefinition binds. */
export interface GridFields {
  axisA: string;
  axisB: string;
  valuesA: string;
  valuesB: string;
  seedPolicy: string;
  seedBinding: string;
  baseSeed: number;
  excluded: string;
}
export function defaultGridFields(): GridFields {
  return {
    axisA: '',
    axisB: '',
    valuesA: '',
    valuesB: '',
    seedPolicy: 'fixed',
    seedBinding: '',
    baseSeed: 0,
    excluded: '',
  };
}
export const GRID_FIELD_KEYS = Object.keys(defaultGridFields()) as (keyof GridFields)[];
/** Stored definition text stays small; axis values are typed JSON lists, not payloads. */
const FIELD_TEXT_LIMIT = 64 * 1024;

/** The definition a frozen review belongs to. Any edited field changes it. */
export function gridDefinitionKey(draft: unknown, fields: GridFields): string {
  return writeBody({
    draft,
    ...Object.fromEntries(GRID_FIELD_KEYS.map((key) => [key, fields[key]])),
  });
}

/** Read stored definition fields back, or null when any field is missing or malformed. */
export function restoredGridFields(value: unknown): GridFields | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const stored = value as Record<string, unknown>;
  for (const key of GRID_FIELD_KEYS) {
    const item = stored[key];
    if (key === 'baseSeed' ? !Number.isSafeInteger(item) : typeof item !== 'string') return null;
    if (typeof item === 'string' && item.length > FIELD_TEXT_LIMIT) return null;
  }
  if (!['fixed', 'increment'].includes(String(stored.seedPolicy))) return null;
  return Object.fromEntries(
    GRID_FIELD_KEYS.map((key) => [key, stored[key]]),
  ) as unknown as GridFields;
}

function sortKeys(item: unknown): unknown {
  if (Array.isArray(item)) return item.map(sortKeys);
  if (item && typeof item === 'object') {
    if ('toJSON' in item && typeof item.toJSON === 'function') return sortKeys(item.toJSON());
    return Object.fromEntries(
      Object.keys(item)
        .sort()
        .map((key) => [key, sortKeys((item as Record<string, unknown>)[key])]),
    );
  }
  return item;
}

/** JSON with object keys sorted, so equal drafts give equal text whatever their key order. */
function sortedText(value: unknown): string {
  return writeBody(sortKeys(value));
}

/**
 * A short identity of the draft and fields a review was made from. The session stores it instead
 * of the draft; it is change detection, not a security check (cyrb53, public domain, by bryc).
 */
export function reviewIdentity(draft: unknown, fields: GridFields): string {
  const text = sortedText({
    draft,
    fields: Object.fromEntries(GRID_FIELD_KEYS.map((key) => [key, fields[key]])),
  });
  let first = 0xdeadbeef,
    second = 0x41c6ce57;
  for (let index = 0; index < text.length; index++) {
    const code = text.charCodeAt(index);
    first = Math.imul(first ^ code, 2654435761);
    second = Math.imul(second ^ code, 1597334677);
  }
  first = Math.imul(first ^ (first >>> 16), 2246822507);
  first ^= Math.imul(second ^ (second >>> 13), 3266489909);
  second = Math.imul(second ^ (second >>> 16), 2246822507);
  second ^= Math.imul(first ^ (first >>> 13), 3266489909);
  return `${text.length}:${(4294967296 * (2097151 & second) + (first >>> 0)).toString(16)}`;
}

export const STALE_RESTORE =
  'This saved preview does not match the current draft and grid fields, or predates that check, so Studio dropped it. Validate every cell again before submission.';
export const EARLIER_PENDING =
  'This pending dispatch was validated against an earlier draft. Reconciling it sends that earlier review, not the current draft.';

/**
 * What a restored review may do. `fresh`: it matches the current draft and fields. `pending`: it
 * does not, but its dispatch outcome is unknown, so it stays for reconciliation. `stale`: drop it.
 */
export function restoredReview(
  saved: { reviewed?: unknown; dispatchPending: boolean },
  current: string,
): 'fresh' | 'pending' | 'stale' {
  if (typeof saved.reviewed === 'string' && saved.reviewed === current) return 'fresh';
  return saved.dispatchPending ? 'pending' : 'stale';
}

export interface GridSession {
  preview: Grid | null;
  grid: Grid | null;
  requestKey: string;
  retryKey: string;
  retryIndices: number[];
  dispatchPending: boolean;
  retryPending: boolean;
  /** The fields that produced the retained preview, so a reload shows what Dispatch sends. */
  definition: GridFields | null;
  /** The reviewIdentity of the draft and fields the retained preview was made from. */
  reviewed: string | null;
}
/** The stored grid session: request identities plus the reviewed definition, no cell payloads. */
export function gridSessionText(session: GridSession): string {
  return JSON.stringify({
    ...session,
    preview: gridIdentity(session.preview),
    grid: gridIdentity(session.grid),
    definition: session.preview ? session.definition : null,
    reviewed: session.preview ? session.reviewed : null,
  });
}

/** A sample value list for an axis. A style-stack value is a list of saved style IDs. */
export function axisExample(axis: string): string {
  return axis === 'styles' ? '[["ink"], ["ink", "night"]]' : '[20, 30, 40]';
}

/**
 * Whole numbers outside the safe integer range, as digits. The axis reader keeps a float
 * of magnitude 1e21 or greater only if its exponent form preserves the decimal value.
 */
function largeNumbers(value: unknown): string[] {
  if (typeof value === 'bigint') return [value.toString()];
  if (value === null || typeof value !== 'object') return [];
  return Object.values(value).flatMap(largeNumbers);
}

/**
 * Why Validate every cell waits while the Base seed box shows text that is not the seed the
 * grid holds, as it can while a seed is typed: no grid runs a seed other than the one on screen.
 * `shown` is that text, blank when the browser reports none, and null when the box shows the seed.
 */
export function seedBoxBlocker(shown: string | null, baseSeed: number): string {
  if (shown === null) return '';
  return `The Base seed box shows ${shown.trim() || 'no finished number'}, but the grid's base seed is ${baseSeed}. The box takes a whole number from 0 to ${Number.MAX_SAFE_INTEGER}: type one, or leave the box to see the seed in use.`;
}

/**
 * The line that stays beside the button after the Base seed box was left with a text it did not
 * take, so the box going back to the seed is never silent. `left` is that text, null for none.
 */
export function seedBoxNote(left: string | null, baseSeed: number): string {
  if (left === null) return '';
  const text = left.trim();
  const what = text ? `did not take ${text}` : 'held no finished number when it was left';
  return `The Base seed box ${what}: the grid's base seed is ${baseSeed}, as the box now shows.`;
}

type AxisFields = Pick<GridFields, 'axisA' | 'axisB' | 'valuesA' | 'valuesB'> &
  Partial<Pick<GridFields, 'seedPolicy' | 'baseSeed' | 'seedBinding'>>;

type Axis = { name: string; values: unknown[] };

/** Return the same checked arrays that the request will send. */
export function checkedAxes(fields: AxisFields): Axis[] {
  const axes: Axis[] = [];
  const reason = validateBlocker(true, fields, axes);
  if (reason) throw new Error(reason);
  return axes;
}

/**
 * Why Validate every cell cannot run yet, or '' when it can. Outside the safe integer range,
 * adjacent integers can become the same number. Check the integers on both axes, including
 * floats the browser would write as integers. An exponent form such as 1e22 is allowed only
 * if writing it preserves its decimal value. An incrementing grid also needs a seed input
 * and a nonnegative safe integer for its base seed.
 */
export function validateBlocker(
  hasWorkflow: boolean,
  fields: AxisFields,
  checked?: Axis[],
): string {
  if (!hasWorkflow) return 'Load a workflow in Create first. A grid varies the Create draft.';
  if (!fields.axisA) return 'Choose an input for Axis A.';
  const axes = [
    ['A', fields.axisA, fields.valuesA],
    ['B', fields.axisB, fields.valuesB],
  ];
  for (const [label, axis, text] of axes) {
    if (!axis) continue;
    const example = axisExample(axis);
    if (!text.trim()) return `List the values for Axis ${label}, for example ${example}.`;
    let values: unknown;
    let large: string[];
    try {
      values = readAxisJSON(text);
      large = largeNumbers(values);
      // Verify that the native request writer can handle the nesting when the
      // values are embedded in a grid. BigInts are refused by name below.
      if (!large.length) JSON.stringify({ axes: [{ name: axis, values }] });
    } catch (error) {
      if (error instanceof RangeError) return `Axis ${label} values are nested too deeply to send.`;
      if (error instanceof Error && !(error instanceof SyntaxError))
        return `Axis ${label} value ${error.message}`;
      return `Axis ${label} values are not valid JSON. Write a list such as ${example}.`;
    }
    if (!Array.isArray(values))
      return `Axis ${label} values must be a list in square brackets, such as ${example}.`;
    if (!values.length) return `List at least one value for Axis ${label}.`;
    if (large.length === 1)
      return `Axis ${label} holds ${large[0]}, a whole number outside the safe integer range of -${Number.MAX_SAFE_INTEGER} to ${Number.MAX_SAFE_INTEGER}. Use a value inside that range.`;
    if (large.length)
      return `Axis ${label} holds ${large.slice(0, -1).join(', ')} and ${large.at(-1)}, whole numbers outside the safe integer range of -${Number.MAX_SAFE_INTEGER} to ${Number.MAX_SAFE_INTEGER}. Use values inside that range.`;
    checked?.push({ name: axis, values });
  }
  const { seedPolicy, baseSeed, seedBinding } = fields;
  // Fixed draft seeds send neither the binding nor the base seed, so neither is judged.
  if (!seedPolicy || seedPolicy === 'fixed') return '';
  if (seedBinding === '') return 'Choose the seed input that the grid increments.';
  if (typeof baseSeed === 'number' && baseSeed > Number.MAX_SAFE_INTEGER)
    return `The base seed is above ${Number.MAX_SAFE_INTEGER}, the largest safe integer. Use a smaller base seed.`;
  // The companion refuses the same seeds; the reason belongs beside the button, before a request.
  if (baseSeed !== undefined && (!Number.isInteger(baseSeed) || baseSeed < 0))
    return 'The base seed must be a whole number, 0 or above.';
  return '';
}

/** The cell indices an exclusion list names, counted from 0; the list counts cells from 1. */
export function excludedCells(text: string): number[] {
  if (!text.trim()) return [];
  return text.split(',').map((entry) => {
    const value = exactInteger(entry);
    if (value === undefined || value < 1)
      throw new Error('Excluded cell numbers must be positive integers.');
    return value - 1;
  });
}

/**
 * Read a grid or a grid preview with every digit of each whole number, so a cell's seed shows as
 * the seed that runs. The companion adds the cell index to the base seed, so even a safe base
 * seed can produce a cell seed outside the safe integer range. Without a `limit` the client's own
 * applies.
 */
export function readGrid(
  client: Pick<StudioClient, 'request'>,
  path: string,
  body?: unknown,
  limit?: number,
): Promise<Grid> {
  const method = body === undefined ? 'GET' : 'POST';
  return client.request<Grid>(path, body, method, readExactJSON, limit);
}

/** Review a grid. No time limit: one request checks every cell, tens of seconds for 1,024 cells. */
export function reviewGrid(client: Pick<StudioClient, 'request'>, body: unknown): Promise<Grid> {
  return readGrid(client, '/grids/preview?summary=true', body, 0);
}

/** The selected cells, counted from 1, whose jobs are lost. */
export function lostCells(grid: Grid | null, selected: number[]): number[] {
  return (grid?.cells ?? [])
    .filter((cell) => cell.state === 'lost' && selected.includes(cell.index))
    .map((cell) => cell.index + 1);
}
