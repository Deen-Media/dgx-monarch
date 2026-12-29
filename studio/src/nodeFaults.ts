import type { Job, NodeError } from './contracts';

/**
 * What each code of ComfyUI's prompt validation says, in plain words. A code that is not here,
 * from a newer ComfyUI or a node of its own, shows as ComfyUI wrote it.
 */
const FAULTS = new Map([
  ['bad_linked_input', 'its link is broken'],
  ['custom_validation_failed', 'the node refused the value'],
  ['dependency_cycle', 'its links form a loop'],
  ['exception_during_inner_validation', 'checking the node failed'],
  ['exception_during_validation', 'checking the node failed'],
  ['invalid_dynamic_input', 'the node cannot take this input'],
  ['invalid_input_type', 'the value has the wrong type'],
  ['missing_node_type', 'this ComfyUI does not have the node'],
  ['prompt_no_outputs', 'it has no output node'],
  ['prompt_outputs_failed_validation', 'its outputs failed validation'],
  ['required_input_missing', 'a required input is missing'],
  ['return_type_mismatch', 'the linked output has another type'],
  ['value_bigger_than_max', 'the value is above the maximum'],
  ['value_not_in_list', 'the value is not one of the choices'],
  ['value_smaller_than_min', 'the value is below the minimum'],
]);

/** The most faults a job's record keeps (submission_guard.NODE_ERROR_ROWS); it counts the rest. */
export const RECORDED_FAULTS = 64;

/** The inputs ComfyUI found fault with, one line each, and how many more there were. */
export interface NodeFaults {
  lines: string[];
  more: number;
}

/** One entry of a job's `driver_warnings`, for display. */
export interface JobWarning {
  message: string;
  faults: NodeFaults;
}

function faultLine(row: NodeError): string {
  const number = row.node_id ? `Node ${row.node_id}` : '';
  const name = row.class_type ?? '';
  const node = number && name ? `${number} (${name})` : number || name || 'The workflow';
  const code = row.type ?? '';
  // ComfyUI files this one under the node it was checking, beside the input of the node that reads it.
  const input = code === 'exception_during_inner_validation' ? '' : row.input_name;
  const where = input ? `${node}, input ${input}` : node;
  const what = FAULTS.get(code) ?? (code || 'ComfyUI gave no reason');
  const reason = (row.reason ?? '').replace(/\.+$/, '');
  return `${where}: ${what}${reason ? `: ${reason}` : ''}`;
}

/** The faults beside a refusal or a warning. A job row holds the first few and counts the rest. */
export function nodeFaults(
  source: { node_errors?: NodeError[] | null; node_errors_omitted?: number } | null | undefined,
): NodeFaults {
  const rows = Array.isArray(source?.node_errors) ? source.node_errors : [];
  const lines = rows.filter((row) => row && typeof row === 'object').map(faultLine);
  return { lines, more: source?.node_errors_omitted ?? 0 };
}

/** What stands below the listed faults when there were more, or ''. */
export function moreFaults({ lines, more }: NodeFaults): string {
  if (!more) return '';
  return lines.length + more > RECORDED_FAULTS
    ? `${more} more; the job's full provenance names the first ${RECORDED_FAULTS} of all`
    : `${more} more in the job's full provenance`;
}

/** The first fault as a sentence, with how many follow it, or ''. */
export function faultSentence({ lines, more }: NodeFaults): string {
  if (!lines.length) return '';
  const rest = lines.length - 1 + more;
  return `${lines[0]}${rest ? `, and ${rest} more` : ''}.`;
}

/** What the driver warned about when it queued the job. It stays true after the job has ended. */
export function jobWarnings(job: Pick<Job, 'driver_warnings'>): JobWarning[] {
  const listed = Array.isArray(job.driver_warnings) ? job.driver_warnings : [];
  return listed
    .filter((warning) => typeof warning?.message === 'string' && warning.message)
    .map((warning) => ({ message: warning.message, faults: nodeFaults(warning) }));
}

/** One line for the viewer's status line and the Queue row, or ''. */
export function warningText(warnings: JobWarning[]): string {
  return warnings
    .map(({ message, faults }) => [message, faultSentence(faults)].filter(Boolean).join(' '))
    .join(' ');
}

/**
 * How many of a run's cells the driver queued without some of their outputs, or ''. It names the
 * first by its number, since the view draws a page of the cells at a time.
 */
export function cellsWarning(
  cells: (Pick<Job, 'driver_warnings'> & { index: number; excluded?: boolean })[],
): string {
  const run = cells.filter((cell) => !cell.excluded);
  const short = run.filter((cell) => jobWarnings(cell).length);
  if (!short.length) return '';
  const first = `Cell ${short[0].index + 1}`;
  const where = short.length > 1 ? `${first} is the first; each of them says` : `${first} says`;
  return `The driver queued ${short.length} of ${run.length} cells without some outputs that failed validation. ${where} what failed first.`;
}
