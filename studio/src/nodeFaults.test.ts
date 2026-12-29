import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import type { Job, NodeError } from './contracts.ts';
import { jobFailure } from './jobFailure.ts';
import { pendingView } from './jobFollow.ts';
import { jobLine } from './jobStatus.ts';
import {
  cellsWarning,
  jobWarnings,
  nodeFaults,
  RECORDED_FAULTS,
  warningText,
} from './nodeFaults.ts';
import { renderComponent, visibleText } from './renderHarness.js';

const noop = () => {};
const client = { request: async () => ({}), thumbnail: async () => new Blob() };
const fault = (
  node_id: string,
  class_type: string,
  input_name: string,
  type: string,
): NodeError => ({
  node_id,
  class_type,
  input_name,
  type,
});
const IMAGE = fault('12', 'LoadImage', 'image', 'custom_validation_failed');
const MODEL = fault('4', 'DGXMonarchLoader', 'unet_name', 'value_not_in_list');
const SAID = {
  image: 'Node 12 (LoadImage), input image: the node refused the value',
  model: 'Node 4 (DGXMonarchLoader), input unet_name: the value is not one of the choices',
};
const REFUSED = 'Driver refused the prompt before queueing it (HTTP 400).';
const LEFT_OUT = 'The driver queued this prompt without some outputs that failed validation.';
const job = (state: string, changes: Partial<Job> = {}) =>
  ({ id: 'j', state, created_at: 1, submission: {}, ...changes }) as Job;
const refused = job('failed', {
  error: {
    code: 'prompt_rejected',
    status: 400,
    message: REFUSED,
    node_errors: [IMAGE, MODEL],
    node_errors_omitted: 3,
  },
});
const partial = (state: string) =>
  job(state, {
    driver_warnings: [{ code: 'node_errors', message: LEFT_OUT, node_errors: [IMAGE] }],
  });
const statusLine = async (shown: Job) =>
  visibleText(
    await renderComponent('./components/JobStatusLine.svelte', {
      job: { ...jobLine(shown, null), id: 'j', own: true },
      onqueue: noop,
    }),
  );
const queueRow = async (shown: Job) => {
  const body = await renderComponent('./components/QueueRow.svelte', {
    client,
    job: shown,
    busy: false,
    ontoggle: noop,
    jobAction: async () => {},
  });
  const end = body.indexOf('</summary>');
  return { summary: visibleText(body.slice(0, end)), details: visibleText(body.slice(end)) };
};

test('a refused prompt names the node, its input and what failed wherever its failure shows', async () => {
  const line = `prompt_rejected: ${REFUSED} ${SAID.image}, and 4 more.`;
  assert.equal(jobFailure(refused.error)?.summary, line);
  assert.ok((await statusLine(refused)).startsWith(`Failed · ${line} Open Queue`));
  const { summary, details } = await queueRow(refused);
  assert.ok(summary.endsWith(line), summary);
  assert.ok(
    details.includes(`${REFUSED} ${SAID.image} ${SAID.model} 3 more in the job's full provenance`),
    details,
  );
});

test('a job queued without one of its outputs says so while it runs and after it', async () => {
  for (const state of ['queued', 'running', 'succeeded', 'failed', 'cancelled', 'unknown']) {
    const shown = partial(state);
    const said = `${LEFT_OUT} ${SAID.image}.`;
    const text = await statusLine(shown);
    assert.ok(text.includes(said), `${state}: ${text}`);
    assert.ok(jobLine(shown, null).announcement.endsWith(LEFT_OUT), state);
    const { summary, details } = await queueRow(shown);
    assert.ok(summary.endsWith(said), `${state}: ${summary}`);
    assert.ok(details.includes(`${LEFT_OUT} ${SAID.image}`), `${state}: ${details}`);
  }
  assert.equal(jobLine(job('running'), null).warning, '');
});

test('the viewer does not promise an output that the driver may have left out', () => {
  const note = (state: string) => pendingView(jobLine(partial(state), null)).note;
  for (const state of ['queued', 'running', 'succeeded'])
    assert.match(note(state), /^ComfyUI queued this job without some of its outputs\. /, state);
  assert.match(note('running'), /What it still makes appears here when the job finishes\./);
  assert.match(pendingView(job('running')).note, /^It appears here when the job finishes\./);
});

test('a fault shows what is known of it, and an unknown code as ComfyUI wrote it', () => {
  const rows: NodeError[] = [
    { node_id: '7', class_type: null, input_name: null, type: 'constructor' },
    { node_id: null, class_type: 'MyNode', input_name: 'seed', type: null },
    { node_id: null, class_type: null, input_name: null, type: 'prompt_no_outputs' },
  ];
  assert.deepEqual(nodeFaults({ node_errors: rows }), {
    lines: [
      'Node 7: constructor',
      'MyNode, input seed: ComfyUI gave no reason',
      'The workflow: it has no output node',
    ],
    more: 0,
  });
  for (const none of [null, undefined, {}, { node_errors: null }])
    assert.deepEqual(nodeFaults(none), { lines: [], more: 0 });
});

test('what was raised while ComfyUI checked a node stands at that node, in ComfyUI words', () => {
  // SaveImage 9 reads node 8, whose own check raised: ComfyUI's execution.py files the fault under
  // node 8 and gives the input of node 9. The companion's row keeps both.
  const inner = {
    ...fault('8', 'VAEDecode', 'images', 'exception_during_inner_validation'),
    reason: 'VALIDATE_INPUTS() missing 1 required argument.',
  };
  const output = {
    ...fault('9', 'SaveImage', '', 'exception_during_validation'),
    reason: "'12'",
  };
  const lines = [
    'Node 8 (VAEDecode): checking the node failed: VALIDATE_INPUTS() missing 1 required argument',
    "Node 9 (SaveImage): checking the node failed: '12'",
  ];
  assert.deepEqual(nodeFaults({ node_errors: [inner, output] }).lines, lines);
  assert.equal(
    jobFailure({ code: 'prompt_rejected', message: REFUSED, node_errors: [inner] })?.summary,
    `prompt_rejected: ${REFUSED} ${lines[0]}.`,
  );
  // An older record, or an exception without a text, has no reason.
  assert.deepEqual(nodeFaults({ node_errors: [{ ...inner, reason: null }] }).lines, [
    'Node 8 (VAEDecode): checking the node failed',
  ]);
});

test('a count above what the record keeps does not send the reader there for the rest', async () => {
  const listed = async (more: number) => {
    const { details } = await queueRow({
      ...refused,
      error: { ...refused.error!, node_errors: Array(8).fill(IMAGE), node_errors_omitted: more },
    });
    return details;
  };
  assert.ok((await listed(56)).includes(` 56 more in the job's full provenance`));
  const over = await listed(92);
  assert.ok(over.includes(` 92 more; the job's full provenance names the first 64 of all`), over);
  const guard = new URL('../../src/dgx_monarch/studio/submission_guard.py', import.meta.url);
  assert.match(
    readFileSync(guard, 'utf8'),
    new RegExp(`^NODE_ERROR_ROWS = ${RECORDED_FAULTS}$`, 'm'),
  );
});

test('a grid says which cells lost an output, and how many did', () => {
  const short = partial('succeeded').driver_warnings;
  // One page of the view draws 40 cells, so the line names the first by its number.
  const cells = Array.from({ length: 50 }, (_, index) => ({
    index,
    excluded: index === 0,
    driver_warnings: index === 46 ? short : null,
  }));
  const counted = (count: number) =>
    `The driver queued ${count} of 49 cells without some outputs that failed validation. `;
  assert.equal(cellsWarning(cells), `${counted(1)}Cell 47 says what failed first.`);
  cells[48].driver_warnings = short;
  assert.equal(
    cellsWarning(cells),
    `${counted(2)}Cell 47 is the first; each of them says what failed first.`,
  );
  assert.equal(cellsWarning(cells.slice(0, 40)), '');
  assert.equal(warningText(jobWarnings(cells[46])), `${LEFT_OUT} ${SAID.image}.`);
  const view = readFileSync(new URL('./views/Grids.svelte', import.meta.url), 'utf8');
  assert.match(
    view,
    /<\/h3>\s*\{#if cell\.driver_warnings\}<p[^>]*>\{warningText\(jobWarnings\(cell\)\)\}</,
  );
  assert.match(view, /\{#if cellsWarning\(grid\.cells\)\}<p[^>]*>\{cellsWarning\(grid\.cells\)\}</);
});
