import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import type { StudioClient } from './api.ts';
import type { Job } from './contracts.ts';
import {
  comparableSubmission,
  exactJob,
  jobSummary,
  RETRY_RUNTIME_FIELD,
} from './jobProvenance.ts';
import { readExactJSON } from './exactJson.ts';
import { comparisonTitle, parameterDifferences, type ParameterDifference } from './gallery.ts';
import { renderComponent, visibleText } from './renderHarness.js';

const provenance = {
  id: 'job/a',
  state: 'succeeded',
  created_at: 1,
  submission: { workflow: { node: { class_type: 'SaveImage' } }, prompt: { actual: true } },
} as Job;

test('provenance actions lazily fetch full data for compact snapshot/list rows', async () => {
  const paths: string[] = [];
  const client = {
    request: async (path: string) => {
      paths.push(path);
      return provenance;
    },
  } as unknown as StudioClient;
  const summary = {
    ...provenance,
    summary: true,
    submission: { requested: { operation: 'image' } },
  } as Job;
  assert.equal(await exactJob(client, summary.id), provenance);
  assert.deepEqual(paths, ['/jobs/job%2Fa']);
  assert.equal(summary.submission.workflow, undefined);
});

test('provenance actions refuse mismatched IDs or another summary from detail endpoint', async () => {
  for (const result of [
    { ...provenance, id: 'different' },
    { ...provenance, summary: true },
  ]) {
    const client = { request: async () => result } as unknown as StudioClient;
    await assert.rejects(exactJob(client, provenance.id), /requested full job provenance/);
  }
});

test('the exact read parses the full record with every digit and refuses a summary', async () => {
  const asked: unknown[] = [];
  const text = (id: string, extra = '') =>
    `{"id":"${id}"${extra},"submission":{"prompt":{"8":{"inputs":{"seed":18446744073709551615}}}}}`;
  const client = (body: string) =>
    ({
      request: async (path: string, payload: unknown, method: string, parse: typeof JSON.parse) => {
        asked.push([path, payload, method, parse === readExactJSON]);
        return parse(body);
      },
    }) as unknown as StudioClient;
  const job = await exactJob(client(text('job/a')), 'job/a');
  assert.equal(job.submission.prompt['8'].inputs.seed, 18446744073709551615n);
  assert.deepEqual(asked, [['/jobs/job%2Fa', undefined, 'GET', true]]);
  for (const body of [text('other'), text('job/a', ',"summary":true')])
    await assert.rejects(exactJob(client(body), 'job/a'), /requested full job provenance/);
});

test('comparison reads the runtime and versions a retry recorded for itself', () => {
  const recorded = {
    prompt: { '1': { inputs: { seed: 1 } } },
    versions: { dgx_monarch: '1.2.0', driver: '0.3.60' },
    runtime_observation: { reported: { comfyui_version: '0.3.60' } },
    schema_digest: 'old-schema',
    schema_identity: 'old-identity',
  };
  const original = { id: 'original', state: 'failed', created_at: 1, submission: recorded } as Job;
  const retry = {
    id: 'retry',
    state: 'succeeded',
    created_at: 2,
    retry_of: 'original',
    submission: structuredClone(recorded),
    [RETRY_RUNTIME_FIELD]: {
      observed_at: 99,
      versions: { dgx_monarch: '1.2.0', driver: '0.3.61' },
      runtime_observation: { reported: { comfyui_version: '0.3.61' } },
      schema_digest: 'new-schema',
      schema_identity: 'new-identity',
    },
  } as Job;
  const fresh = {
    ...retry,
    id: 'fresh',
    retry_of: undefined,
    submission: structuredClone(recorded),
  };
  fresh.submission.versions = { dgx_monarch: '1.2.0', driver: '0.3.61' };
  fresh.submission.runtime_observation = { reported: { comfyui_version: '0.3.61' } };
  fresh.submission.schema_digest = 'new-schema';
  fresh.submission.schema_identity = 'new-identity';
  delete fresh[RETRY_RUNTIME_FIELD];
  assert.deepEqual(
    parameterDifferences(comparableSubmission(original), comparableSubmission(retry)).map(
      (row) => row.key,
    ),
    [
      'runtime_observation.reported.comfyui_version',
      'schema_digest',
      'schema_identity',
      'versions.driver',
    ],
  );
  assert.deepEqual(
    parameterDifferences(comparableSubmission(retry), comparableSubmission(fresh)),
    [],
  );
  assert.equal(comparableSubmission(original), original.submission);
  assert.equal(retry.submission.schema_digest, 'old-schema', 'the immutable request is untouched');
});

test('an uploaded input, which has no job, asks the companion for nothing and says why', async () => {
  const paths: string[] = [];
  const client = {
    request: async (path: string) => {
      paths.push(path);
      return {};
    },
  } as unknown as StudioClient;
  const reason = /^An uploaded input has no job behind it, so no settings are recorded for it\.$/;
  for (const id of [null, '']) {
    const read = await exactJob(client, id as string).catch((cause: Error) => cause);
    assert.match(String((read as Error).message), reason);
    const summary = await jobSummary(client, id as string).catch((cause: Error) => cause);
    assert.match(String((summary as Error).message), reason);
  }
  assert.deepEqual(paths, []);
});

test('the closed comparison gives a count only after both records were compared', async () => {
  const title = (differences: ParameterDifference[] | null, error = '', recorded = true) =>
    comparisonTitle(differences, error, recorded);
  assert.equal(title([]), 'Parameter differences (0)');
  assert.equal(title([{ key: 'seed', left: 1, right: 2 }]), 'Parameter differences (1)');
  assert.equal(title(null), 'Parameter differences (loading)');
  for (const text of [title(null, 'The driver did not answer.'), title(null, 'No job.', false)])
    assert.doesNotMatch(text, /\d|loading/);
  assert.match(title(null, 'No job.', false), /nothing to compare: an uploaded input/);
  const html = await renderComponent('./components/ComparisonDetails.svelte', {
    left: { id: 'l', job_id: 'a' },
    right: { id: 'r', job_id: 'b' },
    client: { request: async () => ({}) },
  });
  assert.match(visibleText(html), /^Parameter differences \(loading\)/);
});

test('comparing an uploaded input gives that reason in place of the differences', async () => {
  const component = readFileSync(
    new URL('./components/ComparisonDetails.svelte', import.meta.url),
    'utf8',
  );
  const key = /\(\) => \(\{ id: (`[^\n]*`) \}\)/.exec(component)?.[1];
  assert.ok(key);
  const pairOf = new Function('left', 'right', `return ${key};`);
  assert.deepEqual(pairOf({ job_id: 'a' }, { job_id: null }).split('\n'), ['a', '']);
  assert.deepEqual(pairOf({ job_id: null }, { job_id: 'b' }).split('\n'), ['', 'b']);
});
