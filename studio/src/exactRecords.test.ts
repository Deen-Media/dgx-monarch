import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { StudioClient } from './api.ts';
import { readExactJSON, showExactJSON, writeExactJSON } from './exactJson.ts';
import { experimentDefinition } from './experimentRecords.ts';
import { fieldIssues } from './fieldIssues.ts';
import { gridDefinitionKey, reviewIdentity, validateBlocker } from './gridState.ts';
import { initialWorkspace } from './initialWorkspace.ts';
import { emptyDraft } from './model.ts';
import { numberBoxBlocker, numberBoxNote, numberField } from './numberField.ts';
import { loadRecordCatalog } from './recordCatalog.ts';
import { recordProjects } from './recordPersistence.ts';
import { retainRecordPage } from './recordRetention.ts';
import { componentFunctions, renderComponent } from './renderHarness.js';
import { inspectDraft } from './workflowInspector.ts';
import { layoutWorkflow, unchangedWorkflow } from './workflowLayout.ts';

const { DraftAutosave, DRAFT_KEY } = await import('./draftAutosave.svelte.ts');

const BIG_SEED = 9007199254740993n;
const BIG_SEED_TEXT = '9007199254740993';
const WORKFLOW_PAGE_1 =
  '{"records":[{"id":"wf-p1","revision":1,"data":{"name":"First page","workflow":{"1":{"class_type":"KSampler","inputs":{"seed":9007199254740993}}}}}],"next_offset":100}';
const WORKFLOW_PAGE_2 =
  '{"records":[{"id":"wf-p2","revision":2,"data":{"name":"Second page","workflow":{"1":{"class_type":"KSampler","inputs":{"seed":9007199254740995}}}}}],"next_offset":null}';
const EXPERIMENT_PAGE_1 =
  '{"records":[{"id":"exp-p1","revision":1,"data":{"name":"Large seed grid","project_ids":["proj-1"],"grid_id":"grid-old","grid_request":{"draft":{"workflow":{"1":{"class_type":"KSampler","inputs":{"seed":9007199254740993}}},"values":{"root:1:seed":9007199254740993}},"axes":[{"name":"root:1:seed","values":[9007199254740993,9007199254740994]}],"seed_policy":"fixed"}}}],"next_offset":100}';
const EXPERIMENT_PAGE_2 =
  '{"records":[{"id":"exp-p2","revision":2,"data":{"name":"Second page grid","project_ids":["proj-1"],"grid_id":"grid-two","grid_request":{"draft":{"workflow":{"1":{"class_type":"KSampler","inputs":{"seed":9007199254740995}}},"values":{"root:1:seed":9007199254740995}},"axes":[{"name":"root:1:seed","values":[9007199254740995,9007199254740996]}],"seed_policy":"fixed"}}}],"next_offset":null}';

test('WorkspaceRecords loads paginated 64-bit seeds, shows exact details, and exports exact numeric literals', async () => {
  const realFetch = globalThis.fetch;
  const code = await componentFunctions('./views/WorkspaceRecords.svelte', ['load', 'exportRecord']);
  const exported: Array<[string, string]> = [];
  const failures: unknown[] = [];
  const harness = new Function(
    'client',
    'retainRecordPage',
    'readExactJSON',
    'writeExactJSON',
    'exportText',
    'fail',
    `'use strict';
    let sequence = 0, departed = false, loadedFor = '', loading = false, loadError = '', nextOffset = null;
    let windowNotice = '', records = [], recordKind = 'workflows', projectFilter = '';
    ${code}
    return {
      load,
      exportRecord,
      setKind: (kind) => { recordKind = kind; },
      state: () => ({ records, nextOffset, windowNotice, loadError }),
    };`,
  );
  globalThis.fetch = async (input) => {
    const url = String(input);
    if (url.includes('/records/workflows') && url.includes('offset=0'))
      return new Response(WORKFLOW_PAGE_1, { status: 200 });
    if (url.includes('/records/workflows') && url.includes('offset=100'))
      return new Response(WORKFLOW_PAGE_2, { status: 200 });
    if (url.includes('/records/experiments') && url.includes('offset=0'))
      return new Response(EXPERIMENT_PAGE_1, { status: 200 });
    if (url.includes('/records/experiments') && url.includes('offset=100'))
      return new Response(EXPERIMENT_PAGE_2, { status: 200 });
    throw new Error(`unexpected url ${url}`);
  };
  try {
    const client = new StudioClient('tok');
    const view = harness(
      client,
      retainRecordPage,
      readExactJSON,
      writeExactJSON,
      (text: string, name: string) => exported.push([name, text]),
      (cause: unknown) => failures.push(cause),
    );
    await view.load(false);
    await view.load(true);
    const { records } = view.state();
    assert.equal(records.length, 2);
    assert.equal(records[0].data.workflow['1'].inputs.seed, BIG_SEED);
    assert.equal(records[1].data.workflow['1'].inputs.seed, 9007199254740995n);
    const details = showExactJSON(records[0].data);
    assert.match(details, /"seed": 9007199254740993\b/);
    assert.doesNotMatch(details, /9007199254740992/);
    view.exportRecord(records[0]);
    assert.equal(exported[0][0], 'wf-p1.json');
    assert.match(exported[0][1], /"seed": 9007199254740993\b/);
    assert.doesNotMatch(exported[0][1], /"9007199254740993"|9007199254740992/);
    assert.equal(failures.length, 0);
    // A rounded plain number is refused via fail rather than exported silently changed.
    view.exportRecord({ id: 'bad', revision: 1, data: { seed: 9007199254740992 } });
    assert.equal(failures.length, 1);
    assert.equal(exported.length, 1);

    // Paged experiment records preserve digits across multiple pages through WorkspaceRecords as well.
    view.setKind('experiments');
    await view.load(false);
    await view.load(true);
    assert.equal(view.state().records.length, 2);
    const exp = view.state().records[0];
    const exp2 = view.state().records[1];
    assert.equal(exp.data.grid_request.axes[0].values[0], BIG_SEED);
    assert.equal(exp2.data.grid_request.axes[0].values[0], 9007199254740995n);
    assert.match(showExactJSON(exp.data), /9007199254740993/);
    view.exportRecord(exp);
    assert.match(exported[1][1], /9007199254740993/);
    assert.match(exported[1][1], /9007199254740994/);
  } finally {
    globalThis.fetch = realFetch;
  }
  const source = readFileSync(new URL('./views/WorkspaceRecords.svelte', import.meta.url), 'utf8');
  assert.match(source, /<pre>\{showExactJSON\(record\.data\)\}<\/pre>/);
  assert.doesNotMatch(source, /JSON\.stringify|exportJSON/);
});

test('loading a 9007199254740993 workflow keeps exact digits through inspection, Create, layout and autosave', async () => {
  const realFetch = globalThis.fetch;
  const sentBodies: string[] = [];
  globalThis.fetch = async (_input, options) => {
    const body = String(options?.body ?? '');
    sentBodies.push(body);
    return new Response(
      '{"workflow":{"1":{"class_type":"KSampler","inputs":{"seed":9007199254740993}}},"bindings":[{"id":"root:1:seed","node_id":"1","input_name":"seed","type":"INT","prominent":true,"value":9007199254740993}],"connections":[],"errors":[]}',
      { status: 200 },
    );
  };
  try {
    const client = new StudioClient('tok');
    const exactWorkflow = (readExactJSON(WORKFLOW_PAGE_1) as { records: Array<{ data: { workflow: Record<string, unknown> } }> }).records[0].data.workflow;
    const inspected = await inspectDraft(client, exactWorkflow, 'Exact WF');
    assert.match(sentBodies[0], /"seed":9007199254740993\b/);
    assert.equal(
      (inspected.patch.workflow as Record<string, { inputs: { seed: unknown } }>)['1'].inputs.seed,
      BIG_SEED,
    );
    assert.equal(inspected.patch.values['root:1:seed'], BIG_SEED);
    assert.match(inspected.rawWorkflow, /"seed": 9007199254740993\b/);
    assert.equal(unchangedWorkflow(inspected.patch.workflow, exactWorkflow), true);
    const laidOut = layoutWorkflow(inspected.patch.workflow, inspected.bindings);
    assert.match(laidOut.rawWorkflow, /"seed": 9007199254740993\b/);

    // Autosave stores and restores BigInt seeds without crashing or rounding.
    const store = new Map<string, string>();
    const storage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => void store.set(key, value),
      removeItem: (key: string) => void store.delete(key),
    } as unknown as Storage;
    const savedDraft = { ...emptyDraft(), ...inspected.patch };
    const autosave = new DraftAutosave(() => storage);
    autosave.save(savedDraft, true);
    assert.match(store.get(DRAFT_KEY) ?? '', /"seed":9007199254740993\b/);
    const realLocal = globalThis.localStorage;
    Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
    try {
      const restored = initialWorkspace();
      assert.equal(restored.draft?.values['root:1:seed'], BIG_SEED);
    } finally {
      Object.defineProperty(globalThis, 'localStorage', { value: realLocal, configurable: true });
    }

    // Create runs a held seed under both policies, and stops one above the input's own maximum.
    const create = (seed_policy: string, max: number) =>
      renderComponent('./views/Generation.svelte', {
        client,
        draft: { ...savedDraft, operation: 'workflow', seed_policy },
        bindings: [{ ...inspected.bindings[0], schema: { type: 'INT', min: 0, max } }],
        rawWorkflow: inspected.rawWorkflow,
        controlTab: 'inputs',
        bindingErrors: [],
        catalog: {},
        connections: [],
        workflows: [],
        workflowId: '',
        requestLimit: 4 * 1024 * 1024,
        dirty: true,
        busy: false,
        pending: false,
        driverState: 'connected',
        changeDraft() {},
        inspect: async () => {},
        fail() {},
        prepareJob: async () => {},
        rebind: async () => {},
        refreshCatalog: async () => {},
      });
    const off = /<button[^>]*class="(review-settings|primary generate)"[^>]*disabled/;
    for (const policy of ['fixed', 'random']) {
      const body = await create(policy, 2 ** 64);
      assert.doesNotMatch(body, /9007199254740992|Enter a whole number|Maximum/);
      assert.doesNotMatch(body, off);
    }
    const above = await create('fixed', 10000);
    assert.match(above, /seed: Maximum 10000\./);
    assert.match(above, off);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test('large whole-valued FLOAT and NUMBER bindings stay valid numbers through inspect, autosave and Create', async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    new Response(
      '{"workflow":{"1":{"class_type":"Custom","inputs":{"scale":1e+16,"limit":1e+20,"choice":1e+16,"big":1e+21}}},"bindings":[' +
        '{"id":"root:1:scale","node_id":"1","input_name":"scale","type":"FLOAT","prominent":true,"value":1e+16,"schema":{"type":"FLOAT","default":1e+16,"min":-1e+20,"max":1e+20}},' +
        '{"id":"root:1:limit","node_id":"1","input_name":"limit","type":"NUMBER","prominent":true,"value":1e+20,"schema":{"type":"NUMBER","default":1e+20,"min":0,"max":1e+20}},' +
        '{"id":"root:1:choice","node_id":"1","input_name":"choice","type":"FLOAT","prominent":true,"value":1e+16,"schema":{"type":"FLOAT","choices":[1e+16,2e+16]}},' +
        '{"id":"root:1:big","node_id":"1","input_name":"big","type":"FLOAT","prominent":true,"value":1e+21,"schema":{"type":"FLOAT"}}' +
        '],"connections":[],"errors":[]}',
      { status: 200 },
    );
  try {
    const client = new StudioClient('tok');
    const workflow = { '1': { class_type: 'Custom', inputs: { scale: 1e16 } } };
    const inspected = await inspectDraft(client, workflow, 'Large Float WF');
    assert.equal(inspected.patch.values['root:1:scale'], 1e16);
    assert.equal(typeof inspected.patch.values['root:1:scale'], 'number');
    assert.equal(inspected.patch.values['root:1:limit'], 1e20);
    assert.equal(inspected.patch.values['root:1:choice'], 1e16);
    assert.equal(inspected.patch.values['root:1:big'], 1e21);
    assert.equal(inspected.bindings[0].value, 1e16);
    assert.equal(inspected.bindings[0].schema?.min, -1e20);
    assert.equal(inspected.bindings[0].schema?.max, 1e20);
    assert.deepEqual(inspected.bindings[2].schema?.choices, [1e16, 2e16]);
    assert.match(inspected.rawWorkflow, /"scale": 10000000000000000\b/);

    // Autosave stores exact JSON digits; restoring and re-inspecting keeps FLOAT inputs valid numbers.
    const store = new Map<string, string>();
    const storage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => void store.set(key, value),
      removeItem: (key: string) => void store.delete(key),
    } as unknown as Storage;
    const savedDraft = { ...emptyDraft(), ...inspected.patch };
    const autosave = new DraftAutosave(() => storage);
    autosave.save(savedDraft, true);
    const realLocal = globalThis.localStorage;
    Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
    let restoredDraft;
    try {
      restoredDraft = initialWorkspace().draft!;
    } finally {
      Object.defineProperty(globalThis, 'localStorage', { value: realLocal, configurable: true });
    }
    assert.equal(restoredDraft.values['root:1:scale'], 10000000000000000n);
    const reinspected = await inspectDraft(client, restoredDraft.workflow!, 'Large Float WF', restoredDraft.values);
    assert.equal(reinspected.patch.values['root:1:scale'], 1e16);
    assert.equal(typeof reinspected.patch.values['root:1:scale'], 'number');

    // Rendered Create view keeps Review settings and Generate enabled for valid large FLOAT values.
    const body = await renderComponent('./views/Generation.svelte', {
      client,
      draft: { ...emptyDraft(), ...reinspected.patch },
      bindings: reinspected.bindings,
      rawWorkflow: reinspected.rawWorkflow,
      controlTab: 'inputs',
      bindingErrors: [],
      catalog: {},
      connections: [],
      workflows: [],
      workflowId: '',
      requestLimit: 4 * 1024 * 1024,
      dirty: true,
      busy: false,
      pending: false,
      driverState: 'connected',
      changeDraft() {},
      inspect: async () => {},
      fail() {},
      prepareJob: async () => {},
      rebind: async () => {},
      refreshCatalog: async () => {},
    });
    assert.doesNotMatch(body, /Enter a finite number\./);
    assert.doesNotMatch(body, /Choose an available value\./);
    assert.doesNotMatch(body, /<button[^>]*class="review-settings"[^>]*disabled/);
    assert.doesNotMatch(body, /<button[^>]*class="primary generate"[^>]*disabled/);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test('Create integer fields use exact parsing, refuse rounded inputs, disable Generate while unsettled, and note blur revert', async () => {
  const fieldSource = readFileSync(new URL('./components/Field.svelte', import.meta.url), 'utf8');
  assert.match(fieldSource, /integer:\s*isInt\s*\?\s*'exact'\s*:\s*false/);
  assert.match(fieldSource, /unsettled:\s*fieldShown/);
  const genSource = readFileSync(new URL('./views/Generation.svelte', import.meta.url), 'utf8');
  assert.match(genSource, /onunsettled=\{\(reason\)\s*=>\s*setUnsettled\(binding\.id,\s*reason\)\}/);

  const listeners = new Map<string, () => void>();
  const box = {
    value: '',
    validity: { badInput: false },
    ownerDocument: { activeElement: null as unknown },
    addEventListener(type: string, fn: () => void) {
      listeners.set(type, fn);
    },
    removeEventListener(type: string) {
      listeners.delete(type);
    },
  };
  const committed: Array<number | null> = [];
  const unsettledEvents: Array<[string | null, boolean]> = [];
  const action = numberField(box, {
    value: 7,
    commit: (next) => committed.push(next),
    nullable: true,
    integer: 'exact',
    unsettled: (text, left) => unsettledEvents.push([text, left]),
  });
  box.ownerDocument.activeElement = box;
  listeners.get('focus')?.();

  // Typing a fraction that IEEE-754 rounds to 5 must never commit 5.
  box.value = '4.9999999999999999';
  listeners.get('input')?.();
  assert.deepEqual(committed, []);
  assert.deepEqual(unsettledEvents.at(-1), ['4.9999999999999999', false]);
  const blocker = numberBoxBlocker('Seed', '4.9999999999999999', 7, true);
  assert.match(blocker, /4\.9999999999999999/);
  const issues = fieldIssues(
    [{ id: 'root:1:seed', node_id: '1', input_name: 'seed', type: 'INT', prominent: true }],
    { 'root:1:seed': 7 },
    null,
    undefined,
    { 'root:1:seed': blocker },
  );
  assert.equal(issues.length, 1);
  assert.equal(issues[0].message, blocker);

  // Typing an unsafe integer must never commit a rounded value to autosave.
  box.value = '9007199254740993';
  listeners.get('input')?.();
  assert.deepEqual(committed, []);
  assert.deepEqual(unsettledEvents.at(-1), ['9007199254740993', false]);

  // Blurring restores 7 and emits a non-silent left notification naming the rejected text.
  box.ownerDocument.activeElement = null;
  listeners.get('blur')?.();
  assert.equal(box.value, '7');
  assert.deepEqual(unsettledEvents.at(-1), [null, true]);
  assert.match(numberBoxNote('Seed', '9007199254740993', 7), /did not take 9007199254740993: keeping 7/);

  // A valid safe integer commits normally.
  box.ownerDocument.activeElement = box;
  listeners.get('focus')?.();
  box.value = '42';
  listeners.get('input')?.();
  assert.deepEqual(committed, [42]);
  assert.deepEqual(unsettledEvents.at(-1), [null, false]);

  // Updating with a stored BigInt displays its exact digits without marking it unsettled.
  box.ownerDocument.activeElement = null;
  listeners.get('blur')?.();
  action.update({
    value: BIG_SEED,
    commit: (next) => committed.push(next),
    nullable: true,
    integer: 'exact',
    unsettled: (text, left) => unsettledEvents.push([text, left]),
  });
  assert.equal(box.value, BIG_SEED_TEXT);
  assert.deepEqual(unsettledEvents.at(-1), [null, false]);
  action.destroy();
});

test('mounted WorkspaceRecords, ExperimentLibrary and StatusMessages handle paginated exact experiments and export refusal', async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    const url = String(input);
    if (url.includes('offset=100')) return new Response(EXPERIMENT_PAGE_2, { status: 200 });
    return new Response(EXPERIMENT_PAGE_1, { status: 200 });
  };
  try {
    const client = new StudioClient('tok');
    const recordsBody = await renderComponent('./views/WorkspaceRecords.svelte', {
      snapshot: { records: {} },
      draft: emptyDraft(),
      selected: null,
      activeJobs: [],
      layout: { width: 340, showTelemetry: true, showConsole: false, view: 'projects' },
      setNotice() {},
      changeDraft() {},
      applyRecord: async () => {},
      fail() {},
      client,
      onrefresh: async () => {},
    });
    assert.match(recordsBody, /Project library/);
    assert.match(recordsBody, /Saved projects/);

    const expBody = await renderComponent('./components/ExperimentLibrary.svelte', {
      client,
      projectId: 'proj-1',
      gridId: 'grid-1',
      onload: async () => {},
      onresume: async () => {},
    });
    assert.match(expBody, /Project experiments/);
    assert.match(expBody, /Load definition for a new preview/);

    // Execute ExperimentLibrary's real refresh handler across two pages against real StudioClient.
    const expCode = await componentFunctions('./components/ExperimentLibrary.svelte', ['refresh']);
    const expView = new Function(
      'client',
      'loadRecordCatalog',
      `'use strict';
      let records = [];
      ${expCode}
      return { refresh, records: () => records };`,
    )(client, loadRecordCatalog);
    await expView.refresh();
    assert.equal(expView.records().length, 2);
    const loaded = expView.records()[0];
    const loaded2 = expView.records()[1];
    assert.deepEqual(recordProjects(loaded.data), ['proj-1']);
    const def = experimentDefinition(loaded.data);
    assert.equal(def.draft.values['root:1:seed'], BIG_SEED);
    assert.equal(def.valuesA, `[${BIG_SEED_TEXT},9007199254740994]`);
    const def2 = experimentDefinition(loaded2.data);
    assert.equal(def2.draft.values['root:1:seed'], 9007199254740995n);
    assert.equal(def2.valuesA, '[9007199254740995,9007199254740996]');
    assert.match(gridDefinitionKey(def.draft, def), /9007199254740993/);
    assert.ok(reviewIdentity(def.draft, def).length > 0);
    assert.match(validateBlocker(true, def), /9007199254740993/);

    // StatusMessages visibly renders a draft export refusal while keeping the conflict notice.
    const statusBody = await renderComponent('./components/StatusMessages.svelte', {
      messages: { notice: '', error: '', localError: '' },
      connection: { connected: true, state: 'connected', snapshot: {} },
      submission: { storageWarning: '', pending: null },
      autosave: {
        retained: false,
        storageError: '',
        exportError: 'other lost precision before Studio could write it.',
        conflict: true,
        exportSaved() {},
        resume() {},
        exportDraft() {},
        keep() {},
        dismissExportError() {},
      },
      draft: emptyDraft(),
      busy: false,
      ondismiss() {},
      onload() {},
      connect: async () => {},
      reconcilePending: async () => {},
      retryPending: async () => {},
    });
    assert.match(statusBody, /other lost precision before Studio could write it\./);
    assert.match(statusBody, /Another tab saved a newer draft/);

    // Settings Export recoverable draft writes exact BigInts and routes rounded-number refusals to fail.
    const settingsCode = await componentFunctions('./views/Settings.svelte', ['exportDraft']);
    const settingsDownloads: Array<[string, string]> = [];
    const settingsFailures: unknown[] = [];
    const runSettingsExport = (draft: unknown) =>
      new Function(
        'draft',
        'exportJSON',
        'fail',
        `'use strict';
        ${settingsCode}
        exportDraft();`,
      )(
        draft,
        (value: unknown, name: string) => settingsDownloads.push([name, writeExactJSON(value)]),
        (cause: unknown) => settingsFailures.push(cause),
      );
    runSettingsExport({ ...emptyDraft(), values: { 'root:1:seed': BIG_SEED } });
    assert.equal(settingsFailures.length, 0);
    assert.equal(settingsDownloads.length, 1);
    assert.equal(settingsDownloads[0][0], 'monarch-draft.json');
    assert.match(settingsDownloads[0][1], /"root:1:seed": 9007199254740993\b/);
    assert.doesNotMatch(settingsDownloads[0][1], /"9007199254740993"/);
    runSettingsExport({
      ...emptyDraft(),
      values: { 'root:1:seed': BIG_SEED, 'root:2:other': 9007199254740992 },
    });
    assert.equal(settingsDownloads.length, 1);
    assert.equal(settingsFailures.length, 1);
    assert.match(String(settingsFailures[0]), /precision|safe integer|round|wrote nothing/i);
  } finally {
    globalThis.fetch = realFetch;
  }
});
