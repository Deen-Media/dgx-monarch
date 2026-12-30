<script lang="ts">
  import type { Binding, Draft } from '../model';
  import { bindingError, NOT_RUNNING, seedFields } from '../model';
  import type {
    Catalog,
    WorkflowEntry,
    ChangeDraft,
    InspectWorkflow,
    ReportError,
    GraphConnection,
  } from '../contracts';
  import { exportJSON, jsonName } from '../files';
  import { readExactFile } from '../exactJson';
  import { checkImportFile, checkRequestBody, type StudioClient } from '../api';
  import { filterKeyAction, loadWorkflow, workflowChoices, workflowTitle } from '../workflowChoice';
  import { operationChoices, outputSummary, workflowTraits } from '../workflowTraits';
  import { editImageNeed } from '../editHandoff';
  import { durationGroups, inputMetadata, synchronized } from '../frameCounts';
  import { fieldIssues, inspectionIssues, summaryIssues } from '../fieldIssues';
  import { followIssues, type IssueRefresh } from '../issueRefresh';
  import { presentFields } from '../fieldPresentation';
  import { workflowGraph } from '../workflowGraph';
  import { footerRoom } from '../footerRoom';
  import AssetEditor from '../components/AssetEditor.svelte';
  import DurationControl from '../components/DurationControl.svelte';
  import Field from '../components/Field.svelte';
  import InputLineage from '../components/InputLineage.svelte';
  import IssueSummary from '../components/IssueSummary.svelte';
  import LoraStack from '../components/LoraStack.svelte';
  import PromptStyles from '../components/PromptStyles.svelte';
  import WorkflowLayout from '../components/WorkflowLayout.svelte';
  let {
    client,
    draft,
    bindings = $bindable(),
    rawWorkflow = $bindable(),
    controlTab = $bindable(),
    bindingErrors,
    catalog,
    connections,
    workflows,
    workflowId,
    requestLimit,
    dirty,
    busy,
    pending,
    driverState,
    confirmation = '',
    changeDraft,
    inspect,
    fail,
    undo,
    prepareJob,
    rebind,
    issueRefresh,
    catalogError = '',
    refreshCatalog,
    workflowQuery = $bindable(''),
  }: {
    client: StudioClient;
    draft: Draft;
    bindings: Binding[];
    rawWorkflow: string;
    controlTab: string;
    bindingErrors: string[];
    catalog: Catalog;
    connections: GraphConnection[];
    workflows: WorkflowEntry[];
    /** The bundled workflow the draft came from, or '' for any other workflow. */
    workflowId: string;
    requestLimit: number;
    dirty: boolean;
    busy: boolean;
    pending: boolean;
    driverState?: string;
    /** The brief line after an accepted submit, or ''. */
    confirmation?: string;
    changeDraft: ChangeDraft;
    inspect: InspectWorkflow;
    fail: ReportError;
    /** Restores the draft as it was before the last change; absent while there is none to restore. */
    undo?: () => void;
    /** Generate starts a valid job at once; with `review` true it opens Review settings first. */
    prepareJob: (review?: boolean) => Promise<void>;
    /** Apply values that change a dynamic choice and rebuild the bindings from them. */
    rebind: (values: Draft['values']) => Promise<void>;
    /** App's inspection guard and the way to show a fresh inspection's issues and connections. */
    issueRefresh?: IssueRefresh;
    catalogError?: string;
    refreshCatalog: () => Promise<void>;
    /** The workflow filter's text; it starts empty on each mount unless a parent binds it. */
    workflowQuery?: string;
  } = $props();
  // Prompt and Negative prompt where the roles are known; other text boxes name their node.
  let names = $derived(presentFields(draft, bindings, catalog.object_info));
  // A workflow too deeply nested to read whole is read in part; the page says so.
  let graphNote = $derived(workflowGraph(draft.workflow, catalog.object_info).note);
  // A field the draft cannot submit keeps Generate off; the summary names it, by the name the
  // field shows, its node when another field shows that name too, and why.
  let unsettled = $state<Record<string, string>>({});
  let unsettledControls = $state<Record<string, string>>({});
  function setUnsettled(id: string, reason: string | null) {
    if (reason) {
      if (unsettled[id] !== reason) unsettled = { ...unsettled, [id]: reason };
    } else if (id in unsettled) {
      const next = { ...unsettled };
      delete next[id];
      unsettled = next;
    }
  }
  function setControlUnsettled(key: string, reason: string | null) {
    if (reason) {
      if (unsettledControls[key] !== reason)
        unsettledControls = { ...unsettledControls, [key]: reason };
    } else if (key in unsettledControls) {
      const next = { ...unsettledControls };
      delete next[key];
      unsettledControls = next;
    }
  }
  let durations = $derived(
    durationGroups(draft.workflow, bindings, catalog.object_info).filter(synchronized),
  );
  let invalid = $derived(fieldIssues(bindings, draft.values, draft.workflow, names, unsettled));
  const liveBindingIds = $derived(new Set(bindings.map((b) => b.id)));
  const liveDurationKeys = $derived(new Set(durations.map((g) => g.key)));
  function controlKeyLive(key: string) {
    if (key.startsWith('layout:') && key.endsWith(':order')) {
      return liveBindingIds.has(key.slice('layout:'.length, -':order'.length));
    }
    if (key.startsWith('duration:')) {
      const rest = key.slice('duration:'.length);
      const cut = rest.lastIndexOf(':');
      return cut > 0 && liveDurationKeys.has(rest.slice(0, cut));
    }
    if (key.startsWith('lora:')) return draft.lora_stack.length > 0;
    return true;
  }
  $effect(() => {
    let stale = false;
    const next: Record<string, string> = {};
    for (const [key, reason] of Object.entries(unsettledControls)) {
      if (controlKeyLive(key)) next[key] = reason;
      else stale = true;
    }
    if (stale) unsettledControls = next;
  });
  let controlIssues = $derived(
    Object.entries(unsettledControls)
      .filter(([key]) => controlKeyLive(key))
      .map(([, text]) => ({ text })),
  );
  let issues = $derived([
    ...controlIssues,
    ...summaryIssues(invalid, inspectionIssues(bindingErrors, bindings, draft.workflow, names)),
  ]);
  // An edit can resolve a workflow issue, so Create checks the draft again once edits settle.
  let checking = $state(false);
  $effect(() =>
    followIssues(
      issueRefresh,
      bindingErrors,
      { client: () => client, draft: () => draft },
      (on) => (checking = on),
    ),
  );
  let visibleBindings = $derived(
    (controlTab === 'advanced'
      ? [...bindings]
      : bindings.filter((b) => b.prominent || b.display?.prominent)
    ).sort((a, b) => Number(a.order ?? 0) - Number(b.order ?? 0)),
  );
  // What the graph loads, makes and saves decides the operations it offers and the output it
  // names. Until an inspection lists its inputs, nothing is known and every operation stays.
  let traits = $derived(
    draft.workflow && bindings.length
      ? workflowTraits(draft.workflow, bindings, draft.values, catalog.object_info)
      : null,
  );
  let operations = $derived(operationChoices(traits, draft.operation));
  let operationNeed = $derived(operations.find((o) => o.id === draft.operation)?.need ?? null);
  let metadata = $derived(inputMetadata(draft.workflow, bindings, catalog.object_info));
  // Duration follows the last size field it shows, or ends the list when none shows.
  let durationAnchor = $derived(
    [...visibleBindings].reverse().find((b) => ['width', 'height'].includes(b.input_name ?? ''))
      ?.id ?? '',
  );
  // Under Random the companion replaces every seed field for each job and records the seeds.
  let randomSeeds = $derived(draft.seed_policy === 'random');
  let seedIds = $derived(new Set(seedFields(draft.workflow, bindings).map((b) => b.id)));
  // A valid seed field then reads Random each run; one Studio cannot submit stays open to repair.
  const seedLocked = (binding: Binding) =>
    randomSeeds && seedIds.has(binding.id) && !bindingError(binding, draft.values[binding.id]);
  // Nothing accepts a connection at the driver origin, so a job could not be queued.
  let stopped = $derived(driverState === NOT_RUNNING);
  // Under Edit, the image input that Send to edit fills must hold an image the driver offers.
  let editNeed = $derived(editImageNeed(draft, bindings, catalog.object_info));
  let generateOff = $derived(
    busy ||
      !draft.workflow ||
      !!invalid.length ||
      !!controlIssues.length ||
      pending ||
      stopped ||
      !!editNeed,
  );
  // The footer names the issues under Generate unless the driver, a submit line or the image that
  // Edit needs takes the place. The two buttons point at the reason that shows.
  let summarized = $derived(!stopped && !confirmation && !editNeed && issues.length > 0);
  let reasonId = $derived(
    stopped || (editNeed && !confirmation)
      ? 'generate-reason'
      : summarized
        ? 'generate-issues'
        : undefined,
  );
  // The template being inspected shows until the inspection ends; then the draft's own.
  let choosing = $state('');
  $effect(() => {
    if (!busy) choosing = '';
  });
  let filterInput: HTMLInputElement;
  let current = $derived(choosing || workflowId);
  let choices = $derived(workflowChoices(workflows, workflowQuery, current));
  let chosen = $derived(workflows.find((w) => w.id === current));
  function chooseWorkflow(entry: WorkflowEntry) {
    choosing = entry.id;
    void loadWorkflow(entry, inspect);
  }
  function filterKeydown(event: KeyboardEvent) {
    // Enter that confirms an input-method candidate finishes the text, nothing more.
    if (event.isComposing) return;
    const action = filterKeyAction(event.key, current, choices.matches);
    if (!action) return;
    event.preventDefault();
    if (action === 'clear') workflowQuery = '';
    else chooseWorkflow(action);
  }
  function clearFilter() {
    workflowQuery = '';
    filterInput.focus();
  }
  function fieldChange(binding: Binding, value: unknown) {
    const values = { ...draft.values, [binding.id]: value };
    // A dynamic choice changes which child inputs exist, so the bindings are rebuilt.
    if (binding.schema?.dynamic) void rebind(values);
    else changeDraft({ values });
  }
  /** Load a workflow file with every digit it holds; a number no browser can hold is refused by name. */
  async function importWorkflow(file: File | undefined) {
    if (!file) return;
    try {
      checkImportFile(file.size, requestLimit, 'Workflow file');
      const workflow = readExactFile(await file.text()) as WorkflowEntry['workflow'];
      checkRequestBody({ workflow }, requestLimit, 'This workflow');
      await inspect(workflow, file.name);
    } catch (e) {
      fail(e);
    }
  }
</script>

<aside class="controls-panel">
  <div class="panel-title">
    <div>
      <span class="eyebrow">GENERATION</span>
      <h1>Create</h1>
    </div>
    <span class="tag" class:lime={dirty}>{dirty ? 'Draft edited' : 'Draft'}</span>
  </div>
  <label for="workflow">Workflow</label>
  <div class="workflow-filter">
    <input
      bind:this={filterInput}
      bind:value={workflowQuery}
      onkeydown={filterKeydown}
      type="search"
      placeholder="Filter by title or file name"
      aria-label="Filter workflows"
    /><button disabled={!workflowQuery} onclick={clearFilter} aria-label="Clear workflow filter"
      >Clear</button
    >
  </div>
  {#if workflowQuery && !choices.matches.length}<p class="muted">
      No packaged workflow matches this filter.
    </p>{/if}
  <select
    id="workflow"
    value={current}
    onchange={(e) => {
      const w = workflows.find((w) => w.id === e.currentTarget.value);
      if (w) chooseWorkflow(w);
    }}
    ><option value="">{draft.workflowName || 'Choose a workflow'}</option
    >{#each choices.options as w (w.id)}<option value={w.id} title={w.name}
        >{workflowTitle(w)}</option
      >{/each}</select
  >{#if chosen}<small class="workflow-file mono">{chosen.name}</small>{/if}{#if traits}<small
      class="workflow-output">Output: {outputSummary(traits)}</small
    >{/if}
  {#if graphNote}<p class="warning" role="status">{graphNote}</p>{/if}
  <div class="workflow-actions">
    <label class="button import-label"
      >Import JSON<input
        type="file"
        accept=".json,application/json"
        onchange={async (event) => {
          const input = event.currentTarget;
          try {
            await importWorkflow(input.files?.[0]);
          } finally {
            input.value = '';
          }
        }}
      /></label
    ><button
      disabled={!draft.workflow}
      onclick={() => {
        try {
          exportJSON(draft.workflow, jsonName(draft.workflowName || 'workflow'));
        } catch (e) {
          fail(e);
        }
      }}>Export</button
    ><button onclick={undo} disabled={!undo}>Undo</button>
  </div>
  <div class="input-row">
    <div>
      <label for="generation-operation">Job category</label><select
        id="generation-operation"
        value={draft.operation}
        aria-describedby={operationNeed ? 'operation-note operation-need' : 'operation-note'}
        onchange={(e) => changeDraft({ operation: e.currentTarget.value })}
        >{#each operations as operation (operation.id)}<option value={operation.id}
            >{operation.label}{operation.need ? ' (not supported)' : ''}</option
          >{/each}</select
      >
    </div>
    <div>
      <label for="seed-policy">Seed policy</label><select
        id="seed-policy"
        aria-describedby="seed-policy-note"
        value={draft.seed_policy}
        onchange={(e) => changeDraft({ seed_policy: e.currentTarget.value })}
        ><option value="fixed">Fixed</option><option value="random">Random</option></select
      >
    </div>
  </div>
  <small class="operation-note" id="operation-note"
    >Labels the job; the workflow decides what runs.</small
  >{#if operationNeed}<small class="warning operation-need" id="operation-need"
      >{operationNeed}</small
    >{/if}<small class="seed-policy-note" id="seed-policy-note"
    >{randomSeeds
      ? 'Random: each job gets new seeds. Review settings shows them, and any seed another node keeps the same.'
      : 'Fixed: jobs use the seed fields as they are.'}</small
  >
  <div class="tabs" aria-label="Generation sections">
    {#each [{ id: 'inputs', label: 'Inputs' }, { id: 'advanced', label: 'All inputs' }, { id: 'assets', label: 'Assets' }, { id: 'loras', label: 'LoRAs' }, { id: 'workflow', label: 'Layout' }] as tab}<button
        class:active={controlTab === tab.id}
        aria-pressed={controlTab === tab.id}
        onclick={() => (controlTab = tab.id)}>{tab.label}</button
      >{/each}
  </div>
  <div class="controls-scroll">
    {#if controlTab === 'inputs' || controlTab === 'advanced'}
      {#if !draft.workflow}<div class="empty-state">
          <span class="outline-icon">◇</span>
          <h3>Start with a workflow</h3>
          <p>
            Load a supported workflow to discover its typed model, prompt and sampling controls.
          </p>
        </div>{/if}
      {#if controlTab === 'inputs' && draft.workflow && !visibleBindings.length}<p class="muted">
          No prominent inputs configured. Use All inputs or customize Layout.
        </p>{/if}
      {#snippet durationControls()}{#each durations as group (group.key)}<DurationControl
            {group}
            values={draft.values}
            onchange={(values) => changeDraft({ values })}
            onunsettled={setControlUnsettled}
          />{/each}{/snippet}
      {#each visibleBindings as binding (binding.id)}<Field
          {binding}
          value={draft.values[binding.id]}
          meta={metadata[binding.id]}
          presentation={names.get(binding.id)}
          compact={controlTab === 'inputs'}
          locked={seedLocked(binding) ? 'Random each run' : ''}
          note={seedLocked(binding)
            ? 'Choose the Fixed seed policy to set this seed.'
            : randomSeeds && seedIds.has(binding.id)
              ? 'Chosen for each job: the Random policy replaces this value.'
              : ''}
          onchange={(value) => fieldChange(binding, value)}
          onunsettled={(reason) => setUnsettled(binding.id, reason)}
        />{#if binding.id === durationAnchor}{@render durationControls()}{/if}{/each}
      {#if draft.workflow && !durationAnchor}{@render durationControls()}{/if}
      {#if bindingErrors.length}<div
          class="validation-list"
          role="alert"
          id="inspection-issues"
          tabindex="-1"
        >
          <h3>Workflow needs attention</h3>
          {#if checking}<p class="muted">Checking these issues again after your edit.</p>{/if}
          {#each bindingErrors as issue}<p>{issue}</p>{/each}
        </div>{/if}
      <PromptStyles {draft} {bindings} {changeDraft} />
      {#if draft.parent_artifact_ids.length}<InputLineage
          ids={draft.parent_artifact_ids}
          clear={() => changeDraft({ parent_artifact_ids: [] })}
        />{/if}
    {:else if controlTab === 'assets'}<AssetEditor
        {client}
        {draft}
        bind:bindings
        {changeDraft}
      />{:else if controlTab === 'loras'}<LoraStack
        {draft}
        {catalog}
        {catalogError}
        {refreshCatalog}
        {connections}
        {changeDraft}
        onunsettled={setControlUnsettled}
      />{:else if controlTab === 'workflow'}<WorkflowLayout
        {draft}
        bind:bindings
        bind:rawWorkflow
        {changeDraft}
        {inspect}
        {fail}
        onunsettled={setControlUnsettled}
      />
    {/if}
  </div>
  <div class="submission-footer" use:footerRoom>
    <div class="target-line">
      <span class="status-dot" class:healthy={driverState === 'connected'}></span><span
        >Driver {driverState ?? 'unknown'}</span
      ><span class="muted">Backend admission</span>
    </div>
    <div class="generate-actions">
      <button
        class="review-settings"
        onclick={() => prepareJob(true)}
        disabled={generateOff}
        aria-describedby={reasonId}>Review settings</button
      ><button
        class="primary generate"
        onclick={() => prepareJob()}
        disabled={generateOff}
        aria-describedby={reasonId}>Generate <span>↗</span></button
      >
    </div>
    {#if stopped}<small id="generate-reason" class="warning"
        >Start the driver first; see Driver not running above.</small
      >{:else if confirmation}<small class="submit-confirmation" aria-hidden="true"
        >{confirmation}</small
      >{:else if editNeed}<small id="generate-reason" class="warning">{editNeed}</small
      >{:else if summarized}<IssueSummary
        {issues}
        blocking={invalid.length + controlIssues.length}
        {checking}
        bind:controlTab
      />{:else if !draft.workflow}<small>Choose or import a workflow to continue.</small
      >{:else}<small
        >Generate checks the draft and starts the job. Review settings shows it first.</small
      >{/if}
    <span class="sr-only" role="status">{confirmation}</span>
  </div>
</aside>
