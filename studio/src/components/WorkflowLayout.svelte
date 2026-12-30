<script lang="ts">
  import { onDestroy } from 'svelte';
  import type { Binding, Draft } from '../model';
  import { fieldLabel } from '../model';
  import { layoutWorkflow, typedJSON, unchangedWorkflow } from '../workflowLayout';
  import { numberBoxBlocker, numberBoxNote, numberField } from '../numberField';
  import { readExactFile, showExactJSON } from '../exactJson';
  import type { ChangeDraft, InspectWorkflow, ReportError } from '../contracts';
  let {
    draft,
    bindings = $bindable(),
    rawWorkflow = $bindable(),
    changeDraft,
    inspect,
    fail,
    onunsettled,
  }: {
    draft: Draft;
    bindings: Binding[];
    rawWorkflow: string;
    changeDraft: ChangeDraft;
    inspect: InspectWorkflow;
    fail: ReportError;
    onunsettled?: (key: string, reason: string | null) => void;
  } = $props();
  let orderShown = $state<Record<string, string>>({});
  let orderLeft = $state<Record<string, string>>({});
  const orderBlocked = $derived(Object.keys(orderShown).length > 0);
  // A layout change writes the JSON box anew, so it waits until typed text is validated or discarded.
  const own = $derived(draft.workflow ? $state.snapshot(draft.workflow) : null);
  const typed = $derived(!!typedJSON(rawWorkflow, own));
  $effect(() => {
    const live = new Set(bindings.map((b) => b.id));
    let changedShown = false;
    const nextShown: Record<string, string> = {};
    for (const [id, text] of Object.entries(orderShown)) {
      if (live.has(id)) nextShown[id] = text;
      else {
        changedShown = true;
        onunsettled?.(`layout:${id}:order`, null);
      }
    }
    if (changedShown) orderShown = nextShown;
    let changedLeft = false;
    const nextLeft: Record<string, string> = {};
    for (const [id, text] of Object.entries(orderLeft)) {
      if (live.has(id)) nextLeft[id] = text;
      else changedLeft = true;
    }
    if (changedLeft) orderLeft = nextLeft;
  });
  onDestroy(() => {
    for (const id of Object.keys(orderShown)) onunsettled?.(`layout:${id}:order`, null);
  });
  function onOrderState(
    id: string,
    label: string,
    stored: unknown,
    text: string | null,
    left: boolean,
  ) {
    if (left) {
      if (id in orderShown) orderLeft = { ...orderLeft, [id]: orderShown[id] };
    } else if (text !== null && id in orderLeft) {
      const rest = { ...orderLeft };
      delete rest[id];
      orderLeft = rest;
    }
    if (text === null) {
      if (id in orderShown) {
        const rest = { ...orderShown };
        delete rest[id];
        orderShown = rest;
      }
      onunsettled?.(`layout:${id}:order`, null);
    } else {
      if (orderShown[id] !== text) orderShown = { ...orderShown, [id]: text };
      onunsettled?.(`layout:${id}:order`, numberBoxBlocker(label, text, stored, false));
    }
  }
  function configureBinding(id: string, change: Partial<Binding>) {
    bindings = bindings.map((b) => (b.id === id ? { ...b, ...change } : b));
    if (draft.workflow) {
      const updated = layoutWorkflow($state.snapshot(draft.workflow), $state.snapshot(bindings));
      changeDraft({ workflow: updated.workflow }); // first: Undo keeps the box as it was
      rawWorkflow = updated.rawWorkflow;
    }
  }
  async function rebind(source: string, target: string) {
    if (!draft.workflow || !target) return;
    const workflow = structuredClone($state.snapshot(draft.workflow));
    workflow.extra ??= {};
    workflow.extra.dgxm_studio ??= {};
    workflow.extra.dgxm_studio.bindings ??= {};
    workflow.extra.dgxm_studio.bindings[source] = {
      ...(workflow.extra.dgxm_studio.bindings[source] ?? {}),
      target,
    };
    await inspect(workflow, draft.workflowName, true);
  }
  /** Check the edited text and load it with every digit; a number no browser can hold is refused by name. */
  function validateEdited() {
    try {
      const edited = readExactFile(rawWorkflow) as NonNullable<Draft['workflow']>;
      const unchanged = unchangedWorkflow($state.snapshot(draft.workflow), edited);
      void inspect(edited, draft.workflowName, unchanged);
    } catch (e) {
      fail(e);
    }
  }
</script>

<p class="muted">
  Choose prominent inputs and display labels. Stable binding identities are retained with the
  workflow.
</p>
{#if typed}<p class="warning" role="status">
    The workflow JSON below holds text that is not checked yet. Validate or discard it there, then
    change the layout.
  </p>{/if}
{#each bindings as binding (binding.id)}
  {@const orderLabel = `${fieldLabel(binding)} order`}
  {@const orderError = numberBoxBlocker(
    orderLabel,
    orderShown[binding.id] ?? null,
    binding.order,
    false,
  )}
  {@const orderNote = numberBoxNote(orderLabel, orderLeft[binding.id] ?? null, binding.order)}
  <div class="layout-field">
    <label
      ><input
        type="checkbox"
        checked={!!binding.prominent}
        disabled={typed}
        onchange={(e) => configureBinding(binding.id, { prominent: e.currentTarget.checked })}
      />Prominent</label
    ><input
      aria-label={`Label for ${binding.id}`}
      value={fieldLabel(binding)}
      disabled={typed}
      onchange={(e) => configureBinding(binding.id, { label: e.currentTarget.value })}
    /><code>{binding.id}</code>
    <div class="input-row">
      <label
        >Group<input
          value={String(binding.group ?? '')}
          disabled={typed}
          onchange={(e) => configureBinding(binding.id, { group: e.currentTarget.value })}
        /></label
      ><label
        >Order<input
          type="number"
          placeholder="0"
          disabled={typed}
          aria-invalid={!!orderError}
          use:numberField={{
            value: binding.order,
            commit: (order) => {
              if (order !== null) {
                if (binding.id in orderLeft) {
                  const rest = { ...orderLeft };
                  delete rest[binding.id];
                  orderLeft = rest;
                }
                configureBinding(binding.id, { order });
              }
            },
            event: 'change',
            unsettled: (text, left) =>
              onOrderState(binding.id, orderLabel, binding.order, text, left),
          }}
        /></label
      >
    </div>
    {#if orderError}<small class="error" role="status">{orderError}</small>{/if}
    {#if orderNote}<small class="warning" role="status">{orderNote}</small>{/if}
    {#if binding.resolved === false}<label
        >Rebind to a supported input<select
          value=""
          disabled={typed}
          onchange={(e) => void rebind(binding.id, e.currentTarget.value)}
          ><option value="">Choose stable target identity</option
          >{#each bindings.filter((b) => b.resolved !== false) as target}<option value={target.id}
              >{fieldLabel(target)} · {target.id}</option
            >{/each}</select
        ></label
      >{/if}
  </div>{/each}
<details>
  <summary>Inspect / repair workflow JSON</summary><textarea
    rows="12"
    class="mono"
    bind:value={rawWorkflow}
    spellcheck="false"
    readonly={orderBlocked}
    aria-label="Workflow JSON"></textarea><button disabled={orderBlocked} onclick={validateEdited}
    >Validate edited workflow</button
  >{#if typed}<button onclick={() => (rawWorkflow = own ? showExactJSON(own) : '')}
      >Discard edited text</button
    >{/if}
</details>
