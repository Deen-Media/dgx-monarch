<script lang="ts">
  import type { Binding } from '../model';
  import { fieldLabel } from '../model';
  import type { StudioClient } from '../api';
  import { axisExample, seedBoxBlocker, seedBoxNote, validateBlocker } from '../gridState';
  import { numberField } from '../numberField';
  import { stackedAxisBlocker, stackedAxisNote } from '../stackAxis';
  import StyleAxisCatalog from './StyleAxisCatalog.svelte';
  let {
    client,
    editable,
    stacked = new Map(),
    axisA = $bindable(''),
    axisB = $bindable(''),
    valuesA = $bindable(''),
    valuesB = $bindable(''),
    seedPolicy = $bindable('fixed'),
    seedBinding = $bindable(''),
    baseSeed = $bindable(0),
    excluded = $bindable(''),
    hasWorkflow,
    busy,
    blocked,
    onvalidate,
  }: {
    client: StudioClient;
    editable: Binding[];
    /** The inputs the draft's LoRA stack writes over, by binding id, with the loader input. */
    stacked?: Map<string, string>;
    axisA: string;
    axisB: string;
    valuesA: string;
    valuesB: string;
    seedPolicy: string;
    seedBinding: string;
    baseSeed: number;
    excluded: string;
    /** Whether the Create draft has a workflow for the grid to vary. */
    hasWorkflow: boolean;
    busy: boolean;
    /** Work in progress, or a pending dispatch, retry or recovery, holds the button. */
    blocked: boolean;
    onvalidate: () => void;
  } = $props();
  /** The Base seed box's text while it is not the seed held, as while one is typed; else null. */
  let seedBox = $state<string | null>(null);
  /** The text the box was last left with and did not take; null when there is none. */
  let seedLeft = $state<string | null>(null);
  const reason = $derived(
    seedBoxBlocker(seedBox, baseSeed) ||
      stackedAxisBlocker({ axisA, axisB }, stacked) ||
      validateBlocker(hasWorkflow, {
        axisA,
        axisB,
        valuesA,
        valuesB,
        seedPolicy,
        baseSeed,
        seedBinding,
      }),
  );
  /** The box commits whole numbers from 0 up; a cleared or partial box keeps the stored seed. */
  function commitSeed(value: number | null) {
    if (value !== null) baseSeed = value;
  }
  /**
   * The box says when its text is not that seed, and the line beside the button names it. A text
   * the box was left with stays named until the box is typed in again or the seed changes.
   */
  function seedShown(text: string | null, left: boolean) {
    seedLeft = left ? seedBox : null;
    seedBox = text;
  }
</script>

<div class="operation-grid">
  <div class="surface">
    <h3>Axis A</h3>
    <select bind:value={axisA} aria-label="First grid axis"
      ><option value="">Choose a typed input</option><option value="styles"
        >Named style stack</option
      >{#each editable as binding}<option value={binding.id}>{fieldLabel(binding)}</option
        >{/each}</select
    ><label
      >Values as JSON array<textarea
        bind:value={valuesA}
        rows="3"
        placeholder={`Example: ${axisExample(axisA)}`}></textarea></label
    >
    {#if stacked.has(axisA)}<p class="warning" role="status">
        {stackedAxisNote(axisA, stacked)}
      </p>{/if}
  </div>
  <div class="surface">
    <h3>Axis B (optional)</h3>
    <select bind:value={axisB} aria-label="Second grid axis"
      ><option value="">No second axis</option><option value="styles">Named style stack</option
      >{#each editable as binding}<option value={binding.id}>{fieldLabel(binding)}</option
        >{/each}</select
    ><label
      >Values as JSON array<textarea
        bind:value={valuesB}
        rows="3"
        placeholder={`Example: ${axisExample(axisB)}`}></textarea></label
    >
    {#if stacked.has(axisB)}<p class="warning" role="status">
        {stackedAxisNote(axisB, stacked)}
      </p>{/if}
  </div>
</div>
<StyleAxisCatalog
  {client}
  onchoose={(axis, id) => {
    if (axis === 'A') {
      axisA = 'styles';
      valuesA = JSON.stringify([[id]]);
    } else {
      axisB = 'styles';
      valuesB = JSON.stringify([[id]]);
    }
  }}
/>
<div class="filter-bar">
  <label
    >Seed policy<select bind:value={seedPolicy}
      ><option value="fixed">Fixed draft seeds (no randomization)</option><option value="increment"
        >Increment explicit seed per cell</option
      ></select
    ></label
  >
  {#if seedPolicy === 'increment'}<label
      >Seed binding<select bind:value={seedBinding}
        ><option value="">Choose seed input</option
        >{#each editable.filter( (binding) => ['seed', 'noise_seed'].includes(binding.input_name ?? '') ) as binding}<option
            value={binding.id}>{fieldLabel(binding)}</option
          >{/each}</select
      ></label
    ><label
      >Base seed<input
        type="number"
        min="0"
        step="1"
        use:numberField={{
          value: baseSeed,
          commit: commitSeed,
          integer: 'exact',
          min: 0,
          unsettled: seedShown,
        }}
      /></label
    >{/if}
  <label
    >Exclude cell numbers (comma separated)<input
      bind:value={excluded}
      placeholder="Example: 2,5"
    /></label
  >
</div>
<p>
  Execution target and topology are inherited from the active workflow and shown in each cell's
  backend preview. Maximum 1,024 cells.
</p>
<button
  class="primary"
  disabled={blocked || !!reason}
  aria-describedby={reason ? 'grid-validate-reason' : undefined}
  onclick={() => onvalidate()}>{busy ? 'Working…' : 'Validate every cell'}</button
>{#if reason}<small id="grid-validate-reason" class="warning validate-reason">{reason}</small
  >{/if}{#if seedLeft !== null}<small id="grid-seed-note" class="warning validate-reason"
    >{seedBoxNote(seedLeft, baseSeed)}</small
  >{/if}
