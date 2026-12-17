<script lang="ts">
  import { lostCells, type Grid } from '../gridState';
  let {
    grid,
    selected,
    retryPending,
    disabled,
    onretry,
  }: {
    grid: Grid;
    /** The indices of the cells ticked for retry. */
    selected: number[];
    /** A retry whose outcome is unknown is reconciled before another starts. */
    retryPending: boolean;
    disabled: boolean;
    onretry: () => void;
  } = $props();
  const lost = $derived(retryPending ? [] : lostCells(grid, selected));
  const several = $derived(lost.length > 1);
  const named = $derived(
    several ? `${lost.slice(0, -1).join(', ')} and ${lost.at(-1)}` : String(lost[0]),
  );
</script>

<button {disabled} onclick={onretry}
  >{retryPending
    ? 'Reconcile retained retry'
    : `Retry ${selected.length} selected ${selected.length === 1 ? 'cell' : 'cells'}`}</button
>
{#if lost.length}<p class="warning" role="status">
    {several ? 'Cells' : 'Cell'}
    {named}
    {several ? 'are' : 'is'} lost: the driver holds {several ? 'their prompts' : 'its prompt'} in neither
    its queue nor its history, so Studio cannot tell whether {several ? 'they' : 'it'} ran. Retry runs
    {several ? 'them again as new jobs' : 'it again as a new job'}.
  </p>{/if}
