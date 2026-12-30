<script lang="ts">
  import type { OperationRecord } from '../contracts';
  import { planCards } from '../jobFailure';
  import ConsentCard from './ConsentCard.svelte';
  let { plan }: { plan: OperationRecord } = $props();
  // The plan's own text below holds both as well, but with every line break written as \n.
  const change = $derived((plan.adapter_plan ?? {}) as { notes?: unknown; diff?: unknown });
  const notes = $derived(
    Array.isArray(change.notes) ? change.notes.filter((note) => typeof note === 'string') : [],
  );
  const diff = $derived(typeof change.diff === 'string' ? change.diff : '');
  const cards = $derived(planCards(plan));
</script>

{#each cards as card (`${card.key} ${card.id}`)}<ConsentCard {card} />{/each}
{#each notes as note}<p>{note}</p>{/each}
{#if diff}<h4>Changes to the file</h4>
  <pre>{diff}</pre>{/if}
