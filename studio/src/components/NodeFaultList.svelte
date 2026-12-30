<script lang="ts">
  import { moreFaults, type NodeFaults } from '../nodeFaults';
  let { faults }: { faults: NodeFaults } = $props();
</script>

{#if faults.lines.length}<ul class="node-faults">
    {#each faults.lines as line}<li>{line}</li>{/each}
    {#if faults.more}<li>{moreFaults(faults)}</li>{/if}
  </ul>{/if}
