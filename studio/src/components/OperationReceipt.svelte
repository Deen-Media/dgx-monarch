<script lang="ts">
  import type { StudioClient } from '../api';
  import type { OperationRecord } from '../contracts';
  import { exportText } from '../files';
  import { readExactJSON, showExactJSON, writeExactJSON } from '../exactJson';
  import { keyedRecord } from '../keyedRecord.svelte';
  let { client, operation }: { client: StudioClient; operation: OperationRecord } = $props();
  /** The full record, read with every digit of each whole number, such as a gated prompt's seed. */
  async function read(id: string) {
    const result = await client.request<OperationRecord>(
      `/operations/${encodeURIComponent(id)}`,
      undefined,
      'GET',
      readExactJSON,
    );
    if (result.id !== id || result.summary)
      throw new Error('The full operation receipt was not returned.');
    return result;
  }
  /** Download the receipt as it was recorded; a number the browser holds rounded is refused. */
  function exportReceipt(value: OperationRecord) {
    exportError = '';
    try {
      exportText(writeExactJSON(value), `operation-${value.id}.json`);
    } catch (cause) {
      exportError = cause instanceof Error ? cause.message : String(cause);
    }
  }
  let exportError = $state('');
  // Polls replace the summary row every tick; only a new operation id clears the receipt.
  const receipt = keyedRecord<OperationRecord>(read, () => ({
    id: operation.id,
    revision: `${operation.state ?? ''}:${operation.updated_at ?? ''}`,
    live: operation.state === 'applying',
  }));
</script>

<button disabled={receipt.loading} onclick={() => receipt.refresh()}>Refresh full receipt</button>
{#if receipt.error}<p role="alert">{receipt.error}</p>{/if}
{#if exportError}<p role="alert">{exportError}</p>{/if}
{#if receipt.loading && !receipt.value}<p role="status">Loading operation receipt…</p>{/if}
{#if receipt.value}
  {@const value = receipt.value}
  <button onclick={() => exportReceipt(value)}>Export receipt</button>
  <pre>{showExactJSON(value)}</pre>
{/if}
