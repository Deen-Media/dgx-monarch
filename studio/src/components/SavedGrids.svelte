<script lang="ts">
  import { untrack } from 'svelte';
  import type { StudioClient } from '../api';
  import type { Grid } from '../gridState';
  let {
    client,
    disabled,
    onchoose,
  }: { client: StudioClient; disabled: boolean; onchoose: (id: string) => void } = $props();
  let rows = $state<Grid[]>([]),
    cursor = $state<string | null>(null),
    loading = $state(false),
    error = $state('');
  let generation = 0;
  /** Read the next page of saved grids; `reset` reads the list again from its start. */
  async function load(reset = false, api = client) {
    if (loading && !reset) return;
    const ticket = reset ? ++generation : generation,
      after = reset ? null : cursor;
    loading = true;
    error = '';
    try {
      const page = await api.request<{ items: Grid[]; next_cursor: string | null }>(
        `/grids${after ? '?cursor=' + encodeURIComponent(after) : ''}`,
      );
      if (ticket !== generation) return;
      rows = reset || rows.length >= 2000 ? page.items : [...rows, ...page.items];
      cursor = page.next_cursor;
    } catch (cause) {
      if (ticket !== generation) return;
      error = cause instanceof Error ? cause.message : String(cause);
      // The rows on show are of the earlier read, so nothing goes on from them.
      if (reset) cursor = null;
    } finally {
      if (ticket === generation) loading = false;
    }
  }
  // A Reconnect hands the page a new client, and the list is read again with it.
  $effect(() => {
    const api = client;
    untrack(() => void load(true, api));
  });
</script>

<label
  >Saved experiments<select
    value=""
    {disabled}
    onchange={(event) => onchoose(event.currentTarget.value)}
    ><option value="">Choose a saved grid</option>{#each rows as saved}<option value={saved.id}
        >{saved.id} · {saved.state}</option
      >{/each}</select
  ></label
>
{#if error}<p class="error" role="alert">The saved grids could not be read. {error}</p>
  <button disabled={loading} onclick={() => void load(!cursor)}>Try again</button
  >{:else if cursor}<button disabled={loading} onclick={() => void load()}
    >{rows.length >= 2000 ? 'Next saved-grid window' : 'Load more saved grids'}</button
  >{/if}
