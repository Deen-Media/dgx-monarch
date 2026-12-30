<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { loadRecordCatalog } from '../recordCatalog';
  import type { StudioClient } from '../api';
  import type { Artifact, ReportError, StoredRecord } from '../contracts';
  import ProjectMembership from './ProjectMembership.svelte';
  let {
    client,
    artifact,
    onsave,
    fail,
  }: {
    client: StudioClient;
    artifact: Artifact;
    onsave: (value: Artifact) => void;
    /** Told of a save that failed after this control was closed; on show, it says so itself. */
    fail: ReportError;
  } = $props();
  let projects = $state<StoredRecord[] | null>(null),
    selected = $state<string[]>([]),
    error = $state(''),
    busy = $state(false);
  const held = $derived(
    Array.isArray(artifact.project_ids)
      ? (artifact.project_ids as string[])
      : artifact.project_id
        ? [artifact.project_id]
        : [],
  );
  $effect(() => {
    selected = held;
  });
  onMount(() => {
    void loadRecordCatalog(client, 'projects')
      .then((result) => (projects = result))
      .catch((cause) => (error = String(cause)));
  });
  let departed = false;
  onDestroy(() => {
    departed = true;
  });
  async function save() {
    busy = true;
    error = '';
    try {
      onsave(
        await client.request<Artifact>(
          `/artifacts/${encodeURIComponent(artifact.id)}/projects`,
          { project_ids: $state.snapshot(selected), revision: artifact.membership_revision ?? 0 },
          'PUT',
        ),
      );
    } catch (cause) {
      if (departed) fail(cause);
      else error = String(cause);
    } finally {
      busy = false;
    }
  }
</script>

<ProjectMembership label="Output project membership" {projects} {held} bind:value={selected} />
<small>Membership does not move the output or change its frozen submission.</small>
<button disabled={busy} onclick={save}>Save output membership</button>
{#if error}<p role="alert">{error}</p>{/if}
