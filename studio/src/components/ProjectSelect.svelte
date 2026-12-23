<script lang="ts">
  import type { StudioClient } from '../api';
  import type { Snapshot, StoredRecord } from '../contracts';
  import { projectCatalog } from '../projectCatalog';
  import { catalogRevision } from '../recordCatalog';
  let {
    client,
    snapshot,
    value,
    onchange,
    label = 'Project',
    every = 'All projects',
    compact = false,
  }: {
    client: StudioClient;
    snapshot: Pick<Snapshot, 'records' | 'omitted'>;
    value: string;
    onchange: (id: string) => void;
    label?: string;
    every?: string;
    compact?: boolean;
  } = $props();
  let projects = $state<StoredRecord[]>([]),
    loading = $state(false),
    error = $state('');
  const revision = $derived(catalogRevision(snapshot, 'projects'));
  /** The option for a chosen project that the list does not hold, and why. */
  const unlisted = $derived.by(() => {
    if (!value || projects.some((project) => project.id === value)) return '';
    const known = snapshot.records.projects?.find((project) => project.id === value);
    const state = loading ? 'loading' : error ? 'catalog unavailable' : 'not in catalog';
    return `${known?.data.name ?? value} · ${state}`;
  });
  $effect(() => {
    const api = client,
      version = revision;
    let current = true;
    loading = true;
    error = '';
    projects = [];
    void projectCatalog(api, version)
      .then((rows) => {
        if (current) projects = rows;
      })
      .catch((cause) => {
        if (current)
          error = `Project catalog unavailable: ${cause instanceof Error ? cause.message : String(cause)}`;
      })
      .finally(() => {
        if (current) loading = false;
      });
    return () => {
      current = false;
    };
  });
</script>

<label>
  <span class:sr-only={compact}>{label}</span>
  <select
    {value}
    title={error || undefined}
    aria-busy={loading}
    onchange={(event) => onchange(event.currentTarget.value)}
  >
    <option value="">{every}</option>
    {#if unlisted}<option {value}>{unlisted}</option>{/if}
    {#each projects as project}<option value={project.id}>{project.data.name ?? project.id}</option
      >{/each}
  </select>
</label>
{#if error}<small role="status" class:sr-only={compact}>{error}</small>{/if}
