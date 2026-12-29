<script lang="ts">
  import type { StudioClient } from '../api';
  import type { Snapshot, StoredRecord } from '../contracts';
  import { CATALOG_RETRY_MS, projectCatalog } from '../projectCatalog';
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
    error = $state(''),
    asked = $state(0);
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
    void asked; // Read again starts over
    let current = true,
      failures = 0,
      timer: ReturnType<typeof setTimeout> | undefined;
    error = '';
    projects = [];
    const read = () => {
      loading = true;
      void projectCatalog(api, version)
        .then((rows) => {
          if (current) [projects, error] = [rows, ''];
        })
        .catch((cause) => {
          if (!current) return;
          error = `Project catalog unavailable: ${cause instanceof Error ? cause.message : String(cause)}`;
          const pause = CATALOG_RETRY_MS[failures++];
          if (pause) timer = setTimeout(read, pause);
        })
        .finally(() => {
          if (current) loading = false;
        });
    };
    read();
    return () => {
      current = false;
      clearTimeout(timer);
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
{#if error}<small role="status" class:sr-only={compact}>{error}</small><button
    type="button"
    title={error}
    disabled={loading}
    onclick={() => asked++}>Read projects again</button
  >{/if}
