<script lang="ts">
  import type { StoredRecord } from '../contracts';
  let {
    label,
    projects,
    held = [],
    value = $bindable(),
    disabled = false,
  }: {
    label: string;
    /** Null while the list is not read, or could not be. */
    projects: StoredRecord[] | null;
    /** The IDs the record or output came with, so one taken out stays on offer. */
    held?: string[];
    value: string[];
    disabled?: boolean;
  } = $props();
  // A select without an option for a chosen project shows nothing chosen and still sends it.
  // Only a list that was read tells which of them are gone.
  const unlisted = $derived(
    [...new Set([...held, ...value])].filter(
      (id) => !projects?.some((project) => project.id === id),
    ),
  );
</script>

<label
  >{label}<select multiple {disabled} bind:value
    >{#each unlisted as id (id)}<option value={id}>{id}{projects ? ' · not in catalog' : ''}</option
      >{/each}{#each projects ?? [] as project}<option value={project.id}
        >{project.data.name ?? project.id}</option
      >{/each}</select
  ></label
>
