<script lang="ts">
  import type { Connection } from '../connection.svelte';
  import type { Job } from '../contracts';
  import { onDestroy, tick, untrack } from 'svelte';
  import { finalOutput } from '../jobFollow';
  import { jobSummary } from '../jobProvenance';
  import { focusPlace, queueFocus, queueRowId } from '../queueFocus';
  import { emptyQueueText, isActive, keptPage, settledJobs, type SnapshotIds } from '../queueRows';
  import QueueRow from '../components/QueueRow.svelte';
  let {
    connection,
    busy,
    refresh,
    fail,
    jobAction,
    onconsent,
  }: {
    /** The snapshot gives the jobs, the outputs a row shows and the consent operation's row. */
    connection: Pick<Connection, 'client' | 'snapshot' | 'capabilities'>;
    busy: boolean;
    refresh: () => Promise<void>;
    fail: (error: unknown) => void;
    jobAction: (job: Job, action: 'cancel' | 'retry') => Promise<void>;
    onconsent?: (job: Job) => void;
  } = $props();
  const client = $derived(connection.client);
  const jobs = $derived(connection.snapshot.jobs);
  const artifacts = $derived(connection.snapshot.artifacts ?? []);
  const operations = $derived(connection.capabilities.operations ?? []);
  let selectedJob = $state<Job | null>(null);
  // The status line's Queue link names one job; this visit takes the request once and opens its
  // row when the first history load settles. A row that load lacks, whether a filter or the load
  // window leaves it out, is read by its identity and pinned above the history pages.
  let focus = queueFocus.take(),
    pinned = $state<Job | null>(null);
  let history = $state<Job[]>([]),
    cursor = $state<string | null>(null),
    loading = $state(true),
    unread = $state(false),
    query = $state(''),
    status = $state(''),
    page = $state(0);
  let revision = 0,
    revealing = 0;
  // A read that ends after the view was left changes and reports nothing.
  onDestroy(() => {
    revision++;
    revealing++;
  });
  const active = $derived(jobs.filter(isActive));
  const terminal = $derived(
    history
      .map((job) => jobs.find((current) => current.id === job.id) ?? job)
      .filter((job) => job.id !== pinned?.id && !active.some((current) => current.id === job.id)),
  );
  const top = $derived.by(() => {
    const id = pinned?.id;
    if (!pinned || active.some((job) => job.id === id)) return [];
    return [jobs.find((job) => job.id === id) ?? pinned];
  });
  const shown = $derived([...active, ...top, ...terminal.slice(page * 40, (page + 1) * 40)]);
  async function load(reset = false, keepPosition = false) {
    const ticket = reset ? ++revision : revision;
    loading = true;
    unread = false;
    const params = new URLSearchParams({ limit: '100', q: query, status });
    if (!reset && cursor) params.set('cursor', cursor);
    try {
      const result = await client.request<{ items: Job[]; next_cursor: string | null }>(
        `/jobs?${params}`,
      );
      if (ticket !== revision) return;
      const replace = reset || history.length >= 2000;
      history = replace ? result.items : [...history, ...result.items];
      cursor = result.next_cursor;
      // The pages hold the settled rows alone; the active ones of this load stand above them.
      if (replace) page = keepPosition ? keptPage(page, terminal.length) : 0;
    } catch (cause) {
      // A search that a newer one overtook reports nothing: its failure is not about this list.
      if (ticket === revision) {
        // The rows on show are of the earlier read, so nothing goes on from them.
        if (reset) cursor = null;
        unread = true;
        fail(cause);
      }
    } finally {
      if (ticket === revision) {
        loading = false;
        if (focus) void reveal(focus);
        focus = null;
      }
    }
  }
  /** Select, expand and scroll to the requested row: in place, or pinned when the load lacks it. */
  async function reveal(id: string) {
    const ticket = ++revealing;
    const place = focusPlace(id, active, terminal);
    if (place) page = place.page ?? page;
    let job = place?.job ?? jobs.find((row) => row.id === id);
    try {
      job ??= await jobSummary(client, id);
    } catch (cause) {
      return ticket === revealing ? fail(cause) : undefined;
    }
    // The row asked for last is the one that opens, whichever read answers last.
    if (ticket !== revealing) return;
    if (!place) pinned = job;
    selectedJob = job;
    await tick();
    document.getElementById(queueRowId(id))?.scrollIntoView({ block: 'nearest' });
  }
  let observed: SnapshotIds | null = null;
  $effect(() => {
    // A job that settles after the history load must come back through history.
    const { next, settled } = settledJobs(observed, jobs);
    observed = next;
    if (settled.length) untrack(() => void load(true, true));
  });
  const empty = $derived(emptyQueueText(query, status, loading));
  $effect(() => {
    // Read again for another filter, and for the new client that a Reconnect hands this view.
    client;
    query;
    status;
    const timer = setTimeout(() => void load(true), 200);
    return () => clearTimeout(timer);
  });
</script>

<section class="page-section">
  <div class="section-heading">
    <div>
      <span class="eyebrow">AUTHORITATIVE EXECUTION</span>
      <h1>Queue & history</h1>
    </div>
    <button onclick={() => void refresh().catch(fail)}>Refresh</button>
  </div>
  <div class="filter-bar">
    <input
      type="search"
      bind:value={query}
      placeholder="Search durable job provenance"
      aria-label="Search job history"
    /><select bind:value={status} aria-label="Filter job history state"
      ><option value="">All history states</option
      >{#each ['succeeded', 'failed', 'cancelled', 'lost', 'unknown'] as state}<option
          >{state}</option
        >{/each}</select
    ><button disabled={loading} onclick={() => void load(true)}>Refresh history</button>
  </div>
  {#if connection.snapshot.jobs_truncated}<p class="warning" role="status">
      The live snapshot is limited; additional jobs may exist. Search or load more durable history
      to find jobs outside this snapshot.
    </p>{/if}
  <p class="muted">
    {active.length} active or unresolved jobs remain visible above {history.length} loaded history records
    (maximum 2,000 per window).
  </p>
  {#each shown as job (job.id)}<QueueRow
      {client}
      {job}
      output={finalOutput(job.id, artifacts)}
      open={selectedJob?.id === job.id}
      {busy}
      {operations}
      ontoggle={(open) => {
        if (open) selectedJob = job;
        else if (selectedJob?.id === job.id) selectedJob = null;
      }}
      {jobAction}
      {onconsent}
    />{/each}{#if unread}<p class="warning" role="status">
      The job history could not be read, so jobs may be missing from this list.
      <button onclick={() => void load(true)}>Try again</button>
    </p>{:else if !shown.length}<div class="empty-state">
      <h2>{empty.title}</h2>
      <p>{empty.detail}</p>
    </div>{/if}
  <div class="pagination">
    <button disabled={page === 0} onclick={() => page--}>Previous history page</button><span
      >History page {page + 1}</span
    ><button disabled={(page + 1) * 40 >= terminal.length} onclick={() => page++}
      >Next history page</button
    >
  </div>
  {#if cursor}<button disabled={loading} onclick={() => void load()}
      >{history.length >= 2000 ? 'Next history window' : 'Load more history'}</button
    >{/if}
</section>
