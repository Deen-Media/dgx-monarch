<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { submissionRefused } from '../submissionRefusal';
  import {
    CHOOSE_AGAIN,
    checkLibraryFile,
    checkLibraryRequest,
    libraryText,
    parseLibrary,
    staleChoice,
  } from '../libraryImport';
  import { requireLibraryReceipt } from '../libraryImport';
  import type { StudioClient } from '../api';
  import { exportText } from '../files';
  import { readExactJSON, readLibraryJSON, showExactJSON, writeBody } from '../exactJson';
  import {
    restoreSession,
    settleAttempt,
    validLibrary,
    type LibraryPlan as Plan,
  } from '../sessionRecovery';
  import RecoveryNotice from './RecoveryNotice.svelte';
  let {
    client,
    projectId = '',
    onrefresh,
  }: { client: StudioClient; projectId?: string; onrefresh: () => Promise<void> } = $props();
  // Immutable after reading. A snapshot would lose the original float literals.
  let document = $state.raw<unknown>(null),
    name = $state(''),
    mode = $state('merge'),
    plan = $state<Plan | null>(null);
  let choices = $state<Record<string, { action: string; revision: number }>>({}),
    confirmed = $state(false),
    busy = $state(false),
    reading = $state(false),
    error = $state(''),
    notice = $state('');
  let key = '';
  let sourceGeneration = 0;
  let uncertain = $state(false),
    recoveryBlocked = $state(false);
  const storage = 'dgxm.studio.library.pending.v1';
  /** Bring back an import whose outcome this tab never saw, with every digit of its plan. */
  function restorePending() {
    const restored = restoreSession(storage, validLibrary, readExactJSON);
    recoveryBlocked = restored.blocked;
    if (restored.warning) error = restored.warning;
    if (restored.value) {
      ({ plan, key, name } = restored.value);
      uncertain = true;
    }
  }
  onMount(restorePending);
  let departed = false;
  onDestroy(() => {
    departed = true;
    sourceGeneration++;
  });
  /** Read the chosen file, then clear the choice, so choosing the same file again reads it again. */
  async function choose(input: { files: ArrayLike<File> | null; value: string }) {
    try {
      await read(input.files?.[0]);
    } finally {
      input.value = '';
    }
  }
  async function read(file?: File) {
    if (recoveryBlocked || !file || uncertain) return;
    const ticket = ++sourceGeneration;
    reading = true;
    // A new choice replaces the earlier library whatever becomes of it: a file that cannot be
    // read leaves nothing reviewed and nothing to import.
    document = null;
    name = '';
    plan = null;
    choices = {};
    confirmed = false;
    error = '';
    // The receipt line of an earlier import would read as the outcome of this one.
    notice = '';
    try {
      checkLibraryFile(file.size);
      const incoming = parseLibrary(await file.text());
      if (ticket !== sourceGeneration) return;
      document = incoming;
      name = file.name;
    } catch (cause) {
      if (ticket === sourceGeneration) error = String(cause);
    } finally {
      if (ticket === sourceGeneration) reading = false;
    }
  }
  async function review() {
    if (recoveryBlocked || uncertain || busy || reading || !document) return;
    const ticket = sourceGeneration;
    busy = true;
    error = '';
    notice = '';
    // Keep unresolved choices editable if the request is too large to send.
    if (plan?.ready) plan = null;
    confirmed = false;
    const ask = () => {
      const body = { library: document, mode, choices: $state.snapshot(choices) };
      checkLibraryRequest(body);
      plan = null;
      // Read exactly, as the library was: the plan shows each record with every digit.
      return client.request<Plan>('/library/import/preview', body, 'POST', readExactJSON);
    };
    try {
      let reviewed: Plan;
      try {
        reviewed = await ask();
      } catch (cause) {
        if (ticket !== sourceGeneration || !staleChoice(cause) || !Object.keys(choices).length)
          throw cause;
        // A choice names the revision it was made for and is refused from then on. A review
        // without the choices shows the records as they are now and offers each choice anew.
        choices = {};
        reviewed = await ask();
        if (ticket === sourceGeneration && reviewed.conflicts.length) notice = CHOOSE_AGAIN;
      }
      if (ticket !== sourceGeneration) return;
      key = crypto.randomUUID();
      confirmed = false;
      plan = reviewed;
    } catch (cause) {
      if (ticket === sourceGeneration) error = String(cause);
    } finally {
      busy = false;
    }
  }
  /** Keep the choice for one conflict. The blank option takes it back: an empty choice is refused. */
  function resolve(conflict: Plan['conflicts'][number], action: string) {
    const next = { ...choices };
    if (action) next[conflict.key] = { action, revision: conflict.revision };
    else delete next[conflict.key];
    choices = next;
    confirmed = false;
  }
  /** How many older entries of earlier imports leave the library to make room for this one. */
  function leaving(reviewed: Plan) {
    return Object.values(reviewed.dropped ?? {}).reduce((sum, count) => sum + count, 0);
  }
  async function apply() {
    if (departed || recoveryBlocked || busy || reading || !plan || !confirmed || !plan.ready)
      return;
    const body = {
      preview_id: plan.id,
      digest: plan.digest,
      confirmed: true,
      idempotency_key: key,
    };
    try {
      checkLibraryRequest(body);
    } catch (cause) {
      error = String(cause);
      return;
    }
    busy = true;
    error = '';
    try {
      sessionStorage.setItem(storage, writeBody({ plan: $state.snapshot(plan), key, name }));
    } catch {
      busy = false;
      error = 'The import was not sent because its retry identity could not be saved locally.';
      return;
    }
    uncertain = true;
    try {
      const result = await client.request<{ imported: number; repair_list: unknown[] }>(
        '/library/import',
        body,
      );
      if (departed) return;
      requireLibraryReceipt(result);
      notice = `${result.imported} records imported; ${result.repair_list.length} unresolved source references. No jobs were dispatched.`;
      uncertain = false;
      plan = null;
      confirmed = false;
      document = null;
      name = '';
      const warning = settleAttempt(storage, key, () => sessionStorage);
      if (warning) error = 'The companion returned an import receipt. ' + warning;
      try {
        await onrefresh();
      } catch (cause) {
        if (!departed) error = `Library refresh failed. ${String(cause)} ${error}`.trim();
      }
    } catch (cause) {
      if (departed) return;
      if (submissionRefused(cause, 'library')) {
        uncertain = false;
        // The refused plan can never be imported, so it goes, and Import with it. When a record
        // changed, the choices go too: the next review offers them for the records as they are.
        plan = null;
        if (staleChoice(cause)) choices = {};
        confirmed = false;
      }
      error = `${String(cause)} ${uncertain ? 'Retry uses the same import identity.' : 'Review the import again before retrying.'}`;
      if (!uncertain) {
        const warning = settleAttempt(storage, key, () => sessionStorage);
        if (warning) error += ' ' + warning;
      }
    } finally {
      busy = false;
    }
  }
  async function download(scoped: boolean) {
    // An import whose outcome is unknown keeps its line, which says how to settle it.
    if (!uncertain) error = '';
    try {
      const query = scoped && projectId ? `?project_id=${encodeURIComponent(projectId)}` : '';
      const library = await client.request(
        `/library/export${query}`,
        undefined,
        'GET',
        readLibraryJSON,
      );
      if (departed) return;
      exportText(libraryText(library), scoped ? 'monarch-project.json' : 'monarch-library.json');
    } catch (cause) {
      error = String(cause);
    }
  }
</script>

<section class="surface" aria-label="Library import and export">
  <h2>Portable library</h2>
  {#if recoveryBlocked}<RecoveryNotice
      storageKey={storage}
      check="Inspect the project library and import receipts"
      onclear={() => (recoveryBlocked = false)}
    />{/if}
  <div class="workflow-actions">
    <button onclick={() => void download(false)}>Export complete library</button>
    <button disabled={!projectId} onclick={() => void download(true)}>Export active project</button>
    <label class="button import-label"
      >Import library<input
        type="file"
        accept=".json,application/json"
        disabled={recoveryBlocked || uncertain || busy || reading}
        onchange={(event) => void choose(event.currentTarget)}
      /></label
    >
  </div>
  <p class="muted">
    Exports include record data and source references. Imported references do not copy media or
    dispatch jobs.
  </p>
  {#if document}
    <p>{name}</p>
    <label
      >Import identities<select
        bind:value={mode}
        disabled={recoveryBlocked || uncertain || busy || reading}
        onchange={() => {
          plan = null;
          choices = {};
        }}
        ><option value="merge">Preserve IDs and review conflicts</option><option value="copy"
          >Create copies with remapped project IDs</option
        ></select
      ></label
    >
    <button disabled={recoveryBlocked || busy || uncertain || reading} onclick={review}
      >Review library import</button
    >
  {/if}
  {#if plan}
    <p>
      {plan.changes.length} records reviewed · {plan.conflicts.length} unresolved conflicts · {plan
        .repair_list.length} source repairs
    </p>
    {#if leaving(plan)}<p class="warning" role="note">
        Studio keeps 2,000 source references that need repair and 2,000 entries of fields it does
        not know, up to 16 MiB of each. This import takes the place of the {leaving(plan)} oldest. Saved
        records and outputs stay.
      </p>{/if}
    {#each plan.conflicts as conflict}
      <div class="surface">
        <h3>{conflict.kind} · {conflict.id}</h3>
        <label
          >Resolve {conflict.key}<select
            value={choices[conflict.key]?.action ?? ''}
            disabled={recoveryBlocked || busy || uncertain || reading}
            onchange={(event) => resolve(conflict, event.currentTarget.value)}
            ><option value="">Choose a resolution</option><option value="skip">Keep existing</option
            ><option value="replace">Replace reviewed revision {conflict.revision}</option></select
          ></label
        >
        <details>
          <summary>Compare record data</summary>
          <pre>{showExactJSON({ current: conflict.current, incoming: conflict.incoming })}</pre>
        </details>
      </div>
    {/each}
    {#if plan.conflicts.length}<button
        disabled={recoveryBlocked || uncertain || busy || reading}
        onclick={review}>Review conflict resolutions</button
      >{/if}
    {#if plan.repair_list.length}<details open>
        <summary>Source references requiring repair</summary>
        <pre>{showExactJSON(plan.repair_list)}</pre>
      </details>{/if}
    <label class="check-line"
      ><input type="checkbox" bind:checked={confirmed} disabled={!plan.ready} />I reviewed all
      changes and unresolved source references.</label
    >
    <button
      class="primary"
      disabled={recoveryBlocked || busy || reading || !confirmed || !plan.ready}
      onclick={apply}>Import reviewed library</button
    >
  {/if}
  {#if error}<p role="alert">{error}</p>{/if}{#if notice}<p role="status">{notice}</p>{/if}
</section>
