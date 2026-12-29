<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { keepsReview, restoreSession, settleAttempt, validOperation } from '../sessionRecovery';
  import RecoveryNotice from './RecoveryNotice.svelte';
  import { ApiError, requireRecordIdentity, type StudioClient } from '../api';
  import type { Capabilities, OperationRecord, OperationRequest } from '../contracts';
  import { CONSENT_HELP, CONSENT_OPERATION, consentMatch, type PendingCard } from '../jobFailure';
  import OperationReceipt from './OperationReceipt.svelte';
  import PlanChanges from './PlanChanges.svelte';
  import OperationField from './OperationField.svelte';
  import { formatTime } from '../model';
  import { readExactJSON, showExactJSON, writeBody } from '../exactJson';
  let {
    client,
    capabilities,
    operations = [],
    request = null,
    onrefresh,
  }: {
    client: StudioClient;
    capabilities: Capabilities;
    operations?: OperationRecord[];
    /** The operation to open: a palette choice, or the consent a failed job asked for. */
    request?: OperationRequest | null;
    onrefresh: () => void;
  } = $props();
  let action = $state(''),
    parameters = $state<Record<string, unknown>>({}),
    preview = $state<OperationRecord | null>(null),
    error = $state(''),
    busy = $state(false),
    confirmed = $state(false);
  let options = $derived(capabilities.operations ?? []);
  let current = $derived(options.find((o) => o.id === action));
  let requestKey = '';
  /** Counts reviews and selections, so a plan that answers late for an earlier one is dropped. */
  let reviewTicket = 0;
  /** The selection the plan on screen was reviewed for. */
  let reviewedFor = $state('');
  let pending = $state(false),
    recoveryBlocked = $state(false);
  let appliedId = '';
  let openReceipt = $state('');
  /** The consent the failed job asked for, while the consent operation it opened stays chosen. */
  let consent = $state<OperationRequest['consent'] | null>(null);
  const match = $derived(
    consent && preview?.action === CONSENT_OPERATION
      ? consentMatch(preview, consent.consentId)
      : null,
  );
  function defaults(id: string) {
    return Object.fromEntries(
      (options.find((o) => o.id === id)?.parameters ?? []).map((field) => [
        field.name,
        field.default ?? '',
      ]),
    );
  }
  /** The operation and fields on screen, as text: what a review asks a plan for. */
  function selection() {
    // The exact writer: a restored field that holds a BigInt must not make this throw.
    return writeBody([action, parameters]);
  }
  function offered(id = action, values = parameters) {
    const option = options.find((item) => item.id === id);
    if (option?.available !== true) return false;
    const fields = option.parameters ?? [];
    return (
      fields.length === Object.keys(values).length &&
      fields.every((field) => Object.hasOwn(values, field.name))
    );
  }
  /** Whether the plan on screen was reviewed for the operation and fields on screen. */
  function planShown() {
    return (
      !!preview &&
      reviewedFor === selection() &&
      validOperation({ action, parameters, preview, requestKey, pending })
    );
  }
  /** Fill the key and id of the listed request that carries the job's consent id; review again. */
  function useCard(card: PendingCard) {
    // An apply in flight, or one whose outcome is unknown, is pending: its plan stays on
    // screen to reconcile.
    if (pending) return;
    parameters = { ...parameters, key: card.key, id: card.id };
    preview = null;
    confirmed = false;
  }
  const reviewStorageKey = 'dgxm.studio.operation-review.v1';
  function rememberReview() {
    try {
      sessionStorage.setItem(
        reviewStorageKey,
        writeBody({ action, parameters, preview, requestKey, pending, request: appliedId }),
      );
    } catch {
      throw new Error(
        'Operation was not sent because its retry identity could not be saved locally.',
      );
    }
  }
  /** The plan on screen as text, with every digit of its whole numbers. */
  function planText() {
    return showExactJSON(preview);
  }
  /** The companion's words as one sentence: most of its messages end with a full stop, some do not. */
  function sentence(words: string) {
    const text = String(words).trim();
    if (!text) return 'No error details were provided.';
    return /[.!?]["'”’\])}]*$/.test(text) ? text : `${text}.`;
  }
  let unsettled = $state<Record<string, string>>({});
  const unsettledReasons = $derived(Object.values(unsettled));
  function setUnsettled(key: string, reason: string | null) {
    if (reason) {
      if (unsettled[key] !== reason) unsettled = { ...unsettled, [key]: reason };
    } else if (key in unsettled) {
      const next = { ...unsettled };
      delete next[key];
      unsettled = next;
    }
  }
  /** Whether Apply is off: no plan for the selection on screen, no confirmation, or a request running. */
  function applyOff() {
    return (
      recoveryBlocked ||
      Object.keys(unsettled).length > 0 ||
      !offered() ||
      !preview ||
      !planShown() ||
      (preview.requires_confirmation && !confirmed) ||
      busy ||
      preview.available === false
    );
  }
  /** What the browser's storage said about the saved review: no operation's own message. */
  let storageWarning = '';
  /** Bring back the review this tab saved: its plan belongs to the selection it restores. */
  function restoreReview() {
    const restored = restoreSession(reviewStorageKey, validOperation, readExactJSON);
    recoveryBlocked = restored.blocked;
    if (restored.warning) error = storageWarning = restored.warning;
    const saved = restored.value;
    if (saved && keepsReview(saved, request, options)) {
      if (!offered(saved.action, saved.parameters)) {
        // Never discard an uncertain request or replace it with a new review.
        recoveryBlocked = saved.pending;
        return;
      }
      ({ action, parameters, preview, requestKey, pending } = saved);
      reviewedFor = selection();
      // A pending outcome comes back whatever was asked since: a newer request waits for it.
      appliedId = (saved.pending ? saved.request : request?.id) ?? '';
      // The request that made this review brings its consent context back with it.
      if (request && saved.request === request.id) consent = request.consent ?? null;
    }
  }
  onMount(restoreReview);
  // A replacement panel can already be reconciling this request or reviewing another.
  let departed = false;
  onDestroy(() => {
    departed = true;
    reviewTicket++;
  });
  /** Another operation from the list: its own fields, and nothing the last one left. */
  function pick() {
    preview = null;
    confirmed = false;
    unsettled = {};
    parameters = defaults(action);
    if (action !== CONSENT_OPERATION) consent = null;
    if (error !== storageWarning) error = '';
  }
  /**
   * Choose the requested operation and fill its fields, once per request. What the page said of
   * the pending operation this request waited for stays on show.
   */
  function open(next: OperationRequest, waited = false) {
    appliedId = next.id;
    held = false;
    // Choosing the open operation again from the palette keeps its fields and review.
    if (next.action === action && !next.consent) return;
    // A review still on its way was asked for the earlier selection: its plan is dropped when it
    // answers, and the new selection can be reviewed at once. An apply never runs here, since a
    // pending apply holds the request back.
    reviewTicket++;
    busy = false;
    unsettled = {};
    action = next.action;
    parameters = { ...defaults(next.action), ...next.parameters };
    preview = null;
    confirmed = false;
    consent = next.consent ?? null;
    if (error !== storageWarning && !waited) error = '';
  }
  /** Whether the latest request waits for a pending outcome. */
  let held = false;
  function takeRequest() {
    if (!request || request.id === appliedId) return;
    if (pending) held = true;
    else open(request, held);
  }
  $effect(takeRequest);
  async function review() {
    if (recoveryBlocked || pending || busy || Object.keys(unsettled).length > 0 || !offered())
      return;
    busy = true;
    error = '';
    preview = null;
    confirmed = false;
    const ticket = ++reviewTicket,
      asked = selection();
    try {
      // Read exactly: a plan that holds a prompt shows each seed with every digit.
      const body = { action, parameters };
      // No time limit: the companion does the hosts' share of a review inside this request.
      const plan = await client.request('/operations/preview', body, 'POST', readExactJSON, 0);
      if (ticket !== reviewTicket || asked !== selection() || !offered()) return;
      // These two operations can resolve a field during review. Show what was resolved
      // in the form before asking for confirmation, and save those same values.
      let resolved = parameters;
      const card = plan?.adapter_plan?.card;
      if (
        action === 'consent.apply' &&
        parameters.key === '' &&
        parameters.id === '' &&
        plan?.adapter_plan?.pending_count === 1 &&
        typeof card?.key === 'string' &&
        typeof card?.id === 'string'
      )
        resolved = { ...parameters, key: card.key, id: card.id };
      const receipt = plan?.parameters?.receipt;
      if (
        action === 'doctor.repair' &&
        typeof parameters.receipt === 'string' &&
        typeof receipt === 'string' &&
        receipt.startsWith('/')
      ) {
        // pathlib removes empty and dot components and expands a leading home directory.
        const path = parameters.receipt.split('/').filter((part) => part && part !== '.');
        const home = parameters.receipt.startsWith('~');
        const suffix = '/' + path.slice(home ? 1 : 0).join('/');
        if (
          home
            ? path.length === 1 || receipt.endsWith(suffix)
            : parameters.receipt.startsWith('/') && receipt === suffix
        )
          resolved = { ...parameters, receipt };
      }
      const key = crypto.randomUUID();
      if (
        !validOperation({ action, parameters: resolved, preview: plan, requestKey: key, pending })
      )
        throw new Error(
          'The operation review does not match these fields. Review the operation again.',
        );
      parameters = resolved;
      preview = plan;
      reviewedFor = selection();
      requestKey = key;
      rememberReview();
    } catch (e: any) {
      if (ticket === reviewTicket) error = e.message;
    } finally {
      if (ticket === reviewTicket) busy = false;
    }
  }
  async function apply() {
    if (departed || !preview || applyOff()) return;
    busy = true;
    error = '';
    const wasPending = pending;
    try {
      pending = true;
      rememberReview();
    } catch (cause) {
      pending = wasPending;
      busy = false;
      error = String(cause);
      return;
    }
    try {
      requireRecordIdentity(
        await client.request(`/operations/${encodeURIComponent(preview.id)}/apply`, {
          digest: preview.digest,
          // The checkbox state, so the companion's own confirmation gate decides.
          confirmed,
          idempotency_key: requestKey,
        }),
      );
      if (departed) return;
      pending = false;
      preview = null;
      confirmed = false;
      const warning = settleAttempt(reviewStorageKey, requestKey);
      if (warning) error = 'The companion returned an operation receipt. ' + warning;
      onrefresh();
    } catch (e: any) {
      if (departed) return;
      if (
        e instanceof ApiError &&
        [
          'stale_operation',
          'config_changed',
          'service_changed',
          'confirmation',
          'operation_unavailable',
        ].includes(e.code ?? '')
      ) {
        pending = false;
        preview = null;
        confirmed = false;
        error = `${sentence(e.message)} The operation was not accepted; review a new plan.`;
        const warning = settleAttempt(reviewStorageKey, requestKey);
        if (warning) error += ' ' + warning;
        return;
      }
      if (
        e instanceof ApiError &&
        e.status < 500 &&
        ['not_found', 'operation_consumed', 'operation_review', 'idempotency_conflict'].includes(
          e.code ?? '',
        )
      ) {
        // The companion will never accept this request, so keeping it would lock the panel: it
        // holds no such review, or the review or the request identity already belongs to another
        // operation, which the receipts show.
        pending = false;
        preview = null;
        confirmed = false;
        // A first attempt that is refused was not applied. A retry follows an attempt whose
        // outcome never arrived: that one may have run, and this answer cannot say.
        const known =
          e.code === 'not_found'
            ? 'This companion holds no record of the request, which is so after it starts on a new state folder: its receipts cannot show the earlier attempt, so check the host itself'
            : 'Check the receipts below and the host itself';
        error = wasPending
          ? `${sentence(e.message)} The retry was refused and cannot be sent again. Whether the earlier attempt was applied cannot be told from here. ${known}, then review a new plan.`
          : `${sentence(e.message)} This request was not applied and cannot be retried. Check the receipts below for what ran, then review a new plan.`;
        const warning = settleAttempt(reviewStorageKey, requestKey);
        if (warning) error += ' ' + warning;
        onrefresh();
        return;
      }
      error = `Operation result: ${sentence(e.message)} Inspect the receipts before retrying; the same request identity is retained.`;
      onrefresh();
    } finally {
      busy = false;
    }
  }
</script>

<section class="page-section">
  <div class="section-heading">
    <div>
      <span class="eyebrow">HOST MANAGEMENT</span>
      <h2>Operations & diagnostics</h2>
    </div>
    <span class="tag">Reviewed actions</span>
  </div>
  <p class="muted">
    Review the authoritative plan, guards and exact digest before applying a host operation. Driver
    and companion have separate lifecycles.
  </p>
  {#if recoveryBlocked}<RecoveryNotice
      storageKey={reviewStorageKey}
      check="Inspect durable operation receipts and actual host state"
      onclear={() => (recoveryBlocked = false)}
    />{/if}
  <div class="operation-grid">
    <div class="surface">
      <fieldset disabled={recoveryBlocked || busy || pending}>
        <label for="operation">Supported operation</label>
        <select id="operation" bind:value={action} onchange={pick}
          ><option value="">Choose an operation</option>{#each options as option}<option
              value={option.id}
              >{option.label ?? option.id}{option.available === false
                ? ' - unavailable'
                : ''}</option
            >{/each}</select
        >
        {#if consent && action === CONSENT_OPERATION}<div class="consent-context" role="note">
            <strong>Job <span class="mono">{consent.jobId}</span> asked for consent</strong>
            <p>{consent.humanReason}</p>
            <p>
              The ComfyUI panel's button for it is “{consent.panelAction}”. Model
              <span class="mono">{consent.unetName}</span>, kind
              <span class="mono">{consent.kind}</span>, consent id
              <span class="mono">{consent.consentId}</span>.
            </p>
            {#if current?.available === false}<p>
                Studio cannot grant it here. Grant it in the ComfyUI panel, or read
                <a href={CONSENT_HELP} target="_blank" rel="noopener noreferrer"
                  >how to grant a consent from Studio</a
                >.
              </p>{:else}<p class="muted">
                Leave key and id empty: with one pending request the review selects it, and with
                several it lists each one with its consent id. After the grant succeeds, retry the
                job from Queue.
              </p>{/if}
          </div>{/if}
        {#if current}
          <p class:warning={current.available === false}>
            {current.reason ??
              current.description ??
              'Availability and guards are checked during preview.'}
          </p>
          {#each current.parameters ?? [] as field}<OperationField
              {field}
              value={parameters[field.name]}
              onchange={(value) => {
                parameters = { ...parameters, [field.name]: value };
                preview = null;
              }}
              onunsettled={setUnsettled}
            />{/each}
          {#if !(current.parameters ?? []).length}<small
              >This action has no editable parameters.</small
            >{/if}
          {#if current.implementation === 'missing'}<p class="warning">
              Adapter not implemented in this draft.
            </p>{/if}
        {/if}
      </fieldset>
      <button
        class="primary"
        disabled={recoveryBlocked || pending || !offered() || busy || unsettledReasons.length > 0}
        onclick={review}>{busy ? 'Checking…' : 'Review operation'}</button
      >
      {#if unsettledReasons.length}<small class="warning" role="status">{unsettledReasons[0]}</small
        >{/if}
      {#if busy && !pending}<p role="status">
          Reviewing. Setup, Sol install and update reviews check the hosts first, which can take
          minutes. Stay on this page: Studio can apply only a plan that this page received.
        </p>{/if}
      {#if pending}<p role="status">
          Operation outcome is pending. Retry the retained plan to reconcile the same request before
          choosing another operation.
        </p>{/if}
      {#if error}<p class="error" role="alert">{error}</p>{/if}
    </div>
    <div class="surface">
      {#if preview}
        <h3>{preview.description ?? action}</h3>
        <span class="tag">{preview.available === false ? 'Unavailable' : 'Plan ready'}</span>
        {#if preview.reason}<p class="warning">{preview.reason}</p>{/if}
        {#if consent && match}{#if 'chosen' in match}<p class:warning={!match.same}>
              {match.same
                ? `This is the request job ${consent.jobId} asked for.`
                : `This pending request does not carry the consent id of job ${consent.jobId}. Check its card before you apply it.`}
            </p>{:else if match.listed.length === 1}{@const card = match.listed[0]}
            <p>
              The driver lists the request job {consent.jobId} asked for.
              <button disabled={pending} onclick={() => useCard(card)}>Use its key and id</button>
            </p>{:else if match.listed.length}<p class="warning">
              Several pending requests carry the consent id of job {consent.jobId}. Enter the key
              and id of the one to accept.
            </p>{:else}<p class="warning">
              No pending request carries the consent id of job {consent.jobId}. Retry the job to ask
              again.
            </p>{/if}{/if}
        <PlanChanges plan={preview} />
        <pre>{planText()}</pre>
        {#if preview.requires_confirmation}<label class="check-line"
            ><input type="checkbox" bind:checked={confirmed} /> I reviewed this exact plan and authorize
            its application.</label
          >{/if}
        <button class="primary" disabled={applyOff()} onclick={apply}
          >{pending ? 'Reconcile retained operation' : 'Apply reviewed plan'}</button
        >
      {:else}<div class="empty-state">
          <h3>Every action starts with a review.</h3>
          <p>The plan, consent requirements and refusal reasons appear here.</p>
        </div>{/if}
    </div>
  </div>
  <h3>Durable operation receipts</h3>
  <!-- The snapshot lists the operations newest first, so the result just asked for is on top. -->
  {#if operations.length}{#each operations as operation (operation.id)}<details
        class="record"
        open={openReceipt === operation.id}
        ontoggle={(event) => {
          if (event.currentTarget.open) openReceipt = operation.id;
          else if (openReceipt === operation.id) openReceipt = '';
        }}
      >
        <summary
          ><span>{operation.action ?? operation.id}</span><span class="tag"
            >{operation.state ?? operation.status ?? 'Recorded'}</span
          ><span>{formatTime(operation.updated_at ?? operation.created_at)}</span></summary
        >
        {#if openReceipt === operation.id}<OperationReceipt {client} {operation} />{/if}
      </details>{/each}{:else}<p class="muted">No operations recorded by this companion.</p>{/if}
</section>
