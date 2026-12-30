<script lang="ts">
  import type { StudioClient } from '../api';
  import type { Artifact, Job, OperationCapability } from '../contracts';
  import { formatTime } from '../model';
  import { recordedSeeds, seedText } from '../recordedSettings';
  import { consentAction, jobFailure } from '../jobFailure';
  import { jobWarnings, warningText } from '../nodeFaults';
  import { queueRowId } from '../queueFocus';
  import FailureDetails from './FailureDetails.svelte';
  import JobProvenance from './JobProvenance.svelte';
  import NodeFaultList from './NodeFaultList.svelte';
  import Thumbnail from './Thumbnail.svelte';
  let {
    client,
    job,
    output = null,
    open = false,
    busy,
    operations = [],
    ontoggle,
    jobAction,
    onconsent,
  }: {
    client: StudioClient;
    job: Job;
    /** The job's newest final output in the snapshot, or null; the row shows its thumbnail. */
    output?: Artifact | null;
    open?: boolean;
    busy: boolean;
    /** The companion's operation capabilities; consent.apply decides the consent control. */
    operations?: OperationCapability[];
    ontoggle: (open: boolean) => void;
    jobAction: (job: Job, action: 'cancel' | 'retry') => Promise<void>;
    onconsent?: (job: Job) => void;
  } = $props();
  const seeds = $derived(seedText(recordedSeeds(job)));
  // Only a failed or unresolved job's error explains its outcome.
  const failure = $derived(
    job.state === 'failed' || job.state === 'unknown' ? jobFailure(job.error) : null,
  );
  const warnings = $derived(jobWarnings(job));
  const consent = $derived(consentAction(failure, operations));
  // The companion refuses a retry of a job another ComfyUI client queued, so the row offers none.
  const retryable = $derived(['failed', 'cancelled', 'lost'].includes(job.state) && !job.external);
  // A queue deletion never says whether it removed anything, so the row waits on the driver.
  const deletionPending = $derived(
    job.state === 'unknown' && job.cancellation?.receipt?.deletion_requested === true,
  );
</script>

<details
  class="record job-row"
  id={queueRowId(job.id)}
  {open}
  ontoggle={(e) => ontoggle(e.currentTarget.open)}
>
  <summary
    >{#if output}<span class="job-thumb"><Thumbnail artifact={output} {client} /></span>{/if}<span
      class="status-label"
      class:running={job.state === 'running'}>{job.state ?? 'unknown'}</span
    ><strong>{job.submission?.requested?.operation ?? 'workflow'}</strong><span class="mono"
      >{job.id}</span
    >{#if seeds}<span class="mono">{seeds}</span>{/if}<span class="job-time"
      >{formatTime(job.created_at)}</span
    >{#if failure?.summary}<small class="job-reason">{failure.summary}</small
      >{/if}{#if warnings.length}<small class="job-reason job-warning"
        >{warningText(warnings)}</small
      >{/if}</summary
  >
  <div class="job-details">
    <div class="workflow-actions">
      <button
        disabled={busy || !['queued', 'running'].includes(job.state)}
        onclick={() => void jobAction(job, 'cancel')}>Request cancel</button
      ><button disabled={busy || !retryable} onclick={() => void jobAction(job, 'retry')}
        >Retry as new job</button
      >
    </div>
    <p class="muted">
      Cancellation is requested first; the backend confirms the final outcome. Retry creates a
      linked job.
    </p>
    {#if job.external}<p class="muted">
        Another ComfyUI client queued this job, so Studio cannot retry it. Reuse and review its
        workflow to run it again.
      </p>{/if}
    {#if deletionPending}<p class="muted">
        Studio asked this ComfyUI to delete the queued prompt. It has no route that confirms a
        cancel, so the job reads unknown until the driver shows the prompt gone, and then lost.
      </p>{:else if job.state === 'lost'}<p class="muted">
        The driver holds this prompt in neither its queue nor its history, so Studio cannot tell
        whether it ran before it went.{job.external ? '' : ' Retry runs it again as a new job.'}
      </p>{/if}
    {#if failure}<FailureDetails
        {failure}
        {consent}
        onconsent={onconsent ? () => onconsent(job) : undefined}
      />{/if}
    {#each warnings as warning}<p class="warning">{warning.message}</p>
      <NodeFaultList faults={warning.faults} />{/each}
    {#if job.progress?.max}<progress max={job.progress.max} value={job.progress.value ?? 0}
      ></progress><span
        >{job.progress.value ?? 0} / {job.progress.max} · node {job.progress.node ??
          'unknown'}</span
      >{:else if job.state === 'running'}<p>Running · completion percentage unavailable</p>{/if}
    {#if open}<JobProvenance {client} summary={job} />{/if}
  </div>
</details>
