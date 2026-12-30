<script lang="ts">
  import { waivesAccuracy, type PendingCard } from '../jobFailure';
  // Everything the ComfyUI panel's card says about the request, in the panel's order. A consent
  // must never read milder here than there.
  let { card }: { card: PendingCard } = $props();
  const text = (name: string) => {
    const value = card[name];
    return typeof value === 'string' ? value : '';
  };
  const subject = $derived([text('artifact'), text('numbers')].filter(Boolean).join(' · '));
  const asked = $derived(typeof card.occurrences === 'number' ? card.occurrences : 0);
</script>

<section class="consent-card" aria-label="Pending consent request">
  {#if waivesAccuracy(card)}<p class="warning">⚠ accuracy waiver</p>{/if}
  <h4>{text('title') || text('kind') || 'Pending consent request'}</h4>
  {#if subject}<p class="muted">{subject}</p>{/if}
  {#if text('detail')}<p>{text('detail')}</p>{/if}
  {#if text('risk')}<p>{text('risk')}</p>{/if}
  {#if text('evidence')}<p>{text('evidence')}</p>{/if}
  {#if text('measured')}<p class="warning">Measured: {text('measured')}</p>{/if}
  {#if text('runs') === 'recycle'}<p class="warning">
      Accepting this resets the attached mesh at once: every model loaded on it goes, not only the
      one in the way. Then queue the render again.
    </p>{:else if text('runs')}<p class="warning">
      Accepting this runs the driver's action “{text('runs')}” at once.
    </p>{/if}
  {#if text('accept_label')}<p class="muted">
      The ComfyUI panel's button for it is “{text('accept_label')}”.
    </p>{/if}
  {#if asked > 1}<p class="muted">Asked {asked} times.</p>{/if}
  <dl class="failure-facts">
    <dt>Key</dt>
    <dd class="mono">{card.key}</dd>
    <dt>Id</dt>
    <dd class="mono">{card.id}</dd>
  </dl>
</section>
