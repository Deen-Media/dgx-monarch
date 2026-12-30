<script lang="ts">
  import { onDestroy } from 'svelte';
  import {
    clipFrames,
    clipRate,
    clipSeconds,
    setDuration,
    snapFrames,
    type DurationGroup,
  } from '../frameCounts';
  import { nodeName } from '../workflowGraph';
  import { numberBoxBlocker, numberBoxNote, numberField } from '../numberField';
  let {
    group,
    values,
    onchange,
    onunsettled,
  }: {
    group: DurationGroup;
    values: Record<string, unknown>;
    /** Receives the draft values with every member set to the new frame count. */
    onchange: (values: Record<string, unknown>) => void;
    onunsettled?: (key: string, reason: string | null) => void;
  } = $props();
  const frames = $derived(clipFrames(group, values));
  // The control shows a count only while every member holds the same one.
  const shared = $derived(
    frames.length && frames.every((count) => count !== null && count === frames[0])
      ? (frames[0] as number)
      : null,
  );
  const rate = $derived(clipRate(group, values));
  const seconds = $derived(shared !== null && rate.fps ? clipSeconds(shared, rate.fps) : null);
  // While the members differ the boxes are blank, but the draft holds a count for each.
  const counts = $derived(
    frames.some((count) => count !== null)
      ? frames.map((count) => count ?? 'no count').join(' and ')
      : null,
  );
  const heldFrames = $derived(shared ?? counts);
  const heldSeconds = $derived(seconds ?? (counts && `${counts} frames`));
  const key = $derived(group.key);
  const names = $derived(
    group.members
      .map((member) => `the ${member.role} (node ${nodeName(member.node)})`)
      .join(' and '),
  );
  let framesShown = $state<string | null>(null);
  let framesLeft = $state<string | null>(null);
  let secondsShown = $state<string | null>(null);
  let secondsLeft = $state<string | null>(null);
  let lastKey = '';
  $effect(() => {
    if (lastKey && lastKey !== key) {
      onunsettled?.(`duration:${lastKey}:frames`, null);
      onunsettled?.(`duration:${lastKey}:seconds`, null);
      framesShown = null;
      framesLeft = null;
      secondsShown = null;
      secondsLeft = null;
    }
    lastKey = key;
  });
  $effect(() => {
    if (!rate.fps) {
      secondsShown = null;
      secondsLeft = null;
      onunsettled?.(`duration:${key}:seconds`, null);
    }
  });
  onDestroy(() => {
    onunsettled?.(`duration:${key}:frames`, null);
    onunsettled?.(`duration:${key}:seconds`, null);
  });
  const framesError = $derived(numberBoxBlocker('Frames', framesShown, heldFrames, true));
  const framesNote = $derived(numberBoxNote('Frames', framesLeft, heldFrames));
  const secondsError = $derived(
    rate.fps ? numberBoxBlocker('Seconds', secondsShown, heldSeconds, false, 0) : '',
  );
  const secondsNote = $derived(rate.fps ? numberBoxNote('Seconds', secondsLeft, heldSeconds) : '');
  function write(count: number) {
    framesLeft = null;
    secondsLeft = null;
    onchange(setDuration(group, snapFrames(group, count), values));
  }
  function onFramesState(text: string | null, left: boolean) {
    if (left) framesLeft = framesShown;
    else if (text !== null) framesLeft = null;
    framesShown = text;
    onunsettled?.(
      `duration:${key}:frames`,
      text === null ? null : numberBoxBlocker('Frames', text, heldFrames, true),
    );
  }
  function onSecondsState(text: string | null, left: boolean) {
    if (!rate.fps) {
      secondsShown = null;
      secondsLeft = null;
      onunsettled?.(`duration:${key}:seconds`, null);
      return;
    }
    if (left) secondsLeft = secondsShown;
    else if (text !== null) secondsLeft = null;
    secondsShown = text;
    onunsettled?.(
      `duration:${key}:seconds`,
      text === null ? null : numberBoxBlocker('Seconds', text, heldSeconds, false, 0),
    );
  }
</script>

<fieldset class="duration-field" aria-describedby={`duration-${key}-note`}>
  <legend
    >Duration <span class="field-type">{group.family} clip{group.clip ? ` ${group.clip}` : ''}</span
    ></legend
  >
  <div class="input-row">
    <label
      >Frames<input
        id={`duration-${key}-frames`}
        type="number"
        min={group.min}
        max={Number.isFinite(group.max) ? group.max : undefined}
        step={group.grid.step}
        aria-invalid={!!framesError}
        use:numberField={{
          value: shared,
          commit: (count) => count !== null && write(count),
          integer: 'exact',
          event: 'change',
          unsettled: onFramesState,
        }}
      /></label
    ><label
      >Seconds<input
        id={`duration-${key}-seconds`}
        type="number"
        min="0"
        step="0.01"
        disabled={!rate.fps}
        aria-invalid={!!secondsError}
        use:numberField={{
          value: seconds,
          commit: (value) => value !== null && rate.fps && write(value * rate.fps),
          nullable: !rate.fps,
          min: 0,
          event: 'change',
          unsettled: onSecondsState,
        }}
      /></label
    >
  </div>
  {#if framesError}<small class="error" role="status">{framesError}</small>{/if}
  {#if framesNote}<small class="warning" role="status">{framesNote}</small>{/if}
  {#if secondsError}<small class="error" role="status">{secondsError}</small>{/if}
  {#if secondsNote}<small class="warning" role="status">{secondsNote}</small>{/if}
  <small id={`duration-${key}-note`}
    >{shared !== null && seconds !== null
      ? `${shared} frames is ${seconds} s at ${rate.fps} fps.`
      : shared !== null
        ? `${shared} frames. ${rate.reason ?? ''}`
        : `The frame counts differ: ${frames.map((count) => count ?? 'none').join(' and ')}. Enter a duration to set them all.`}
    Duration writes {group.members.length > 1 ? 'one count to' : 'the count of'}
    {names}, rounded to the nearest count {group.family} renders exactly: {group.grid.base} plus a multiple
    of {group.grid.step}.</small
  >
</fieldset>

<style>
  .duration-field {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px 12px;
    margin: 0 0 21px;
  }
  legend {
    font-size: 12px;
    font-weight: 600;
    color: #c3c8d1;
    padding: 0 4px;
  }
  .input-row {
    margin: 6px 0 10px;
  }
</style>
