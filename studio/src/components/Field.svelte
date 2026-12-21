<script lang="ts">
  import { tick } from 'svelte';
  import { fieldLabel, bindingType, bindingOptions, bindingError, fieldChoices } from '../model';
  import { showExactJSON } from '../exactJson';
  import type { Binding } from '../model';
  import { numberBoxBlocker, numberBoxNote, numberField } from '../numberField';
  import type { InputMeta } from '../frameCounts';
  import type { FieldPresentation } from '../fieldPresentation';
  import { growText } from '../textGrowth';
  let {
    binding,
    value,
    note = '',
    locked = '',
    meta,
    onchange,
    onunsettled,
    presentation,
    compact = false,
  }: {
    binding: Binding;
    value: unknown;
    /** Text the field shows in place of its value while the draft does not use it, or ''. */
    locked?: string;
    /** A line about how the draft uses this value, such as a seed chosen at review. */
    note?: string;
    /** The input's node, unit and relation to other inputs, such as a clip frame count. */
    meta?: InputMeta;
    onchange: (value: unknown) => void;
    /** Told while a numeric box shows uncommitted text, and null once it matches the draft. */
    onunsettled?: (reason: string | null) => void;
    /** The field's name and prompt role; without one the field shows its input name. */
    presentation?: FieldPresentation;
    /** The Inputs tab: no raw type such as STRING, and an empty negative prompt folded away. */
    compact?: boolean;
  } = $props();
  let type = $derived(bindingType(binding));
  let isInt = $derived(type === 'INT' || type === 'INTEGER');
  let options = $derived(bindingOptions(binding));
  let error = $derived(bindingError(binding, value));
  let shown = $state<string | null>(null);
  let leftText = $state<string | null>(null);
  let lastValue = $state<unknown>(undefined);
  $effect(() => {
    if (!Object.is(value, lastValue)) {
      lastValue = value;
      leftText = null;
    }
  });
  function commitNumber(next: number | null) {
    leftText = null;
    onchange(next);
  }
  function fieldShown(text: string | null, left: boolean) {
    if (left) leftText = shown;
    else if (text !== null) leftText = null;
    shown = text;
    onunsettled?.(text === null ? null : numberBoxBlocker(label, text, value, isInt));
  }
  // A value the list no longer offers, such as a model file that is gone, selects the placeholder:
  // a select whose value matches no option shows a blank box. The placeholder's own value is one
  // no option carries, so an empty-text option is never doubled.
  const choices = $derived(fieldChoices(options));
  const offered = $derived(choices.rows.find((row) => row.option === value));
  function choose(key: string) {
    const row = choices.rows.find((item) => item.key === key);
    if (row) onchange(row.option);
  }
  let fieldId = $derived(`field-${binding.id}`);
  let label = $derived(presentation?.label ?? fieldLabel(binding));
  let boxError = $derived(numberBoxBlocker(label, shown, value, isInt));
  let boxNote = $derived(numberBoxNote(label, leftText, value));
  let shownError = $derived(boxError || error);
  let tag = $derived(
    [compact ? '' : type.toLowerCase(), meta?.unit ?? ''].filter(Boolean).join(' · '),
  );
  // The main prompt starts taller and grows with its text; an empty negative prompt waits behind
  // a small button on Inputs until it is wanted.
  let prompt = $derived(presentation?.role === 'prompt');
  let unfolded = $state(false);
  let folded = $derived(
    compact && presentation?.role === 'negative' && !unfolded && !shownError && (value ?? '') === '',
  );
  let area = $state<HTMLTextAreaElement>();
  async function unfold() {
    unfolded = true;
    await tick();
    area?.focus();
  }
</script>

<div class="field" class:field-invalid={!!shownError}>
  {#if folded}<button
      type="button"
      class="field-opener"
      aria-expanded="false"
      aria-controls={fieldId}
      onclick={unfold}>Add {label.toLowerCase()}</button
    >{/if}
  {#if !folded}<label
      for={fieldId}
      title={presentation && presentation.source !== label ? presentation.source : undefined}
      >{label}
      {#if meta?.context}<span class="field-context">{meta.context}</span>{/if}{#if tag}<span
          class="field-type">{tag}</span
        >{/if}</label
    >{/if}
  {#if locked}
    <input id={fieldId} value={locked} disabled />
  {:else if binding.resolved === false}
    <div class="unresolved-field">{binding.reason ?? 'Unresolved binding'}</div>
  {:else if options.length}
    <select
      id={fieldId}
      value={offered?.key ?? choices.placeholder}
      onchange={(e) => {
        const select = e.currentTarget;
        // With no selected row, value is also the empty string.
        if (select.selectedIndex < 0) select.value = offered?.key ?? choices.placeholder;
        else choose(select.value);
      }}
      aria-invalid={!!error}
    >
      {#if !offered}<option value={choices.placeholder} disabled>Choose an available value</option
        >{/if}
      {#each choices.rows as row}<option value={row.key}>{row.label}</option>{/each}
    </select>
  {:else if ['INT', 'INTEGER', 'FLOAT', 'NUMBER'].includes(type)}
    <input
      id={fieldId}
      type="number"
      min={binding.schema?.min ?? binding.min}
      max={binding.schema?.max ?? binding.max}
      step={binding.schema?.step ?? binding.step ?? (isInt ? 1 : 'any')}
      use:numberField={{
        value,
        commit: commitNumber,
        nullable: true,
        integer: isInt ? 'exact' : false,
        unsettled: fieldShown,
      }}
      aria-invalid={!!shownError}
    />
  {:else if ['BOOLEAN', 'BOOL'].includes(type)}
    <input
      id={fieldId}
      type="checkbox"
      checked={Boolean(value)}
      onchange={(e) => onchange(e.currentTarget.checked)}
      aria-invalid={!!error}
    />
  {:else if ['STRING', 'TEXT'].includes(type)}
    <textarea
      id={fieldId}
      bind:this={area}
      hidden={folded}
      class:prompt-text={prompt}
      rows={prompt ? 7 : /prompt|text|positive|negative/i.test(fieldLabel(binding)) ? 4 : 2}
      value={String(value ?? '')}
      oninput={(e) => onchange(e.currentTarget.value)}
      use:growText={{ value, grow: prompt }}
      spellcheck={true}
      aria-invalid={!!error}></textarea>
  {:else}
    <input
      id={fieldId}
      value={typeof value === 'object' ? showExactJSON(value) : String(value ?? '')}
      readonly
      aria-invalid={!!error}
    />
    <small>This input requires a supported typed adapter or connected workflow node.</small>
  {/if}
  {#if note}<small class="field-note">{note}</small>{/if}
  {#if meta?.note}<small class="field-note">{meta.note}</small>{/if}
  {#if binding.description && !folded}<small>{binding.description}</small>{/if}
  {#if boxNote}<small class="warning" role="status">{boxNote}</small>{/if}
  {#if shownError}<small class="error" role="status">{shownError}</small>{/if}
</div>
