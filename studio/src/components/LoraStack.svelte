<script lang="ts">
  import { onDestroy } from 'svelte';
  import type { Draft, Lora } from '../model';
  import type { Catalog, CatalogLora, ChangeDraft, GraphConnection } from '../contracts';
  import LoraInsertion from './LoraInsertion.svelte';
  import { numberBoxBlocker, numberBoxNote, numberField } from '../numberField';
  import {
    appendRowKey,
    createRowKeyState,
    dropKeysFromMap,
    moveRowKey,
    removeRowKey,
    rowKeyAt,
    syncRowKeys,
  } from '../rowBoxState';
  let {
    draft,
    catalog,
    catalogError = '',
    refreshCatalog,
    changeDraft,
    connections,
    onunsettled,
  }: {
    draft: Draft;
    catalog: Catalog;
    /** Why the last driver catalog read failed, or ''. */
    catalogError?: string;
    /** Read the driver's LoRA files again. */
    refreshCatalog?: () => Promise<void>;
    changeDraft: ChangeDraft;
    connections: GraphConnection[];
    onunsettled?: (key: string, reason: string | null) => void;
  } = $props();
  let shown = $state<Record<string, string>>({});
  let leftText = $state<Record<string, string>>({});
  let rows = $state(createRowKeyState());
  const loraIdentities = (stack: Lora[]) => stack.map((item) => `${item.id ?? ''}\0${item.name}`);
  function dropRowPrefixes(prefixes: string[]) {
    if (!prefixes.length) return;
    const droppedShown = dropKeysFromMap(shown, prefixes);
    shown = droppedShown.next;
    leftText = dropKeysFromMap(leftText, prefixes).next;
    for (const prefix of prefixes) {
      onunsettled?.(`lora:${prefix}:model`, null);
      onunsettled?.(`lora:${prefix}:clip`, null);
    }
  }
  $effect(() => {
    const synced = syncRowKeys(rows, loraIdentities(draft.lora_stack));
    if (synced.dropped.length) dropRowPrefixes(synced.dropped);
    if (
      synced.state.keys.length !== rows.keys.length ||
      synced.state.keys.some((k, idx) => k !== rows.keys[idx]) ||
      synced.state.identities.some((id, idx) => id !== rows.identities[idx])
    ) {
      rows = synced.state;
    }
    for (let idx = 0; idx < draft.lora_stack.length; idx++) {
      if (draft.lora_stack[idx].enabled === false) {
        const prefix = rowKeyAt(synced.state, idx);
        if (`${prefix}:model` in shown || `${prefix}:clip` in shown) dropRowPrefixes([prefix]);
      }
    }
  });
  onDestroy(() => {
    for (const key of Object.keys(shown)) onunsettled?.(`lora:${key}`, null);
  });
  function setBox(
    key: string,
    label: string,
    stored: unknown,
    text: string | null,
    left: boolean,
  ) {
    if (left) {
      if (key in shown) leftText = { ...leftText, [key]: shown[key] };
    } else if (text !== null && key in leftText) {
      const nextLeft = { ...leftText };
      delete nextLeft[key];
      leftText = nextLeft;
    }
    if (text === null) {
      if (key in shown) {
        const nextShown = { ...shown };
        delete nextShown[key];
        shown = nextShown;
      }
      onunsettled?.(`lora:${key}`, null);
    } else {
      if (shown[key] !== text) shown = { ...shown, [key]: text };
      onunsettled?.(`lora:${key}`, numberBoxBlocker(label, text, stored, false));
    }
  }
  function clearLeft(key: string) {
    if (key in leftText) {
      const next = { ...leftText };
      delete next[key];
      leftText = next;
    }
  }
  let loraQuery = $state(''),
    reading = $state(false);
  async function refresh() {
    reading = true;
    try {
      await refreshCatalog?.();
    } finally {
      reading = false;
    }
  }
  let matches = $derived(
    (catalog.loras ?? [])
      .filter((l) => !draft.lora_insertion || l.source_node === draft.lora_insertion.loader)
      .filter((l) => JSON.stringify(l).toLowerCase().includes(loraQuery.toLowerCase())),
  );
  let loras = $derived(matches.slice(0, 100));
  function loraSchema(item: { source_node?: string }, name: string) {
    return catalog.object_info?.[item.source_node ?? '']?.input?.required?.[name]?.[1] ?? {};
  }
  function addLora(item: CatalogLora) {
    const name = typeof item === 'string' ? item : (item.name ?? item.id);
    const added: Lora = {
      id: typeof item === 'string' ? item : (item.id ?? name),
      name,
      enabled: true,
      source_node: item.source_node,
      model_strength: loraSchema(item, 'strength_model').default ?? 1,
      ...(item.source_node === 'LoraLoader'
        ? { clip_strength: loraSchema(item, 'strength_clip').default ?? 1 }
        : {}),
    };
    const base = syncRowKeys(rows, loraIdentities(draft.lora_stack)).state;
    rows = appendRowKey(base, `${added.id ?? ''}\0${added.name}`);
    changeDraft({ lora_stack: [...draft.lora_stack, added] });
  }
  function updateLora(index: number, change: Partial<Lora>) {
    if (change.enabled === false) dropRowPrefixes([rowKeyAt(rows, index)]);
    changeDraft({
      lora_stack: draft.lora_stack.map((l, i) => (i === index ? { ...l, ...change } : l)),
    });
  }
  function removeLora(index: number) {
    const nextStack = draft.lora_stack.filter((_, i) => i !== index);
    const removed = removeRowKey(rows, index, loraIdentities(nextStack));
    rows = removed.state;
    dropRowPrefixes([removed.removed]);
    changeDraft({ lora_stack: nextStack });
  }
  function moveLora(index: number, offset: number) {
    const stack = [...draft.lora_stack];
    const [item] = stack.splice(index, 1);
    stack.splice(index + offset, 0, item);
    rows = moveRowKey(rows, index, offset, loraIdentities(stack));
    changeDraft({ lora_stack: stack });
  }
</script>

<h3>Studio stack override <span class="muted">{draft.lora_stack.length}</span></h3>
<p class="muted">
  With no Studio override, LoRA loaders and strengths already in the workflow remain active.
  Removing the last override restores those original workflow settings; it does not disable its
  LoRAs. Review All inputs and the effective submission to see inherited loaders.
</p>
<LoraInsertion {draft} {catalog} {connections} {changeDraft} />
{#each draft.lora_stack as lora, i (rowKeyAt(rows, i))}
  {@const rowId = rowKeyAt(rows, i)}
  {@const modelKey = `${rowId}:model`}
  {@const clipKey = `${rowId}:clip`}
  {@const modelError = numberBoxBlocker(`${lora.name} model strength`, shown[modelKey] ?? null, lora.model_strength, false)}
  {@const modelNote = numberBoxNote(`${lora.name} model strength`, leftText[modelKey] ?? null, lora.model_strength)}
  {@const clipError = lora.clip_strength !== undefined ? numberBoxBlocker(`${lora.name} text strength`, shown[clipKey] ?? null, lora.clip_strength, false) : ''}
  {@const clipNote = lora.clip_strength !== undefined ? numberBoxNote(`${lora.name} text strength`, leftText[clipKey] ?? null, lora.clip_strength) : ''}
  <div class="lora-card">
    <div class="stack-row">
      <label
        ><input
          type="checkbox"
          checked={lora.enabled !== false}
          onchange={(e) => updateLora(i, { enabled: e.currentTarget.checked })}
        />{lora.name}</label
      ><button
        onclick={() => removeLora(i)}
        aria-label={`Remove ${lora.name}`}>×</button
      >
    </div>
    <div class="input-row">
      <label
        >Model strength<input
          type="number"
          min={loraSchema(lora, 'strength_model').min}
          max={loraSchema(lora, 'strength_model').max}
          step={loraSchema(lora, 'strength_model').step ?? 'any'}
          aria-invalid={!!modelError}
          use:numberField={{
            value: lora.model_strength,
            commit: (value) => {
              if (value !== null) {
                clearLeft(modelKey);
                updateLora(i, { model_strength: value });
              }
            },
            unsettled: (text, left) =>
              setBox(modelKey, `${lora.name} model strength`, lora.model_strength, text, left),
          }}
        /></label
      >{#if lora.clip_strength !== undefined}<label
          >Text strength<input
            type="number"
            min={loraSchema(lora, 'strength_clip').min}
            max={loraSchema(lora, 'strength_clip').max}
            step={loraSchema(lora, 'strength_clip').step ?? 'any'}
            aria-invalid={!!clipError}
            use:numberField={{
              value: lora.clip_strength,
              commit: (value) => {
                if (value !== null) {
                  clearLeft(clipKey);
                  updateLora(i, { clip_strength: value });
                }
              },
              unsettled: (text, left) =>
                setBox(clipKey, `${lora.name} text strength`, lora.clip_strength, text, left),
            }}
          /></label
        >{/if}
    </div>
    {#if modelError}<small class="error" role="status">{modelError}</small>{/if}
    {#if modelNote}<small class="warning" role="status">{modelNote}</small>{/if}
    {#if clipError}<small class="error" role="status">{clipError}</small>{/if}
    {#if clipNote}<small class="warning" role="status">{clipNote}</small>{/if}
    <div class="workflow-actions">
      <button disabled={i === 0} onclick={() => moveLora(i, -1)}>Move up</button><button
        disabled={i === draft.lora_stack.length - 1}
        onclick={() => moveLora(i, 1)}>Move down</button
      >
    </div>
  </div>{/each}
<div class="stack-row">
  <label for="lora-search">Available LoRAs</label><button disabled={reading} onclick={refresh}
    >{reading ? 'Reading…' : 'Refresh list'}</button
  >
</div>
<input
  id="lora-search"
  type="search"
  placeholder="Search names and metadata…"
  bind:value={loraQuery}
/><small>Compatibility is verified by the backend; a filename is not evidence.</small>
{#if catalogError}<p class="warning" role="status">
    The driver catalog could not be read: {catalogError} Refresh the list once the driver is running.
  </p>{/if}
{#each loras as lora}<button class="catalog-item" onclick={() => addLora(lora)}
    ><span>{lora.name ?? lora.id}<small>{lora.source_node}</small></span><span>+</span></button
  >{/each}{#if matches.length > loras.length}<p class="muted">
    Showing {loras.length} of {matches.length} entries, one for each file and loader. Type in the box
    above to narrow the list.
  </p>{/if}{#if !loras.length && !catalogError}<p class="muted">
    No matching LoRAs reported by the driver.
  </p>{/if}
