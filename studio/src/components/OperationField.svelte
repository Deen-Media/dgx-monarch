<script lang="ts">
  import { onDestroy } from 'svelte';
  import Field from './Field.svelte';
  import type { OperationParameter } from '../contracts';
  import { numberBoxBlocker, numberBoxNote, numberField } from '../numberField';
  import {
    appendRowKey,
    createRowKeyState,
    dropKeysFromMap,
    removeRowKey,
    replaceRowIdentity,
    rowKeyAt,
    syncRowKeys,
  } from '../rowBoxState';
  interface Host {
    name: string;
    fabric_ip: string;
    gpus: number;
    ssh_user?: string;
    comfy_dir?: string;
  }
  let {
    field,
    value,
    onchange,
    onunsettled,
  }: {
    field: OperationParameter;
    value: unknown;
    onchange: (value: unknown) => void;
    onunsettled?: (key: string, reason: string | null) => void;
  } = $props();
  const hosts = $derived(Array.isArray(value) ? (value as Host[]) : []);
  let rows = $state(createRowKeyState());
  let gpuShown = $state<Record<string, string>>({});
  let gpuLeft = $state<Record<string, string>>({});
  const hostIdentity = (host: Host) =>
    `${host.name}\0${host.fabric_ip}\0${host.gpus}\0${host.ssh_user ?? ''}\0${host.comfy_dir ?? ''}`;
  const hostIdentities = (items: Host[]) => items.map(hostIdentity);
  function dropHostKeys(keys: string[]) {
    if (!keys.length) return;
    gpuShown = dropKeysFromMap(gpuShown, keys).next;
    gpuLeft = dropKeysFromMap(gpuLeft, keys).next;
    for (const key of keys) onunsettled?.(`${field.name}:${key}:gpus`, null);
  }
  $effect(() => {
    const synced = syncRowKeys(rows, hostIdentities(hosts));
    if (synced.dropped.length) dropHostKeys(synced.dropped);
    if (
      synced.state.keys.length !== rows.keys.length ||
      synced.state.keys.some((k, idx) => k !== rows.keys[idx]) ||
      synced.state.identities.some((id, idx) => id !== rows.identities[idx])
    ) {
      rows = synced.state;
    }
  });
  onDestroy(() => {
    for (const key of Object.keys(gpuShown)) onunsettled?.(`${field.name}:${key}:gpus`, null);
  });
  function updateHost(index: number, rowKey: string, key: keyof Host, next: string | number) {
    if (key === 'gpus' && rowKey in gpuLeft) {
      const rest = { ...gpuLeft };
      delete rest[rowKey];
      gpuLeft = rest;
    }
    const nextHosts = hosts.map((host, i) => (i === index ? { ...host, [key]: next } : host));
    const base = syncRowKeys(rows, hostIdentities(hosts)).state;
    rows = replaceRowIdentity(base, index, hostIdentity(nextHosts[index]));
    onchange(nextHosts);
  }
  function addHost() {
    const added: Host = { name: '', fabric_ip: '', gpus: 1 };
    const base = syncRowKeys(rows, hostIdentities(hosts)).state;
    rows = appendRowKey(base, hostIdentity(added));
    onchange([...hosts, added]);
  }
  function removeHost(index: number) {
    const nextHosts = hosts.filter((_, i) => i !== index);
    const removed = removeRowKey(rows, index, hostIdentities(nextHosts));
    rows = removed.state;
    dropHostKeys([removed.removed]);
    onchange(nextHosts);
  }
  function onGpuState(
    rowKey: string,
    index: number,
    stored: number,
    text: string | null,
    left: boolean,
  ) {
    if (left) {
      if (rowKey in gpuShown) gpuLeft = { ...gpuLeft, [rowKey]: gpuShown[rowKey] };
    } else if (text !== null && rowKey in gpuLeft) {
      const rest = { ...gpuLeft };
      delete rest[rowKey];
      gpuLeft = rest;
    }
    const label = `Host ${index + 1} GPUs`;
    if (text === null) {
      if (rowKey in gpuShown) {
        const rest = { ...gpuShown };
        delete rest[rowKey];
        gpuShown = rest;
      }
      onunsettled?.(`${field.name}:${rowKey}:gpus`, null);
    } else {
      if (gpuShown[rowKey] !== text) gpuShown = { ...gpuShown, [rowKey]: text };
      onunsettled?.(
        `${field.name}:${rowKey}:gpus`,
        numberBoxBlocker(label, text, stored, true, 1),
      );
    }
  }
</script>

{#if field.type === 'STRINGS'}<label
    >{field.name}<textarea
      rows="3"
      value={Array.isArray(value) ? value.join('\n') : ''}
      onchange={(event) =>
        onchange(
          event.currentTarget.value
            .split('\n')
            .map((item) => item.trim())
            .filter(Boolean),
        )}></textarea></label
  ><small>One value per line.</small>
{:else if field.type === 'HOSTS'}<fieldset>
    <legend>{field.name}</legend>{#each hosts as host, i (rowKeyAt(rows, i))}
      {@const rowKey = rowKeyAt(rows, i)}
      {@const gpuError = numberBoxBlocker(`Host ${i + 1} GPUs`, gpuShown[rowKey] ?? null, host.gpus, true, 1)}
      {@const gpuNote = numberBoxNote(`Host ${i + 1} GPUs`, gpuLeft[rowKey] ?? null, host.gpus)}
      <div class="host-row">
        <h4>Host {i + 1}</h4>
        <label
          >Name<input
            value={host.name}
            oninput={(event) => updateHost(i, rowKey, 'name', event.currentTarget.value)}
          /></label
        >
        <label
          >Fabric IP<input
            value={host.fabric_ip}
            oninput={(event) => updateHost(i, rowKey, 'fabric_ip', event.currentTarget.value)}
          /></label
        >
        <label
          >GPUs<input
            type="number"
            min="1"
            step="1"
            aria-invalid={!!gpuError}
            use:numberField={{
              value: host.gpus,
              commit: (gpus) => gpus !== null && updateHost(i, rowKey, 'gpus', gpus),
              integer: 'exact',
              min: 1,
              unsettled: (text, left) => onGpuState(rowKey, i, host.gpus, text, left),
            }}
          /></label
        >
        {#if gpuError}<small class="error" role="status">{gpuError}</small>{/if}
        {#if gpuNote}<small class="warning" role="status">{gpuNote}</small>{/if}
        <label
          >SSH user (optional)<input
            value={host.ssh_user ?? ''}
            oninput={(event) => updateHost(i, rowKey, 'ssh_user', event.currentTarget.value)}
          /></label
        >
        <label
          >Comfy directory (optional)<input
            value={host.comfy_dir ?? ''}
            oninput={(event) => updateHost(i, rowKey, 'comfy_dir', event.currentTarget.value)}
          /></label
        >
        <button onclick={() => removeHost(i)}>Remove host</button>
      </div>{/each}
    <button onclick={addHost}>Add host</button>
  </fieldset>
{:else}<Field
    binding={{
      id: `operation-${field.name}`,
      label: field.name,
      type: field.type === 'CHOICE' ? 'COMBO' : field.type,
      required: field.required,
      // The companion refuses an empty required operation parameter.
      validation: { nonEmpty: field.required },
      options: field.choices,
      min: field.min,
      max: field.max,
      default: field.default,
    }}
    {value}
    {onchange}
    onunsettled={(reason) => onunsettled?.(field.name, reason)}
  />{/if}

<style>
  fieldset {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    margin: 12px 0;
  }
  .host-row {
    display: grid;
    gap: 6px;
    padding-bottom: 16px;
  }
  h4 {
    margin: 3px 0;
  }
</style>
