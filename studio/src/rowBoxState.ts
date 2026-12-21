/**
 * Pure row-keyed state transitions for repeated numeric inputs (LoRA strengths,
 * host GPU counts). Keying rows by stable identity prevents blur notes and
 * focused pending text from migrating onto an unrelated row after removal,
 * reordering, or external list replacement.
 */

export interface RowKeyState {
  next: number;
  keys: string[];
  identities: string[];
}

export function createRowKeyState(): RowKeyState {
  return { next: 0, keys: [], identities: [] };
}

export function rowKeyAt(state: RowKeyState, index: number): string {
  if (index < state.keys.length) return state.keys[index];
  const base = Math.max(state.next, state.keys.length);
  return `r${base + (index - state.keys.length)}`;
}

export function appendRowKey(state: RowKeyState, identity: string): RowKeyState {
  const base = Math.max(state.next, state.keys.length);
  return {
    next: base + 1,
    keys: [...state.keys, `r${base}`],
    identities: [...state.identities, identity],
  };
}

export function replaceRowIdentity(
  state: RowKeyState,
  index: number,
  identity: string,
): RowKeyState {
  if (index < 0 || index >= state.keys.length) return state;
  const identities = [...state.identities];
  identities[index] = identity;
  return { ...state, identities };
}

export function syncRowKeys(
  state: RowKeyState,
  identities: string[],
): { state: RowKeyState; dropped: string[] } {
  const nextKeys = [...state.keys];
  let next = Math.max(state.next, nextKeys.length);
  const dropped: string[] = [];

  while (nextKeys.length > identities.length) {
    const key = nextKeys.pop();
    if (key !== undefined) dropped.push(key);
  }
  while (nextKeys.length < identities.length) {
    nextKeys.push(`r${next++}`);
  }
  // If an external update (such as Undo or draft switch) replaced a slot with a
  // different item, mint a fresh key so stale notes never attach to the new item.
  for (let i = 0; i < identities.length; i++) {
    const prevId = state.identities[i];
    if (prevId !== undefined && prevId !== identities[i]) {
      dropped.push(nextKeys[i]);
      nextKeys[i] = `r${next++}`;
    }
  }
  return { state: { next, keys: nextKeys, identities: [...identities] }, dropped };
}

export function removeRowKey(
  state: RowKeyState,
  index: number,
  nextIdentities: string[],
): { state: RowKeyState; removed: string } {
  const keys = [...state.keys];
  let next = Math.max(state.next, keys.length);
  while (keys.length <= index) keys.push(`r${next++}`);
  const [removed] = keys.splice(index, 1);
  while (keys.length < nextIdentities.length) keys.push(`r${next++}`);
  while (keys.length > nextIdentities.length) keys.pop();
  return {
    state: { next, keys, identities: [...nextIdentities] },
    removed,
  };
}

export function moveRowKey(
  state: RowKeyState,
  index: number,
  offset: number,
  nextIdentities: string[],
): RowKeyState {
  const keys = [...state.keys];
  let next = Math.max(state.next, keys.length);
  const needed = Math.max(index + 1, index + offset + 1, nextIdentities.length);
  while (keys.length < needed) keys.push(`r${next++}`);
  const [moved] = keys.splice(index, 1);
  keys.splice(index + offset, 0, moved);
  return { next, keys: keys.slice(0, nextIdentities.length), identities: [...nextIdentities] };
}

export function dropKeysFromMap(
  record: Record<string, string>,
  prefixes: Iterable<string>,
): { next: Record<string, string>; removed: string[] } {
  const removed: string[] = [];
  let changed = false;
  const next: Record<string, string> = {};
  const list = [...prefixes];
  for (const [key, value] of Object.entries(record)) {
    if (list.some((prefix) => key === prefix || key.startsWith(`${prefix}:`))) {
      removed.push(key);
      changed = true;
    } else {
      next[key] = value;
    }
  }
  return { next: changed ? next : record, removed };
}
