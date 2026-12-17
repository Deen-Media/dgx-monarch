// An inert value lets a browser that refuses removal but permits replacement
// discard a spent receipt. Never put a plan, request key or credential in it.
const SETTLED = 'dgxm.studio.settled.v1';
const CLEARED =
  'Browser storage refused removal. Studio replaced the saved request with an empty marker.';
const UNCLEARED =
  'Browser storage could not remove this request. Reloading may bring it back. Check the companion records before sending another request.';

// Three fixed slots and one per job action. Keep only the last spent key in
// each slot when the browser refuses cleanup. Never evict one to admit a send.
const spent = new Map<string, string>();
const QUEUE_LIMIT = 64;
const queue = (slot: string) => /^dgxm\.studio\.(cancel|retry)\./.test(slot);

function matches(slot: string, raw: string, key: string) {
  if (queue(slot)) return raw === key;
  const value = JSON.parse(raw);
  return (value?.requestKey ?? value?.key) === key;
}

/** An absent result means this slot now belongs to a different request. */
export function settleAttempt(
  slot: string,
  key: string,
  access = () => sessionStorage,
): string | undefined {
  try {
    const store = access();
    const raw = store.getItem(slot);
    let warning = '';
    if (raw !== null && raw !== SETTLED) {
      if (!matches(slot, raw, key)) return;
      try {
        store.removeItem(slot);
      } catch {
        if (store.getItem(slot) !== raw) return;
        store.setItem(slot, SETTLED);
        warning = CLEARED;
      }
    }
    spent.delete(slot);
    return warning;
  } catch {
    spent.set(slot, key);
    return UNCLEARED;
  }
}

/** A remount cannot revive a known terminal attempt. Retry cleanup on restored access. */
export function readAttempt(slot: string) {
  const raw = sessionStorage.getItem(slot);
  const key = spent.get(slot);
  if (key && raw !== null && raw !== SETTLED && matches(slot, raw, key)) {
    const warning = settleAttempt(slot, key);
    return { raw: null, warning };
  }
  spent.delete(slot);
  return { raw: raw === SETTLED ? null : raw };
}

/** Queue actions use separate storage slots for each job. */
export function savedJobAction(slot: string) {
  const { raw } = readAttempt(slot);
  if (!spent.has(slot) && spent.size >= QUEUE_LIMIT) {
    for (const saved of spent.keys()) {
      if (queue(saved)) readAttempt(saved);
    }
    if (spent.size >= QUEUE_LIMIT)
      throw new Error(
        'Browser storage still holds old requests. Restore storage access before another job action.',
      );
  }
  return raw;
}
