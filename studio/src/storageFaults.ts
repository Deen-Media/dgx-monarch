// Change storage access between a successful send and its reply, then restore it.
export const denials = ['remove', 'writes', 'read', 'storage'] as const;
export function denyCleanup(mode: (typeof denials)[number]) {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage')!;
  const store = sessionStorage;
  const { getItem, setItem, removeItem } = store;
  function deny(): never {
    throw new DOMException('Fixture storage denied', 'SecurityError');
  }
  if (mode === 'storage')
    Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, get: deny });
  else if (mode === 'read') store.getItem = deny;
  else {
    store.removeItem = deny;
    if (mode === 'writes') store.setItem = deny;
  }
  return () => {
    Object.defineProperty(globalThis, 'sessionStorage', descriptor);
    Object.assign(store, { getItem, setItem, removeItem });
  };
}
