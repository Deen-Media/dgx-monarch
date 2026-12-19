import { readFile } from 'node:fs/promises';
import ts from 'typescript';
import { compileModule } from 'svelte/compiler';

async function submissionModule() {
  const source = await readFile(new URL('./submission.svelte.ts', import.meta.url), 'utf8');
  const plain = ts.transpile(source, {
    target: ts.ScriptTarget.ESNext,
    module: ts.ModuleKind.ESNext,
  });
  const compiled = compileModule(plain, { filename: 'submission.svelte.js', generate: 'client' }).js
    .code;
  const resolved = compiled.replace(/from ['"]([^'"]+)['"]/g, (_match, specifier) => {
    const url = specifier.startsWith('.')
      ? new URL(`${specifier}.ts`, import.meta.url).href
      : import.meta.resolve(specifier);
    return `from ${JSON.stringify(url)}`;
  });
  return await import(`data:text/javascript;base64,${Buffer.from(resolved).toString('base64')}`);
}
export const { Submission, SUBMITTED, CONFIRMATION_MS } = await submissionModule();

/** A fresh connection, tab store and reviewed draft for each submission. */
export function setup() {
  /** @type {Map<string, string>} */
  const store = new Map();
  globalThis.sessionStorage = {
    getItem: (key) => store.get(key) ?? null,
    setItem: (key, value) => {
      store.set(key, value);
    },
    removeItem: (key) => {
      store.delete(key);
    },
  };
  const connection = {
    error: '',
    refresh: async () => {},
    client: {
      /** @type {(path: string, body?: unknown) => Promise<unknown>} */
      request: async (_path, _body) => ({ id: 'job' }),
    },
  };
  const submission = new Submission(connection);
  submission.review({ id: 'preview' });
  return { submission, connection, store };
}
