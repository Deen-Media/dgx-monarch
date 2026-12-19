import { snapshot } from 'svelte/internal/client';
import { readExactJSON, readLibraryJSON, showExactJSON, writeBody } from './exactJson.ts';
import * as library from './libraryImport.ts';
import { restoreSession, settleAttempt, validLibrary } from './sessionRecovery.ts';
import { submissionRefused } from './submissionRefusal.ts';
import { componentFunctions } from './renderHarness.js';

// Run the shipped LibraryTransfer handlers against plain state and a client the test answers.
const code = await componentFunctions('./components/LibraryTransfer.svelte', [
  'restorePending',
  'choose',
  'read',
  'review',
  'apply',
  'download',
]);
const helpers = {
  ...library,
  readExactJSON,
  readLibraryJSON,
  showExactJSON,
  writeBody,
  submissionRefused,
  restoreSession,
  settleAttempt,
  validLibrary,
};

/**
 * @typedef {object} Call
 * @property {string} path
 * @property {Record<string, any>} [body]
 * @property {unknown} [parse]
 * @property {(value: unknown) => void} answer
 * @property {(cause: unknown) => void} refuse
 */

export function transfer() {
  /** @type {Call[]} */
  const calls = [];
  /** @type {{ value: unknown, copy: any }[]} */
  const snapshots = [];
  /** @type {Map<string, string>} */
  const saved = new Map();
  /** @type {{ text: string, name: string }[]} */
  const exported = [];
  const view = new Function(
    'helpers',
    'calls',
    'saved',
    'exported',
    '$state',
    `'use strict';
    const { ${Object.keys(helpers).join(', ')} } = helpers;
    let recoveryBlocked = false, uncertain = false, busy = false, reading = false,
      sourceGeneration = 0, document = null, name = '', plan = null, choices = {},
      confirmed = false, error = '', notice = '', key = '', mode = 'merge', projectId = '';
    const storage = 'pending', departed = false;
    const sessionStorage = {
      getItem: (name) => saved.get(name) ?? null,
      setItem: (name, text) => saved.set(name, text),
      removeItem: (name) => saved.delete(name),
    };
    let sequence = 0;
    const crypto = { randomUUID: () => 'import-key-' + ++sequence };
    const onrefresh = async () => {};
    const exportText = (text, name) => exported.push({ text, name });
    const exportJSON = (value, name) => exported.push({ text: JSON.stringify(value, null, 2), name });
    const client = {
      request: (path, body, method, parse) =>
        new Promise((answer, refuse) => calls.push({ path, body, parse, answer, refuse })),
    };
    ${code}
    return {
      restorePending, choose, read, review, apply, download,
      confirm: () => { confirmed = true; },
      resolve: (key, action, revision) => {
        choices = { ...choices, [key]: { action, revision } };
        confirmed = false;
      },
      state: () => ({ document, name, plan, choices, confirmed, error, uncertain, busy, reading, notice }),
    };`,
  )(helpers, calls, saved, exported, {
    snapshot: (value) => {
      const copy = snapshot(value);
      snapshots.push({ value, copy });
      return copy;
    },
  });
  return { view, calls, saved, exported, snapshots };
}

/**
 * @param {string} text
 * @param {string} name
 */
export const file = (text, name, size = text.length) => ({
  name,
  size,
  text: async () => text,
});

/** @param {string} id */
export const reviewed = (id) => ({
  id,
  digest: `digest-${id}`,
  ready: true,
  changes: [{ action: 'create' }],
  conflicts: [],
  repair_list: [],
});
