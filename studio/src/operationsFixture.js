import { ApiError } from './api.ts';
import * as exact from './exactJson.ts';
import * as recovery from './sessionRecovery.ts';
import { componentFunctions } from './renderHarness.js';

// Run the shipped Operations handlers against plain state and a client the test answers by hand.
const code = await componentFunctions('./components/Operations.svelte', [
  'defaults',
  'pick',
  'open',
  'takeRequest',
  'selection',
  'offered',
  'planShown',
  'useCard',
  'rememberReview',
  'planText',
  'sentence',
  'applyOff',
  'restoreReview',
  'review',
  'apply',
]);
export const OPTIONS = [
  { id: 'driver.restart', available: true, parameters: [] },
  { id: 'reap.apply', available: true, parameters: [{ name: 'grace_s', default: 30 }] },
];

/**
 * @typedef {object} Call
 * @property {string} path
 * @property {Record<string, any>} body
 * @property {number | undefined} limit How long the page waits, or its usual limit.
 * @property {(value: unknown) => void} answer
 * @property {(cause: unknown) => void} refuse
 */

/**
 * A panel over the tab's session store.
 * @param {Map<string, string>} saved
 * @param {unknown} request The request the page opened with.
 * @param {{ id: string, parameters: { name: string, default: unknown }[], available?: boolean }[]} options
 */
export function panel(saved = new Map(), request = null, options = OPTIONS) {
  /** @type {Call[]} */
  const calls = [];
  let uuid = 0;
  // The real session reader reads the global store.
  globalThis.sessionStorage = {
    getItem: (key) => saved.get(key) ?? null,
    setItem: (key, text) => void saved.set(key, text),
    removeItem: (key) => void saved.delete(key),
  };
  const view = new Function(
    'options',
    'calls',
    'request',
    'ApiError',
    'nextKey',
    'exact',
    'recovery',
    `'use strict';
    let action = '', parameters = {}, preview = null, confirmed = false, consent = null,
      appliedId = '', error = '', busy = false, pending = false, recoveryBlocked = false,
      requestKey = '', reviewTicket = 0, reviewedFor = '', refreshed = 0, unsettled = {}, storageWarning = '', held = false;
    const reviewStorageKey = 'review', departed = false, CONSENT_OPERATION = 'consent.apply';
    const crypto = { randomUUID: nextKey };
    const { writeBody, readExactJSON, showExactJSON } = exact;
    const { restoreSession, settleAttempt, validOperation, keepsReview } = recovery;
    const onrefresh = () => refreshed++, requireRecordIdentity = (value) => value;
    // The companion's answer is text: it is read with the reader the handler passes, as api.ts does.
    const client = {
      request: (path, body, _method, parse = JSON.parse, limit) =>
        new Promise((answer, refuse) => calls.push({
          path, body, limit, refuse,
          answer: (value) => answer(typeof value === 'string' ? parse(value) : value),
        })),
    };
    ${code}
    return {
      open, takeRequest, review, apply, planShown, useCard, planText, applyOff, restoreReview,
      choose: (id) => { action = id; pick(); },
      warn: (text) => { error = storageWarning = text; },
      force: (next) => { preview = next; },
      field: (name, value) => { parameters = { ...parameters, [name]: value }; },
      setUnsettled: (key, reason) => {
        if (reason) unsettled = { ...unsettled, [key]: reason };
        else { const next = { ...unsettled }; delete next[key]; unsettled = next; }
      },
      tick: () => { confirmed = true; },
      state: () => ({ action, parameters, preview, busy, pending, error, requestKey, refreshed, unsettled }),
    };`,
  )(options, calls, request, ApiError, () => `key-${++uuid}`, exact, recovery);
  return { view, calls, saved };
}

/** @param {string} id
 * @param {string} action
 */
export const plan = (id, action, parameters = {}) => ({
  id,
  digest: `digest-${id}`,
  action,
  parameters,
  available: true,
  requires_confirmation: false,
});

export const settle = () => new Promise((resolve) => setTimeout(resolve));
