import test from 'node:test';
import assert from 'node:assert/strict';
import { readAttempt, settleAttempt, savedJobAction } from './attemptStorage.ts';
import { initialWorkspace } from './initialWorkspace.ts';
import { denyCleanup } from './storageFaults.ts';

const pending = 'dgxm.studio.pending';
const original = JSON.stringify({ key: 'spent', preview_id: 'original' });
const replacement = JSON.stringify({ key: 'new', preview_id: 'later' });

function setup() {
  const records = new Map([[pending, original]]);
  globalThis.sessionStorage = {
    getItem: (key: string) => records.get(key) ?? null,
    setItem: (key: string, value: string) => void records.set(key, value),
    removeItem: (key: string) => void records.delete(key),
  } as Storage;
  return records;
}

test('a fallback marker carries no receipt and cannot revive a submission on startup', () => {
  const records = setup();
  const restore = denyCleanup('remove');
  try {
    assert.match(settleAttempt(pending, 'spent')!, /replaced/);
    assert.equal(records.get(pending), 'dgxm.studio.settled.v1');
  } finally {
    restore();
  }
  const workspace = initialWorkspace();
  assert.equal(workspace.pending, null);
  assert.equal(workspace.pendingError, '');
});

test('a replacement written during a failed removal cannot be overwritten by the fallback', () => {
  const records = setup();
  sessionStorage.removeItem = () => {
    records.set(pending, replacement);
    throw new Error('storage changed');
  };
  assert.equal(settleAttempt(pending, 'spent'), undefined);
  assert.equal(records.get(pending), replacement);
});

test('a spent identity stays suppressed while cleanup fails, but a later identity is recoverable', () => {
  const records = setup();
  const restore = denyCleanup('writes');
  try {
    assert.match(settleAttempt(pending, 'spent')!, /Reloading/);
    const workspace = initialWorkspace();
    assert.equal(workspace.pending, null);
    assert.match(workspace.error, /Reloading/);
    records.set(pending, replacement);
    assert.equal(readAttempt(pending).raw, replacement);
  } finally {
    restore();
  }
  assert.deepEqual(initialWorkspace().pending, JSON.parse(replacement));
});

test('after repeated dual write failures, job actions pause until older slots can be cleared', () => {
  const records = setup();
  const slot = (i: number) => 'dgxm.studio.retry.job-' + i;
  const restore = denyCleanup('writes');
  try {
    for (let i = 0; i < 64; i++) {
      assert.equal(savedJobAction(slot(i)), null);
      records.set(slot(i), 'spent-' + i);
      assert.match(settleAttempt(slot(i), 'spent-' + i)!, /Reloading/);
    }
    assert.throws(() => savedJobAction(slot(64)), /Restore storage access/);
    assert.equal(savedJobAction(slot(0)), null);
    assert.equal(records.get(slot(0)), 'spent-0');
  } finally {
    restore();
  }
  assert.equal(savedJobAction(slot(64)), null);
  assert.deepEqual([...records], [[pending, original]]);
});
