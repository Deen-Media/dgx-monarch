import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { renderComponent, visibleText } from './renderHarness.js';

const plan = {
  id: 'plan-1',
  action: 'init',
  created_at: 1,
  digest: 'd',
  available: true,
  requires_confirmation: true,
};
// The companion records what an operation would do under adapter_plan, beside the operation's own fields.
const show = (adapter_plan: Record<string, unknown> | null) =>
  renderComponent('./components/PlanChanges.svelte', { plan: { ...plan, adapter_plan } });

test('a plan that writes a file shows its notes and its difference line by line', async () => {
  const diff =
    '--- current/cluster.toml\n+++ planned/cluster.toml\n@@ -1 +1 @@\n-gpus = 1\n+gpus = 2\n';
  const notes = [
    'Kept from the file that is there now: [monarch]. Comments in them go.',
    'Goes, because it would not load in the new file: [old].',
  ];
  const body = await show({ notes, diff });
  assert.match(
    body,
    /<pre>--- current\/cluster\.toml\n\+\+\+ planned[^\n]*\n@@[^\n]*\n-gpus = 1\n/,
  );
  const text = visibleText(body);
  assert.ok(text.indexOf(notes[0]) < text.indexOf(notes[1]));
  assert.ok(text.indexOf(notes[1]) < text.indexOf('current/cluster.toml'), 'the notes come first');
});

test('a plan without a file to change adds nothing above its text', async () => {
  for (const more of [null, {}, { diff: '', notes: [] }, { notes: 'text', diff: 3 }])
    assert.equal(visibleText(await show(more)), '');
});

// The fields dgx_monarch.consent_publication.card sends, each with a text of its own.
const card = (changes: Record<string, unknown> = {}) => ({
  key: 'memo-key',
  id: 'p-0a1b2c3d4e5f',
  kind: 'waive-known-wrong:sol-attn',
  class: 'K',
  style: 'accuracy',
  title: 'Render h3/base with an approximate attention kernel',
  artifact: 'h3/base',
  numbers: 'sol tau 0.9',
  detail: 'This render asked for sol-attn on every block.',
  risk: 'The same seed gives a different composition.',
  evidence: 'The waiver is recorded in the gate ledger.',
  measured: 'a different composition, measured 2026-08-15',
  accept_label: 'Render under waiver (output stamped)',
  occurrences: 3,
  ...changes,
});
const review = async (adapter_plan: Record<string, unknown>, action = 'consent.apply') =>
  visibleText(
    await renderComponent('./components/PlanChanges.svelte', {
      plan: { ...plan, action, adapter_plan },
    }),
  );

test('a consent review shows all that the card in the ComfyUI panel says, in its order', async () => {
  const text = await review({ ready: true, card: card() });
  assert.equal(
    text,
    [
      '⚠ accuracy waiver Render h3/base with an approximate attention kernel h3/base · sol tau 0.9',
      'This render asked for sol-attn on every block. The same seed gives a different composition.',
      'The waiver is recorded in the gate ledger.',
      'Measured: a different composition, measured 2026-08-15',
      "The ComfyUI panel's button for it is “Render under waiver (output stamped)”. Asked 3 times.",
      'Key memo-key Id p-0a1b2c3d4e5f',
    ].join(' '),
  );
  // The class alone marks the waiver when a driver sends no style.
  assert.match(await review({ card: card({ style: undefined }) }), /^⚠ accuracy waiver /);
  assert.equal(await review({ card: card() }, 'gate.run'), '', 'only a consent review has cards');
});

test('every text the panel reads from a card shows in the review', async () => {
  const panel = readFileSync(
    new URL('../../web/js/dgx_monarch_consent.js', import.meta.url),
    'utf8',
  );
  const start = panel.indexOf('function cardNode(row)');
  const drawn = panel.slice(start, panel.indexOf('const controls', start));
  const fields = [...new Set([...drawn.matchAll(/card\.(\w+)/g)].map((match) => match[1]))];
  assert.ok(fields.length > 6, String(fields));
  const marked = Object.fromEntries(fields.map((name) => [name, `the ${name} text`]));
  const text = await review({ card: { ...card(), ...marked, style: 'accuracy' } });
  for (const name of fields.filter((field) => field !== 'style'))
    assert.ok(text.includes(`the ${name} text`), name);
});

test('a review that accepts a reset says that every loaded model goes', async () => {
  const old = card({
    kind: 'clear-retry',
    class: 'C',
    style: 'capacity',
    title: 'Old model in the way',
    detail:
      'The old model (flux/dev) is still loaded on the head and h3/base does not fit beside it.',
    measured: null,
    runs: 'recycle',
  });
  const text = await review({ card: old });
  assert.match(text, /^Old model in the way /, 'a capacity request is no accuracy waiver');
  assert.match(text, /The old model \(flux\/dev\) is still loaded on the head/);
  assert.match(text, /resets the attached mesh at once: every model loaded on it goes/);
  assert.doesNotMatch(text, /Measured/);
});

test('a review with several requests pending shows each card with its key and id', async () => {
  const pending = [card(), card({ key: 'other-key', id: 'p-ffff', title: 'Another request' })];
  const text = await review({ ready: false, pending });
  assert.match(text, /Key memo-key Id p-0a1b2c3d4e5f .*Another request .*Key other-key Id p-ffff$/);
});
