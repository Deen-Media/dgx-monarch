import test from 'node:test';
import assert from 'node:assert/strict';
import { componentLogic, flushSync, markupExpression } from './componentLogic.js';
import { renderComponent, visibleText } from './renderHarness.js';

const PANEL = './components/RuntimeEvidence.svelte';

test('a refused evidence request leaves no message under another task or record kind', async () => {
  const view = await componentLogic(
    PANEL,
    {
      job: { id: 'one' },
      client: { request: () => Promise.reject(new Error('The companion is away.')) },
    },
    {
      load: 'load()',
      error: 'error',
      pick: `(${await markupExpression(PANEL, 'select', 'bind:value={kind}', 'onchange')})()`,
    },
  );
  await view.load();
  assert.match(view.error(), /away/);
  view.set({ job: { id: 'one' } });
  flushSync();
  assert.match(view.error(), /away/, 'a poll that brings the same task keeps it');
  view.set({ job: { id: 'two' } });
  flushSync();
  assert.equal(view.error(), '');
  await view.load();
  view.pick();
  assert.equal(view.error(), '');
});

test('a listed task without evidence reads as unknown, like its full record', async () => {
  // The block that wire_records.projection gives a job of the list when nothing was observed; a
  // full record has none. Fleet shows the panel for a job of the list.
  const listed = {
    schema_version: null,
    event_count: null,
    render_count: null,
    render_status_counts: null,
    omitted_render_count: null,
    renders: {},
  };
  for (const monarch of [undefined, listed]) {
    const text = visibleText(
      await renderComponent(PANEL, { client: {}, job: { id: 'a', monarch } }),
    );
    assert.match(text, /No prompt-bound Monarch evidence has been observed\./);
    assert.doesNotMatch(text, /observed events/);
  }
  const observed = {
    ...listed,
    schema_version: 1,
    event_count: 7,
    render_count: 2,
    render_status_counts: { completed: 2 },
    omitted_render_count: 0,
  };
  const text = visibleText(
    await renderComponent(PANEL, { client: {}, job: { id: 'a', monarch: observed } }),
  );
  assert.match(text, /2 renders · 7 observed events/);
  assert.doesNotMatch(text, /No prompt-bound/);
});
