import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { componentFunctions, renderComponent, visibleText } from './renderHarness.js';

// Run the shipped reader of the saved grids against a client the test answers by hand.
const code = await componentFunctions('./components/SavedGrids.svelte', ['load']);
const markup = await readFile(new URL('./components/SavedGrids.svelte', import.meta.url), 'utf8');
const again = markup.match(/onclick=\{\(\) => void (load\(.*\))\}>Try again</)![1];
function saved() {
  const replies: { path: string; answer: (value: unknown) => void; refuse: (e: Error) => void }[] =
    [];
  const view = new Function(
    'client',
    `'use strict';
    let rows = [], cursor = null, loading = false, error = '', generation = 0;
    ${code}
    const again = () => ${again};
    return { load, again, state: () => ({ rows: rows.map((row) => row.id), cursor, loading, error }) };`,
  )({
    request: (path: string) =>
      new Promise((answer, refuse) => replies.push({ path, answer, refuse })),
  });
  return { view, replies };
}
const page = (ids: string[], next_cursor: string | null = null) => ({
  items: ids.map((id) => ({ id })),
  next_cursor,
});

test('a failed read of the saved grids says so and keeps the rows it has', async () => {
  const { view, replies } = saved();
  let reading = view.load(true);
  replies[0].refuse(new Error('no answer'));
  await reading;
  assert.deepEqual(view.state(), { rows: [], cursor: null, loading: false, error: 'no answer' });
  reading = view.load(true);
  replies[1].answer(page(['a'], 'next/1'));
  await reading;
  assert.deepEqual(view.state(), { rows: ['a'], cursor: 'next/1', loading: false, error: '' });
  reading = view.load();
  assert.equal(replies[2].path, '/grids?cursor=next%2F1');
  replies[2].refuse(new Error('stopped'));
  await reading;
  assert.deepEqual([view.state().rows, view.state().error], [['a'], 'stopped']);
  reading = view.again();
  assert.equal(replies[3].path, '/grids?cursor=next%2F1', 'the page that failed is read again');
  replies[3].answer(page(['b']));
  await reading;
  assert.deepEqual(view.state(), { rows: ['a', 'b'], cursor: null, loading: false, error: '' });
});

test('Try again after a failed restart reads the list from its start and mixes nothing', async () => {
  for (const cursor of [null, 'next/1']) {
    const { view, replies } = saved();
    let reading = view.load(true);
    replies[0].answer(page(['a', 'b'], cursor));
    await reading;
    reading = view.load(true);
    replies[1].refuse(new Error('no answer'));
    await reading;
    assert.deepEqual(view.state().rows, ['a', 'b']);
    reading = view.again();
    assert.equal(replies[2].path, '/grids');
    replies[2].answer(page(['new', 'a']));
    await reading;
    assert.deepEqual(view.state().rows, ['new', 'a']);
  }
});

test('a list read again after a reconnect is not mixed with the answer it overtook', async () => {
  const { view, replies } = saved();
  const first = view.load(true),
    second = view.load(true);
  replies[1].answer(page(['new']));
  await second;
  replies[0].refuse(new Error('the old connection'));
  await first;
  assert.deepEqual(view.state(), { rows: ['new'], cursor: null, loading: false, error: '' });
});

test('Queue and the saved grids offer the read again where they say that it failed', async () => {
  const text = visibleText(
    await renderComponent('./components/SavedGrids.svelte', {
      client: {},
      disabled: false,
      onchoose: () => {},
    }),
  );
  assert.equal(text, 'Saved experiments Choose a saved grid');
  for (const [path, says] of [
    ['components/SavedGrids.svelte', /\{#if error\}<p[^>]*>The saved grids could not be read\./],
    ['views/Queue.svelte', /\{#if unread\}<p[^>]*>\s+The job history could not be read/],
  ] as const) {
    const source = await readFile(new URL(`./${path}`, import.meta.url), 'utf8');
    assert.match(source, says);
    assert.match(source, /onclick=\{\(\) => void load\([^)]*\)\}>Try again</);
  }
});
