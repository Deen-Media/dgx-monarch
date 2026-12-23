import test from 'node:test';
import assert from 'node:assert/strict';
import { componentLogic, markupExpression } from './componentLogic.js';
import { renderComponent, visibleText } from './renderHarness.js';

const VIEWER = './components/Viewer.svelte';
const output = { id: 'out', job_id: 'job-1', kind: 'image', filename: 'out.png', created_at: 1 };
const props = { artifact: null, client: {}, jobs: [], onselect() {}, onreuse: async () => {} };
const press = (label: string) =>
  markupExpression(VIEWER, 'button', `aria-label="${label}"`, 'onclick');

/** The shipped viewer script, with its media element replaced by one of a known size. */
async function viewer(element: Record<string, number>, box: { width: number; height: number }) {
  const tag = 'videoWidth' in element ? 'video' : 'img';
  const mark = tag === 'video' ? 'controls' : 'Selected generated output';
  const target = await markupExpression(VIEWER, tag, mark, 'bind:this');
  const view = await componentLogic(VIEWER, props, {
    zoomIn: await press('Zoom in'),
    zoomOut: await press('Zoom out'),
    show: target ? `${target} = args[0]` : 'undefined',
    actual: `(mode = 'actual', zoom = args[0])`,
    state: '({ mode, zoom })',
  });
  view.show({ ...element, getBoundingClientRect: () => ({ left: 0, top: 0, ...box }) });
  return view;
}

test('in Fit the viewer reads Fit, since the output is not at a percentage of its own size', async () => {
  const text = visibleText(await renderComponent(VIEWER, { ...props, artifact: output }));
  assert.doesNotMatch(text, /100%/);
  assert.match(text, /− Fit \+/);
});

for (const [kind, size] of [
  ['image', { naturalWidth: 2048, naturalHeight: 2048 }],
  ['video', { videoWidth: 2048, videoHeight: 2048 }],
] as const)
  test(`from Fit, Zoom out makes a large ${kind} smaller and Zoom in makes it larger`, async () => {
    const fit = 800 / 2048;
    const out = await viewer(size, { width: 800, height: 800 });
    out.zoomOut()();
    assert.equal(out.state().mode, 'actual');
    assert.ok(out.state().zoom < fit, `${out.state().zoom} is not below ${fit}`);
    const closer = await viewer(size, { width: 800, height: 800 });
    closer.zoomIn()();
    assert.equal(closer.state().mode, 'actual');
    assert.equal(closer.state().zoom, fit + 0.25);
  });

test('a step stays within the limits and never goes the other way', async () => {
  const huge = { naturalWidth: 16384, naturalHeight: 16384 };
  const view = await viewer(huge, { width: 800, height: 800 });
  view.zoomOut()();
  assert.deepEqual(view.state(), { mode: 'fit', zoom: 1 }, 'Fit already shows it below 10%');
  view.zoomIn()();
  assert.deepEqual(view.state(), { mode: 'actual', zoom: 800 / 16384 + 0.25 });
  view.actual(0.3);
  view.zoomOut()();
  assert.equal(view.state().zoom, 0.1);
  view.actual(7.9);
  view.zoomIn()();
  view.zoomIn()();
  assert.equal(view.state().zoom, 8);
});

test('before the output has a size a step does nothing', async () => {
  const view = await viewer({ naturalWidth: 0, naturalHeight: 0 }, { width: 0, height: 0 });
  view.zoomOut()();
  view.zoomIn()();
  assert.deepEqual(view.state(), { mode: 'fit', zoom: 1 });
});
