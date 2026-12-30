import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { frameTarget } from './mediaPlayback.ts';
import { renderComponent, visibleText } from './renderHarness.js';

test('frame stepping waits for valid duration and frame-rate metadata', () => {
  for (const duration of [NaN, Infinity, 0, -1])
    assert.equal(frameTarget(0, duration, 24, 1), null);
  for (const fps of [NaN, Infinity, 0, -24, undefined, '24'])
    assert.equal(frameTarget(0, 3, fps, 1), null);
  assert.equal(frameTarget(NaN, 3, 24, 1), null);
});

test('frame stepping uses the reported rate and clamps at both ends', () => {
  assert.equal(frameTarget(1, 3, 25, 1), 1.04);
  assert.equal(frameTarget(1, 3, 25, -1), 0.96);
  assert.equal(frameTarget(0, 3, 25, -1), 0);
  assert.equal(frameTarget(2.99, 3, 25, 1), 3);
});

test('the viewer footer formats the recorded time like every other view', async () => {
  const created = 1792522149.9852653;
  const footer = visibleText(
    await renderComponent('./components/Viewer.svelte', {
      artifact: { id: 'a', job_id: 'j', kind: 'image', filename: 'a.png', created_at: created },
      client: { request: async () => ({}) },
      onreuse: async () => {},
      onselect: () => {},
    }),
  );
  assert.ok(footer.includes(`· a · ${new Date(created * 1000).toLocaleString()}`), footer);
  assert.doesNotMatch(footer, /1792522149/);
});

test('both media of a comparison are sized by the same rules', () => {
  const css = readFileSync(new URL('./styles/viewer.css', import.meta.url), 'utf8').replace(
    /\/\*[^]*?\*\//g,
    '',
  );
  const rules = [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].flatMap(([, selectors, body]) =>
    selectors
      .split(/,(?![^(]*\))/)
      .map((selector) => ({ selector: selector.trim().replace(/\s+/g, ' '), body: body.trim() })),
  );
  const media = rules.filter(
    ({ selector, body }) =>
      /\.media-stage|\.comparison-media/.test(selector) &&
      /(img|video)\)?$/.test(selector) &&
      /(^|[\s;-])(width|height|object-fit|zoom):/.test(body),
  );
  // Only a wipe at a zoom treats the second picture apart: there it fills the box of the first.
  const apart = '.actual .media-stage.wipe .comparison-media img';
  for (const { selector } of media)
    if (selector !== apart) assert.doesNotMatch(selector, /comparison-media|>/, selector);
  for (const kind of ['img', 'video']) {
    const same = media.find(({ selector }) => selector === `.media-stage:is(.side, .wipe) ${kind}`);
    assert.ok(same, kind);
    for (const line of ['width: 100%;', 'height: 100%;', 'object-fit: contain;'])
      assert.ok(same.body.includes(line));
  }
  // The second picture of a wipe is placed absolutely, so only named end lines keep it in the box of the first.
  const place = (selector: string) => rules.find((rule) => rule.selector === selector)?.body ?? '';
  assert.match(place('.media-stage.wipe .comparison-media'), /position: absolute;/);
  assert.equal(place('.media-stage.wipe > *'), 'grid-area: 1 / 1 / 2 / 2;');
  // A single picture keeps its own size up to the room it has.
  const single = media.find(({ selector }) => selector === '.media-stage img');
  assert.match(single?.body ?? '', /max-width: 100%;\s+max-height: 100%;\s+object-fit: contain;/);
});

test('a short window scrolls the viewer instead of collapsing the metadata panel', () => {
  // At 1024x600 a video's Details panel once shrank to zero height in the viewer's flex column.
  const css = readFileSync(new URL('./styles/viewer.css', import.meta.url), 'utf8');
  const rule = (selector: string) => {
    const match = css.match(new RegExp(`^${selector.replace('.', '\\.')} \\{([^}]*)\\}`, 'm'));
    assert.ok(match, selector);
    return match[1];
  };
  assert.match(rule('.metadata-panel'), /flex-shrink: 0;/);
  assert.match(rule('.viewer'), /overflow-y: auto;/);
});

test('a zoomed output wider than the viewport keeps its left edge in reach of panning', () => {
  // The stage is an item of the viewport's flex row. If it shrinks to the viewport, a wider output is
  // centered over it, and its left part lies where the viewport cannot scroll.
  const css = readFileSync(new URL('./styles/viewer.css', import.meta.url), 'utf8');
  const stage = css.match(/^\.actual \.media-stage \{([^}]*)\}/m)?.[1] ?? '';
  assert.match(stage, /width: max-content;/);
  assert.match(stage, /flex-shrink: 0;/);
});
