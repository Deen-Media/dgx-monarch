import test, { type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { exportText, jsonName, saveBlob } from './files.ts';
import { componentFunctions } from './renderHarness.js';

/** A browser that names each blob URL, notes every click and forgets a URL when told. */
function browser(t: TestContext) {
  const live = new Map<string, Blob>(),
    clicked: { name: string; href: string }[] = [];
  t.mock.timers.enable({ apis: ['setTimeout'] });
  t.mock.method(URL, 'createObjectURL', (blob: Blob) => {
    const url = `blob:${live.size}`;
    live.set(url, blob);
    return url;
  });
  t.mock.method(URL, 'revokeObjectURL', (url: string) => live.delete(url));
  const held = Object.getOwnPropertyDescriptor(globalThis, 'document');
  Object.defineProperty(globalThis, 'document', {
    configurable: true,
    value: {
      createElement: () => ({
        href: '',
        download: '',
        click() {
          clicked.push({ name: this.download, href: this.href });
        },
      }),
    },
  });
  t.after(() => {
    if (held) Object.defineProperty(globalThis, 'document', held);
    else Reflect.deleteProperty(globalThis, 'document');
  });
  return { live, clicked };
}

const galleryCode = await componentFunctions('./views/Gallery.svelte', ['download']);

for (const [name, start] of [
  ['record.json', async () => exportText('{"seed": 1}', 'record.json')],
  [
    'clip.mp4',
    async () => {
      const client = { media: async () => new Blob(['a clip']) };
      const { download } = new Function(
        'client',
        'saveBlob',
        `'use strict'; const setNotice = (text) => { throw new Error(text); };
        ${galleryCode} return { download };`,
      )(client, saveBlob);
      await download({ id: 'a', filename: 'clip.mp4' });
    },
  ],
] as const) {
  test(`the browser has a minute to fetch ${name}, and then its memory is let go`, async (t) => {
    const { live, clicked } = browser(t);
    await start();
    assert.deepEqual(
      clicked.map((click) => click.name),
      [name],
    );
    t.mock.timers.tick(59_999);
    assert.ok(live.has(clicked[0].href), 'the download can still start');
    t.mock.timers.tick(1);
    assert.equal(live.size, 0);
  });
}

test('an imported file keeps its name when it is exported again', () => {
  assert.equal(jsonName('graph.json'), 'graph.json');
  assert.equal(jsonName('Graph.JSON'), 'Graph.JSON');
  assert.equal(jsonName('dgx-monarch-krea2-t2i'), 'dgx-monarch-krea2-t2i.json');
  assert.equal(jsonName('graph.json.bak'), 'graph.json.bak.json');
});
