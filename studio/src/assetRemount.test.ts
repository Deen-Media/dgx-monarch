import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
import { compileModule } from 'svelte/compiler';
import { bindingType } from './model.ts';
import { encodeMaskAlpha, maskGeometry, maskIsEmpty, maskPoint } from './mask.ts';
import { componentFunctions } from './renderHarness.js';

// Compile the actual rune module, as connection.test.ts does.
async function stateModule() {
  const source = await readFile(new URL('./assetEditorState.svelte.ts', import.meta.url), 'utf8');
  const plain = ts.transpile(source, {
    target: ts.ScriptTarget.ESNext,
    module: ts.ModuleKind.ESNext,
  });
  const compiled = compileModule(plain, {
    filename: 'assetEditorState.svelte.js',
    generate: 'client',
  }).js.code;
  const resolved = compiled.replace(/from ['"]([^'"]+)['"]/g, (_match, specifier) => {
    const url = specifier.startsWith('.')
      ? new URL(`${specifier}.ts`, import.meta.url).href
      : import.meta.resolve(specifier);
    return `from ${JSON.stringify(url)}`;
  });
  return import(`data:text/javascript;base64,${Buffer.from(resolved).toString('base64')}`);
}
const { AssetEditorState, maskCanvas } = await stateModule();

const path = './components/AssetEditor.svelte';
const source = await readFile(new URL(path, import.meta.url), 'utf8');
const functions = await componentFunctions(path, [
  'replace',
  'paint',
  'maskBlob',
  'upload',
  ...(source.includes('function wipe(') ? ['wipe'] : []),
]);
// Mask all is an inline button handler. Use its actual edit and canvas operations.
const maskAll = source.match(/onclick=\{(\(\) => \{[^<>]*\})\}>Mask all/)?.[1];
assert.ok(maskAll, 'expected the Mask all button handler');

const file = (name: string) => ({ name, type: 'image/png', size: 10 });
const original = { id: 'old', binding_value: 'old.png', width: 3, height: 1 };
const receipt = { id: 'fresh', binding_value: 'new.png', width: 3, height: 1 };

// One row of pixels. A pointer tap fills one pixel and Mask all fills the entire row.
function surface(width: number) {
  let data = new Uint8ClampedArray(width * 4);
  let point = 0;
  const alpha = () => Array.from(data.filter((_, index) => index % 4 === 3));
  const context = {
    getImageData: () => ({ width, height: 1, data: data.slice() }),
    putImageData: (pixels: { data: Uint8ClampedArray }) => data.set(pixels.data),
    clearRect: () => data.fill(0),
    fillRect() {
      for (let i = 3; i < data.length; i += 4) data[i] = 255;
    },
    beginPath() {},
    arc(x: number) {
      point = Math.floor(x);
    },
    fill() {
      data[4 * point + 3] = 255;
    },
  };
  return {
    width,
    height: 1,
    alpha,
    getContext: () => context,
    getBoundingClientRect: () => ({ left: 0, top: 0, width, height: 1 }),
    // As on the page, the backing store resets only when the bound width changes.
    resize(next: number) {
      if (next === width) return;
      this.width = width = next;
      data = new Uint8ClampedArray(width * 4);
    },
    // The encoder and reader pass only synthetic alpha bytes through the test client.
    toBlob(done: (value: unknown) => void, type: string) {
      done({ type, size: width, bytes: alpha() });
    },
  };
}

const handlers = new Function(
  'editor',
  'canvas',
  'helpers',
  `'use strict';
  const { URL, Image, FileReader, document, client, bindingType, sessionMark,
    maskIsEmpty, encodeMaskAlpha, maskPoint, maskGeometry } = helpers;
  const limit = 2 * 1024 * 1024, targetAvailable = true;
  const geometry = maskGeometry(editor.width, editor.height);
  let previous = null, drawing = true;
  let draft = { workflow: {}, values: { input: 'old.png' }, parent_artifact_ids: [] };
  const changeDraft = (change) => { draft = { ...draft, ...change }; };
  let bindings = [{ id: 'input', schema: { type: 'STRING' } }];
  ${functions}
  return {
    replace, upload, maskAll: ${maskAll},
    tap: (x) => { previous = null; paint({ clientX: x + 0.5, clientY: 0.5 }); },
    draft: () => draft,
    detach: () => { canvas = null; },
  };`,
);

function fixture() {
  const revoked: string[] = [];
  const URL = {
    createObjectURL: (next: File) => 'blob:' + next.name,
    revokeObjectURL: (url: string) => revoked.push(url),
  };
  const editor = new AssetEditorState(URL.revokeObjectURL);
  editor.mode = 'mask';
  editor.target = 'input';
  editor.useSource('blob:first', file('first'), 3, 1);
  const requests: { path: string; kind: string; alpha: number[] }[] = [];
  const client = {
    async request(path: string, body: { kind: string; data_base64: string }) {
      requests.push({
        path,
        kind: body.kind,
        alpha: Array.from(Buffer.from(body.data_base64, 'base64')),
      });
      return receipt;
    },
  };
  class FileReader {
    result = '';
    onload!: () => void;
    readAsDataURL(blob: { bytes: number[] }) {
      this.result = 'data:image/png;base64,' + Buffer.from(blob.bytes).toString('base64');
      this.onload();
    }
  }

  function mount(nextWidth = 3) {
    const node = surface(editor.width);
    const action = maskCanvas(node, editor);
    const decode = Promise.withResolvers<void>();
    class Image {
      naturalWidth = nextWidth;
      naturalHeight = 1;
      decode = () => decode.promise;
    }
    const view = handlers(editor, node, {
      URL,
      Image,
      FileReader,
      document: { createElement: () => surface(editor.width) },
      client,
      bindingType,
      sessionMark: () => 1,
      maskIsEmpty,
      encodeMaskAlpha,
      maskPoint,
      maskGeometry,
    });
    return {
      node,
      view,
      decode,
      destroy() {
        action.destroy();
        view.detach();
      },
    };
  }
  function painted(nextWidth = 3) {
    const first = mount(nextWidth);
    first.view.tap(0);
    editor.receipt = original;
    assert.deepEqual(first.node.alpha(), [255, 0, 0]);
    return first;
  }
  return { editor, mount, painted, requests, revoked };
}

async function replaced(cancel: boolean, width = 3) {
  const context = fixture();
  const { editor, mount, painted, revoked } = context;
  const first = painted(width);
  const pending = first.view.replace(file('next'));
  first.destroy();
  const second = mount();
  assert.deepEqual(second.node.alpha(), [255, 0, 0]);
  assert.deepEqual(editor.receipt, original);
  if (cancel) await second.view.replace(undefined);
  first.decode.resolve();
  await pending;
  assert.equal(editor.source, 'blob:next');
  assert.equal(editor.width, width);
  assert.equal(editor.receipt, null);
  assert.equal(editor.error, '');
  assert.deepEqual(revoked, ['blob:first']);
  second.node.resize(editor.width);
  return { ...context, second };
}

for (const cancel of [false, true]) {
  const scenario = cancel ? 'after cancelling the next picker' : 'without reopening the picker';

  test(`replacement clears the live remounted canvas ${scenario}`, async () => {
    const { second } = await replaced(cancel);
    assert.deepEqual(second.node.alpha(), [0, 0, 0]);
  });

  test(`replacement leaves no old paint on a further remount ${scenario}`, async () => {
    const { mount, second } = await replaced(cancel);
    second.destroy();
    assert.deepEqual(mount().node.alpha(), [0, 0, 0]);
  });

  test(`the new source cannot upload the old mask ${scenario}`, async () => {
    const { editor, requests, mount, second } = await replaced(cancel);
    second.destroy();
    const third = mount();
    await third.view.upload();
    assert.deepEqual(requests, []);
    assert.match(editor.error, /mask is empty/);
    assert.equal(editor.busy, false);
    assert.equal(editor.receipt, null);
    assert.deepEqual(third.view.draft().values, { input: 'old.png' });
    assert.deepEqual(third.view.draft().parent_artifact_ids, []);
  });
}

test('an inline replacement clears the canvas and revokes the previous source once', async () => {
  const { editor, painted, mount, revoked } = fixture();
  const first = painted();
  const pending = first.view.replace(file('next'));
  first.decode.resolve();
  await pending;
  assert.equal(editor.source, 'blob:next');
  assert.equal(editor.receipt, null);
  assert.deepEqual(first.node.alpha(), [0, 0, 0]);
  first.destroy();
  assert.deepEqual(mount().node.alpha(), [0, 0, 0]);
  assert.deepEqual(revoked, ['blob:first']);
});

test('a replacement with different dimensions starts with an empty mask', async () => {
  const { second, mount } = await replaced(false, 4);
  assert.deepEqual(second.node.alpha(), [0, 0, 0, 0]);
  second.destroy();
  assert.deepEqual(mount().node.alpha(), [0, 0, 0, 0]);
});

for (const outcome of ['invalid', 'failed', 'superseded']) {
  test(`the remounted editor keeps its paint and receipt when a choice is ${outcome}`, async () => {
    const { editor, painted, mount, revoked } = fixture();
    const first = painted();
    const pending = first.view.replace(file('pending'));
    first.destroy();
    const second = mount();
    if (outcome === 'invalid') {
      await second.view.replace({ ...file('notes'), type: 'text/plain' });
      first.decode.resolve();
    } else if (outcome === 'failed') {
      first.decode.reject(new Error('Could not decode'));
    } else {
      const newer = second.view.replace(file('newer'));
      second.decode.reject(new Error('Could not decode'));
      await newer;
      first.decode.resolve();
    }
    await pending;
    assert.match(editor.error, outcome === 'invalid' ? /Choose a PNG/ : /Could not decode/);
    assert.equal(editor.source, 'blob:first');
    assert.deepEqual(editor.receipt, original);
    assert.deepEqual(second.node.alpha(), [255, 0, 0]);
    second.destroy();
    assert.deepEqual(mount().node.alpha(), [255, 0, 0]);
    assert.deepEqual(
      revoked,
      outcome === 'superseded' ? ['blob:newer', 'blob:pending'] : ['blob:pending'],
    );
  });
}

test('painting on the remount retires the pending choice and invalidates the receipt', async () => {
  const { editor, painted, mount, revoked } = fixture();
  const first = painted();
  const pending = first.view.replace(file('pending'));
  first.destroy();
  const second = mount();
  second.view.tap(2);
  first.decode.resolve();
  await pending;
  assert.deepEqual(revoked, ['blob:pending']);
  assert.equal(editor.source, 'blob:first');
  assert.equal(editor.receipt, null);
  second.destroy();
  assert.deepEqual(mount().node.alpha(), [255, 0, 255]);
});

test('a late destroy cannot put retired pixels back into the saved mask', async () => {
  const { editor, painted, mount, revoked } = fixture();
  const first = painted();
  const second = mount();
  const pending = second.view.replace(file('next'));
  second.decode.resolve();
  await pending;
  assert.equal(editor.source, 'blob:next');
  first.destroy();
  const saved = surface(3);
  editor.restore(saved);
  assert.deepEqual(saved.alpha(), [0, 0, 0]);
  second.view.tap(1);
  second.destroy();
  assert.deepEqual(mount().node.alpha(), [0, 255, 0]);
  assert.deepEqual(revoked, ['blob:first']);
});

test('only fresh paint on the replacement survives and reaches the upload', async () => {
  const { editor, second, mount, requests } = await replaced(false);
  second.view.tap(1);
  second.destroy();
  const third = mount();
  await third.view.upload();
  assert.deepEqual(requests, [{ path: '/assets', kind: 'mask', alpha: [255, 0, 255] }]);
  assert.deepEqual(editor.receipt, receipt);
  assert.equal(editor.error, '');
  assert.deepEqual(third.view.draft().values, { input: 'new.png' });
  assert.deepEqual(third.view.draft().parent_artifact_ids, ['fresh']);
  third.destroy();
  assert.deepEqual(mount().node.alpha(), [0, 255, 0]);
  assert.deepEqual(editor.receipt, receipt);
});

test('Mask all on a remount keeps every pixel and retires an older decode', async () => {
  const { editor, painted, mount, requests, revoked } = fixture();
  const first = painted();
  const pending = first.view.replace(file('pending'));
  first.destroy();
  const second = mount();
  second.view.maskAll();
  assert.equal(editor.receipt, null);
  first.decode.resolve();
  await pending;
  assert.equal(editor.source, 'blob:first');
  assert.deepEqual(revoked, ['blob:pending']);
  second.destroy();
  const third = mount();
  assert.deepEqual(third.node.alpha(), [255, 255, 255]);
  await third.view.upload();
  assert.deepEqual(requests, [{ path: '/assets', kind: 'mask', alpha: [0, 0, 0] }]);
  assert.deepEqual(editor.receipt, receipt);
});
