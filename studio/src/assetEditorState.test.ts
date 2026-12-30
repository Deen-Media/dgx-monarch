import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
import { compileModule } from 'svelte/compiler';
import { componentFunctions } from './renderHarness.js';
import { leaveSession } from './sessionScope.ts';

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
const { AssetEditorState, maskCanvas, assetEditor } = await stateModule();

/** A stand-in canvas whose 2D context stores whole-canvas pixel arrays. */
function canvas(width: number, height: number) {
  let pixels = { width, height, data: new Uint8ClampedArray(width * height * 4) };
  return {
    width,
    height,
    getContext: () => ({
      getImageData: () => ({ ...pixels, data: new Uint8ClampedArray(pixels.data) }),
      putImageData: (next: typeof pixels) => {
        pixels = { ...next, data: new Uint8ClampedArray(next.data) };
      },
    }),
    paint(index: number) {
      pixels.data[index * 4 + 3] = 255;
    },
    painted: () => [...pixels.data].filter((_, i) => i % 4 === 3 && pixels.data[i] > 0).length,
  };
}

test('painted mask pixels survive the canvas leaving and coming back', () => {
  const state = new AssetEditorState(() => {});
  state.mode = 'mask';
  state.width = 4;
  state.height = 2;
  const first = canvas(4, 2);
  const action = maskCanvas(first, state);
  first.paint(1);
  first.paint(6);
  // Switching to Input image, another tab or another view removes the canvas.
  action.destroy();
  const second = canvas(4, 2);
  maskCanvas(second, state);
  assert.equal(second.painted(), 2);
});

test('saved paint is not drawn onto a canvas of another size, and clearing forgets it', () => {
  const state = new AssetEditorState(() => {});
  const first = canvas(4, 4);
  first.paint(0);
  state.capture(first);
  const resized = canvas(8, 8);
  state.restore(resized);
  assert.equal(resized.painted(), 0);
  state.capture(first);
  state.clearMask();
  const same = canvas(4, 4);
  state.restore(same);
  assert.equal(same.painted(), 0);
});

test('a new source replaces the old one, releases its URL and invalidates a receipt', () => {
  const revoked: string[] = [];
  const state = new AssetEditorState((url: string) => revoked.push(url));
  state.target = 'node:image';
  state.mode = 'input';
  const before = state.generation;
  state.useSource('blob:first', { name: 'first.png' }, 640, 480);
  state.receipt = { id: 'asset', width: 640, height: 480, binding_value: 'studio/first.png' };
  state.useSource('blob:second', { name: 'second.png' }, 800, 600);
  assert.deepEqual(revoked, ['blob:first']);
  assert.equal(state.source, 'blob:second');
  assert.equal(state.name, 'second.png');
  assert.equal(state.width, 800);
  assert.equal(state.receipt, null);
  assert.ok(state.generation > before);
  // The chosen target and mode are not part of the source.
  assert.equal(state.target, 'node:image');
  assert.equal(state.mode, 'input');
  state.reset();
  assert.deepEqual(revoked, ['blob:first', 'blob:second']);
  assert.equal(state.source, '');
  assert.equal(state.file, undefined);
});

test('the shared editor state is one object per tab', () => {
  assert.ok(assetEditor instanceof AssetEditorState);
  assert.equal(assetEditor.mode, 'input');
});

test('Disconnect takes the message about an upload with its receipt, and keeps the work', () => {
  assetEditor.target = 'node:image';
  assetEditor.receipt = { id: 'a', width: 4, height: 2, binding_value: 'studio/a.png' };
  assetEditor.error = 'Asset studio/a.png uploaded, but the draft or editor changed.';
  leaveSession();
  assert.deepEqual([assetEditor.receipt, assetEditor.error], [null, '']);
  assert.equal(assetEditor.target, 'node:image');
  assetEditor.target = '';
});

const replaceCode = await componentFunctions('./components/AssetEditor.svelte', ['replace']);
const png = (name: string) => ({ name, size: 10, type: 'image/png' });

function paintedEditor() {
  const revoked: string[] = [];
  const urls = {
    createObjectURL: (file: File) => 'blob:' + file.name,
    revokeObjectURL: (url: string) => revoked.push(url),
  };
  const editor = new AssetEditorState(urls.revokeObjectURL);
  editor.useSource('blob:prior', png('prior'), 4, 2);
  editor.mode = 'mask';
  editor.target = 'node:image';
  editor.receipt = { id: 'prior', width: 4, height: 2, binding_value: 'studio/prior.png' };
  const prior = editor.file;
  const receipt = editor.receipt;
  const first = canvas(4, 2);
  first.paint(3);
  editor.capture(first);
  // Each mount has its own handler and decoder, but both see the same editor.
  function mount() {
    const decode = Promise.withResolvers<void>();
    class Image {
      naturalWidth = 8;
      naturalHeight = 6;
      decode = () => decode.promise;
    }
    const replace = new Function(
      'editor',
      'URL',
      'Image',
      `'use strict'; const limit = 2 * 1024 * 1024; ${replaceCode} return replace;`,
    )(editor, urls, Image);
    return { replace, decode };
  }
  function preserved() {
    assert.equal(editor.source, 'blob:prior');
    assert.equal(editor.file, prior);
    assert.equal(editor.name, 'prior');
    assert.deepEqual([editor.width, editor.height], [4, 2]);
    assert.equal(editor.mode, 'mask');
    assert.equal(editor.target, 'node:image');
    assert.equal(editor.receipt, receipt);
    const restored = canvas(4, 2);
    maskCanvas(restored, editor);
    assert.deepEqual(restored.getContext().getImageData(), first.getContext().getImageData());
  }
  return { editor, revoked, mount, preserved };
}

for (const invalid of [
  { ...png('oversized'), size: 2 * 1024 * 1024 + 1 },
  { ...png('wrong type'), type: 'text/plain' },
]) {
  for (const outcome of ['success', 'failure']) {
    test(`late decode ${outcome} keeps the ${invalid.name} refusal and paint`, async () => {
      const { editor, mount, preserved, revoked } = paintedEditor();
      const old = mount();
      const pending = old.replace(png('pending'));
      const current = invalid.name === 'oversized' ? old : mount();
      await current.replace(invalid);
      const refusal = 'Choose a PNG, JPEG or WebP image no larger than 2 MiB.';
      assert.equal(editor.error, refusal);
      preserved();
      if (outcome === 'failure') old.decode.reject(new Error('Late failure'));
      else old.decode.resolve();
      await pending;
      assert.equal(editor.error, refusal);
      preserved();
      assert.deepEqual(revoked, ['blob:pending']);
    });
  }
}

test('cancelling the picker after a remount keeps the pending image choice', async () => {
  const { editor, mount, revoked } = paintedEditor();
  const old = mount();
  const pending = old.replace(png('chosen'));
  await mount().replace(undefined);
  old.decode.resolve();
  await pending;
  assert.equal(editor.source, 'blob:chosen');
  assert.deepEqual([editor.width, editor.height], [8, 6]);
  assert.deepEqual(revoked, ['blob:prior']);
});

test('a newer decode failure still supersedes an older successful choice', async () => {
  const { editor, mount, preserved, revoked } = paintedEditor();
  const old = mount();
  const pending = old.replace(png('pending'));
  const next = mount();
  const failed = next.replace(png('broken'));
  next.decode.reject(new Error('Cannot decode'));
  await failed;
  old.decode.resolve();
  await pending;
  assert.equal(editor.error, 'Error: Cannot decode');
  preserved();
  assert.deepEqual(revoked, ['blob:broken', 'blob:pending']);
});

test('an edit during decode keeps the new paint and the original source', async () => {
  const { editor, mount, revoked } = paintedEditor();
  const { replace, decode } = mount();
  const pending = replace(png('pending'));
  const next = canvas(4, 2);
  const action = maskCanvas(next, editor);
  next.paint(6);
  editor.changed();
  action.destroy();
  decode.resolve();
  await pending;
  const restored = canvas(4, 2);
  maskCanvas(restored, editor);
  assert.equal(restored.painted(), 2);
  assert.equal(editor.source, 'blob:prior');
  assert.deepEqual(revoked, ['blob:pending']);
});
