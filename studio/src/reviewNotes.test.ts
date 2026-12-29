import test from 'node:test';
import assert from 'node:assert/strict';
import { emptyDraft } from './model.ts';
import { renderComponent, visibleText } from './renderHarness.js';

// What Review settings says about seeds another node feeds and about text sent as typed.
const text = (dynamicPrompts?: boolean) => ({
  id: 'main:6:text',
  node_id: '6',
  input_name: 'text',
  resolved: true,
  value: '',
  schema: { type: 'STRING', multiline: true, dynamicPrompts },
});
const node = (class_type: string, inputs: Record<string, unknown>) => ({ class_type, inputs });
async function review(
  prompt: Record<string, unknown>,
  seeds: Record<string, number> = {},
  binding: object = text(),
  workflow: object = {},
  others: object[] = [],
) {
  const body = await renderComponent('./components/SubmissionReview.svelte', {
    submission: {
      preview: {
        id: 'review-1',
        digest: 'digest',
        errors: [],
        warnings: [],
        requested: { ...emptyDraft(), seed_policy: 'random', values: {} },
        effective: { seeds },
        prompt,
        workflow,
        created_at: 1000,
        expires_at: 1600,
      },
      refusal: null,
      reviewed: [binding, ...others],
      pending: null,
      acknowledged: [],
      acknowledge() {},
    },
    busy: false,
    submitPreview: async () => {},
  });
  return visibleText(body);
}

test('a seed input that another node feeds is named, not reported as missing', async () => {
  const fed = await review({
    '3': node('KSampler', { seed: ['5', 0], steps: 20 }),
    '5': node('PrimitiveInt', { value: 42 }),
    '7': node('SamplerCustom', { noise_seed: ['9', 0] }),
    '9': node('SeedMath', { a: ['5', 0] }),
  });
  assert.doesNotMatch(fed, /no seed input/);
  assert.ok(
    fed.includes(
      'Fed by another node, so the seed policy does not change them: 3.seed, 7.noise_seed.',
    ),
    fed,
  );
  // Beside a seed the policy drew, only the fed one is named.
  const both = await review(
    {
      '3': node('KSampler', { seed: 4242 }),
      '7': node('KSampler', { seed: ['5', 0] }),
      '5': node('PrimitiveInt', { value: 42 }),
    },
    { '3.seed': 4242 },
  );
  assert.match(both, /Seed 4242 Chosen for this job by the Random policy/);
  assert.ok(both.includes('so the seed policy does not change it: 7.seed.'), both);
});

test('a seed input fed by a recorded seed needs no such line', async () => {
  // The companion recorded the value it drew in the node that feeds both.
  const drawn = await review(
    {
      '3': node('KSampler', { seed: ['9', 0] }),
      '7': node('KSampler', { seed: ['5', 0] }),
      '9': node('SeedMath', { a: ['5', 0], b: ['9', 0] }),
      '5': node('PrimitiveInt', { value: 77 }),
    },
    { '5.value': 77 },
  );
  assert.doesNotMatch(drawn, /Fed by another node/);
  const none = await review({ '9': node('SaveImage', { filename_prefix: 'a' }) });
  assert.match(none, /This workflow has no seed input\./);
  assert.doesNotMatch(none, /Fed by another node/);
});

test('text that ComfyUI’s own page would rewrite is said to be sent as typed', async () => {
  const note = /Studio sends braces and comments as typed\./;
  const sent = (value: string, dynamic = true) =>
    review({ '6': node('CLIPTextEncode', { text: value }) }, {}, text(dynamic));
  for (const value of [
    'a {red|blue} fox',
    'a fox {\nred |\nblue }',
    // ComfyUI's page removes the outer braces of a JSON prompt, and any brace it finds unclosed.
    '{"scene": "a fox"}',
    'a {fox}',
    'a } b | c {',
    'a fox // draft note',
    'a fox /* draft\nnote */ at dusk',
  ])
    assert.match(await sent(value), note, value);
  for (const value of ['a fox', 'red|blue', 'a } b', 'and/or', '*/ a /*'])
    assert.doesNotMatch(await sent(value), note, value);
  assert.doesNotMatch(await sent('a {red|blue} fox', false), note, 'the input takes text as it is');
});

test('each text says whether it goes out as typed, and a wire shows no text', async () => {
  const held = { ...text(true), id: 'inner:4:text', node_id: '4', resolved: false, value: 'old' };
  const prompt = {
    '4': node('CLIPTextEncode', { text: 'a {red|blue} fox' }),
    '6': node('CLIPTextEncode', { text: ['4', 0] }),
  };
  const shown = await review(prompt, {}, held);
  assert.match(shown, /a \{red\|blue\} fox Held by a subgraph node\. Sent as typed/);
  assert.doesNotMatch(shown, /would pick one choice|Your draft text before review/);
  const wired = await review(prompt, {}, { ...text(true), resolved: false });
  assert.match(wired, /No text input\./);
  const plain = await review({ '6': node('CLIPTextEncode', { text: 'a fox' }) });
  assert.match(plain, /Your draft text before review: \(empty\)/);
  assert.doesNotMatch(plain, /Sent as typed/, 'the review changed this one');
});

test('a primitive node’s text reads like one typed on the text node it feeds', async () => {
  const feed = (type: string) => ({
    id: 'main',
    nodes: [
      { id: 1, type: 'PrimitiveNode', widgets_values: ['a red fox'] },
      { id: 4, type, inputs: [{ name: 'text', type: 'STRING', link: 2 }] },
    ],
    links: [[2, 1, 0, 4, 0, 'STRING']],
  });
  const held = { ...text(true), id: 'main:4:text', node_id: '4', resolved: false, value: 'old' };
  const own = { ...text(), id: 'main:1:value', node_id: '1', input_name: 'value' };
  const sent = (value: string, draft: string) =>
    review({ '4': node('CLIPTextEncode', { text: value }) }, {}, held, feed('CLIPTextEncode'), [
      { ...own, value: draft },
    ]);
  const marked = await sent('a {red|blue} fox', 'a {red|blue} fox');
  assert.match(marked, /fox Studio sends braces and comments as typed\./);
  assert.doesNotMatch(marked, /Held by|Your draft text/);
  assert.match(await sent('a red fox', 'a red fox'), /a red fox Sent as typed\./);
  const styled = await sent('a red fox, oil painting', 'a red fox');
  assert.match(styled, /Your draft text before review: a red fox/);
  assert.doesNotMatch(styled, /Sent as typed/);
  // One that feeds a subgraph node reaches the text node inside it the same way.
  const inside = {
    ...feed('inner'),
    definitions: {
      subgraphs: [
        {
          id: 'inner',
          inputs: [{ name: 'text', type: 'STRING' }],
          nodes: [{ id: 5, type: 'CLIPTextEncode', inputs: [{ name: 'text', link: 1 }] }],
          links: [[1, -10, 0, 5, 0, 'STRING']],
        },
      ],
    },
  };
  const deep = {
    ...held,
    id: 'deep',
    node_id: '5',
    execution_node_id: '4:5',
    instance_path: ['4'],
  };
  const nested = await review(
    { '4:5': node('CLIPTextEncode', { text: 'a {red|blue} fox' }) },
    {},
    deep,
    inside,
  );
  assert.match(nested, /fox Studio sends braces and comments as typed\./);
});
