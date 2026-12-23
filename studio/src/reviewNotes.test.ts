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
  binding = text(),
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
        workflow: {},
        created_at: 1000,
        expires_at: 1600,
      },
      refusal: null,
      reviewed: [binding],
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
