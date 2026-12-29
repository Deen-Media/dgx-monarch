import test from 'node:test';
import assert from 'node:assert/strict';
import { experimentDefinition } from './experimentRecords.ts';
import { validateBlocker } from './gridState.ts';

test('restoring an experiment uses its frozen definition and never its job outcomes as draft state', () => {
  const data = {
    grid_id: 'unavailable',
    grid_snapshot: { cells: [{ job_id: 'old-job', state: 'succeeded' }] },
    grid_request: {
      draft: {
        workflow: { '1': { class_type: 'Render', inputs: { seed: 7 } } },
        values: {},
        styles: [],
        lora_stack: [],
      },
      axes: [
        { name: 'styles', values: [[], ['paint']] },
        { name: 'root:1:seed', values: [7, 8] },
      ],
      seed_policy: 'increment',
      seed_binding: 'root:1:noise_seed',
      base_seed: 41,
      excluded: [1, 3],
    },
  };
  const before = JSON.stringify(data);
  const restored = experimentDefinition(data);
  assert.equal(restored.axisA, 'styles');
  assert.equal(restored.valuesA, '[[],["paint"]]');
  assert.equal(restored.axisB, 'root:1:seed');
  assert.equal(restored.valuesB, '[7,8]');
  assert.equal(restored.excluded, '2,4');
  assert.equal(restored.seedPolicy, 'increment');
  assert.equal(restored.seedBinding, 'root:1:noise_seed');
  assert.equal(restored.baseSeed, 41);
  assert.equal(restored.draft.seed_policy, 'fixed');
  assert.equal('job_id' in restored.draft, false);
  assert.equal(JSON.stringify(data), before);
});

test('an experiment definition that cannot fit the editor is refused without dropping axes', () => {
  assert.throws(
    () =>
      experimentDefinition({
        grid_request: {
          axes: [
            { name: 'a', values: [1] },
            { name: 'b', values: [2] },
            { name: 'c', values: [3] },
          ],
        },
      }),
    /one or two/,
  );
  assert.throws(() => experimentDefinition({ grid_id: 'missing' }), /no saved grid definition/);
});

test('saved experiments preserve 9007199254740993 in draft and axes and refuse unsafe base seeds by name', () => {
  const bigSeed = 9007199254740993n;
  const restored = experimentDefinition({
    grid_request: {
      draft: {
        workflow: { '1': { class_type: 'KSampler', inputs: { seed: bigSeed } } },
        values: { 'root:1:seed': bigSeed },
      },
      axes: [{ name: 'root:1:seed', values: [bigSeed, 9007199254740994n] }],
      seed_policy: 'fixed',
    },
  });
  assert.equal(
    (restored.draft.workflow as Record<string, { inputs: { seed: unknown } }>)['1'].inputs.seed,
    bigSeed,
  );
  assert.equal(restored.draft.values['root:1:seed'], bigSeed);
  assert.equal(restored.valuesA, '[9007199254740993,9007199254740994]');
  assert.match(
    validateBlocker(true, restored),
    /Axis A holds 9007199254740993 and 9007199254740994, whole numbers outside the safe integer range/,
  );
  assert.throws(
    () =>
      experimentDefinition({
        grid_request: {
          draft: { workflow: { '1': { inputs: { seed: 7 } } } },
          axes: [{ name: 'root:1:steps', values: [10, 20] }],
          seed_policy: 'increment',
          seed_binding: 'root:1:seed',
          base_seed: bigSeed,
        },
      }),
    /Saved base seed 9007199254740993 is outside the safe integer range/,
  );
});
