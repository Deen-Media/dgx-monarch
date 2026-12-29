import test from 'node:test';
import assert from 'node:assert/strict';
import { componentFunctions } from './renderHarness.js';

const outputsCode = await componentFunctions('./components/GridCellDetails.svelte', [
  'loadOutputs',
]);

test('A cell lists its outputs, temporary ones included, and not the approximate live preview', async () => {
  const asked: string[] = [];
  const items = [
    { id: 'live', filename: `${'0'.repeat(64)}.jpg`, source: 'live_preview', intermediate: true },
    { id: 'temp', filename: 'preview.png', source: 'history', intermediate: true },
    { id: 'final', filename: 'image.png', source: 'history', intermediate: false },
  ];
  const client = {
    request: async (path: string) => {
      asked.push(path);
      return { items, next_cursor: 'more' };
    },
  };
  const listed = await new Function(
    'client',
    'jobId',
    `'use strict';
    let outputs = [], cursor = null, nextCursor = null, pageNumber = 1;
    ${outputsCode}
    return loadOutputs(null, 1).then(() => ({ outputs, nextCursor }));`,
  )(client, 'job-1');
  assert.deepEqual(asked, ['/artifacts?limit=100&job_id=job-1']);
  assert.deepEqual(
    listed.outputs.map((artifact: { id: string }) => artifact.id),
    ['temp', 'final'],
  );
  assert.equal(listed.nextCursor, 'more');
});
