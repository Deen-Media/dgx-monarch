import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CHART_SECONDS,
  appendTelemetry,
  chartPath,
  slabReading,
  type MetricDefinition,
} from './telemetryHistory.ts';
const metric: MetricDefinition = {
  id: 'host.gpu.power',
  source: 'gpu.power_w',
  unit: 'W',
  name: 'Power',
  aggregation: 'none',
};
test('telemetry preserves nulls, rejects stale/out-of-order sampling and caps retention', () => {
  let history = appendTelemetry(
    [],
    {
      state: 'connected',
      sample: { t: 1, driver_host: { host: 'a', t: 1, gpu: { power_w: 10 } } },
    },
    [metric],
  );
  history = appendTelemetry(
    history,
    { state: 'connected', sample: { t: 2, driver_host: { host: 'a', t: 2 } } },
    [metric],
  );
  assert.deepEqual(history[0].points, [
    { time: 1, value: 10 },
    { time: 2, value: null },
  ]);
  assert.equal(appendTelemetry(history, { state: 'stale', sample: { t: 3 } }, [metric]), history);
  history = appendTelemetry(
    history,
    {
      state: 'connected',
      sample: { t: 3, driver_host: { host: 'a', t: 3, gpu: { power_w: 11 } } },
    },
    [metric],
    2,
  );
  assert.equal(history[0].points.length, 2);
  assert.match(chartPath(history[0].points), /^ M/);
  // A sample of the same moment again, and one that arrives late, add no point.
  for (const t of [3, 2.5]) {
    const late = { t, driver_host: { host: 'a', t, gpu: { power_w: 99 } } };
    const after = appendTelemetry(history, { state: 'connected', sample: late }, [metric]);
    assert.deepEqual(after[0].points, history[0].points, `t ${t} after 3`);
  }
});
test('rail rates use per-host counter delta and reset to unknown', () => {
  const rail = {
    ...metric,
    id: 'host.rail.rx',
    source: 'rails.*.rx_bytes',
    aggregation: 'per_host_per_rail_rate',
  };
  const sample = (t: number, value: number) => ({
    state: 'connected',
    sample: { t, driver_host: { host: 'a', t, rails_t: t, rails: { eth0: { rx_bytes: value } } } },
  });
  let history = appendTelemetry([], sample(1, 1e9), [rail]);
  history = appendTelemetry(history, sample(3, 5e9), [rail]);
  assert.equal(history[0].points.at(-1)?.value, 2);
  history = appendTelemetry(history, sample(4, 1), [rail]);
  assert.equal(history[0].points.at(-1)?.value, null);
});
test('sample times are bounded by the companion clock, not a browser clock behind the host', (t) => {
  const host = 1_792_522_000;
  t.mock.method(Date, 'now', () => (host - 30) * 1000);
  const sample = (time: number, observed?: number) => ({
    state: 'connected',
    ...(observed === undefined ? {} : { observed_at: observed }),
    sample: { t: time, driver_host: { host: 'a', t: time, gpu: { power_w: time - host } } },
  });
  let history = appendTelemetry([], sample(host, host + 0.2), [metric]);
  history = appendTelemetry(history, sample(host + 1.5, host + 1.7), [metric]);
  assert.deepEqual(
    history[0].points.map((point) => point.value),
    [0, 1.5],
    'a browser 30 s behind keeps every sample',
  );
  const future = appendTelemetry(history, sample(host + 3600, host + 3), [metric]);
  assert.equal(future, history, 'a sample far ahead of the companion clock is refused');
  history = appendTelemetry(history, sample(host + 3, host + 3.1), [metric]);
  assert.equal(history[0].points.at(-1)?.value, 3, 'later samples still arrive');
  assert.equal(
    appendTelemetry(history, sample(host + 4), [metric]),
    history,
    'without a companion time the browser clock still bounds samples',
  );
});
test('a Worker or rail clock ahead of the companion cannot block its later points', () => {
  // Review D14: the driver clock is valid, the Worker host and its rail counters run an hour ahead,
  // and then the Worker clock is corrected.
  const host = 1_792_522_000,
    ahead = 3600;
  const rail: MetricDefinition = {
    ...metric,
    id: 'host.rail.rx',
    source: 'rails.*.rx_bytes',
    aggregation: 'per_host_per_rail_rate',
  };
  const sample = (time: number, skew: number, bytes: number) => ({
    state: 'connected',
    observed_at: time + 0.1,
    sample: {
      t: time,
      driver_host: { host: 'head', t: time, gpu: { power_w: 100 } },
      workers: [
        {
          host: {
            host: 'sibling',
            t: time + skew,
            gpu: { power_w: time - host },
            rails_t: time + skew,
            rails: { rail0: { rx_bytes: bytes } },
          },
        },
      ],
    },
  });
  let history = appendTelemetry([], sample(host, 0, 0), [metric, rail]);
  history = appendTelemetry(history, sample(host + 1, ahead, 1e9), [metric, rail]);
  history = appendTelemetry(history, sample(host + 2, 0, 2e9), [metric, rail]);
  history = appendTelemetry(history, sample(host + 3, 0, 4e9), [metric, rail]);
  const series = (id: string) => history.find((row) => row.id === id)!.points;
  assert.deepEqual(
    series('sibling:host.gpu.power').map((point) => point.time - host),
    [0, 2, 3],
    'the future Worker point is refused and the corrected points arrive',
  );
  assert.deepEqual(
    series('sibling/rail0:host.rail.rx').map((point) => [point.time - host, point.value]),
    [
      [0, null],
      [2, 1],
      [3, 2],
    ],
    'a rail stamp ahead of the companion is refused and the rate spans the accepted points',
  );
  assert.deepEqual(
    series('head:host.gpu.power').map((point) => point.time - host),
    [0, 1, 2, 3],
    "the driver's own host keeps every sample",
  );
});
test('the slab chart records a known zero unless the Worker report could hide a slab', () => {
  const slab: MetricDefinition = {
    id: 'host.memory.slab',
    source: 'worker.memory.slab_gib',
    unit: 'GiB',
    name: 'Slab',
    aggregation: 'none',
    missing: 'slab_rule',
  };
  const resident = { patcher_class: 'ModelPatcher', model: 'sample-model' };
  const workers = [
    {
      host: { host: 'slab', t: 1 },
      memory: { ...resident, weight_residency: 'slab', slab_gib: 12 },
    },
    { host: { host: 'stock', t: 1 }, memory: { ...resident, weight_residency: 'cudaMalloc' } },
    { host: { host: 'idle', t: 1 }, memory: { safetensors_backend: 'pread' } },
    { host: { host: 'error', t: 1 }, memory_error: 'RuntimeError: memory detail failed' },
    { host: { host: 'silent', t: 1 } },
    { host: { host: 'hidden', t: 1 }, memory: { ...resident, weight_residency: 'slab' } },
    {
      host: { host: 'shared', t: 1 },
      memory: { ...resident, weight_residency: 'slab', slab_gib: 3 },
    },
  ];
  const history = appendTelemetry(
    [],
    {
      state: 'connected',
      sample: { t: 1, driver_host: { host: 'driver', t: 1 }, workers },
    },
    [slab],
  );
  const reading = (host: string) =>
    history.find((series) => series.host === host)?.points.at(-1)?.value;
  assert.equal(reading('slab'), 12);
  assert.equal(reading('stock'), 0);
  assert.equal(reading('idle'), 0);
  assert.equal(reading('driver'), 0);
  assert.equal(reading('error'), null);
  assert.equal(reading('silent'), null);
  assert.equal(reading('hidden'), null);
  // A driver box that also runs a Worker takes that Worker's reading, not a zero.
  const shared = appendTelemetry(
    [],
    {
      state: 'connected',
      sample: { t: 1, driver_host: { host: 'shared', t: 1 }, workers: [workers.at(-1)] },
    },
    [slab],
  );
  assert.deepEqual(shared[0].points, [{ time: 1, value: 3 }]);
  // Without the contract's rule a missing value stays unknown.
  const plain = appendTelemetry(
    [],
    { state: 'connected', sample: { t: 1, workers: [workers[1]] } },
    [{ ...slab, missing: 'unknown' }],
  );
  assert.equal(plain[0].points[0].value, null);
  assert.equal(slabReading({ memory: { slab_gib: -1 } }), 0);
  assert.equal(slabReading({ memory: { slab_gib: true } }), null);
  assert.equal(slabReading({ memory: { weight_residency: 3 } }), null);
});

test('a chart holds one hour, so readings from before a long pause go', () => {
  const at = (host: string, t: number) => ({
    state: 'connected',
    sample: { t, driver_host: { host, t, gpu: { power_w: 10 } } },
  });
  let history = appendTelemetry([], at('a', 1000), [metric]);
  history = appendTelemetry(history, at('a', 1000 + CHART_SECONDS), [metric]);
  assert.deepEqual(
    history[0].points.map((point) => point.time),
    [1000, 1000 + CHART_SECONDS],
  );
  // The tab was hidden for five hours.
  const later = 1000 + 5 * CHART_SECONDS;
  history = appendTelemetry(history, at('a', later), [metric]);
  assert.deepEqual(
    history[0].points.map((point) => point.time),
    [later],
  );
});

test('a Worker without readings of its host adds no host to the charts', () => {
  const workers = [
    { host: 'a', rank: 0, world: 2 }, // before setup, as actor/worker_status.py sends it
    { status_error: 'TimeoutError' }, // the driver's request to the Workers failed
  ];
  const driver_host = { host: 'a', t: 1, gpu: { power_w: 10 } };
  const read = (sample: Record<string, unknown>) =>
    appendTelemetry([], { state: 'connected', sample }, [metric]).map((series) => series.host);
  assert.deepEqual(read({ t: 1, driver_host, workers }), ['a']);
  // The driver's first refresh failed: it has no reading of its own box either.
  assert.deepEqual(read({ t: 1, workers: [], telemetry_error: 'TimeoutError' }), []);
});
