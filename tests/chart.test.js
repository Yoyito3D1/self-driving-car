import { test } from 'node:test';
import assert from 'node:assert/strict';
import { drawProgressChart, entryIndexAt, niceMax } from '../src/chart.js';

test('niceMax rounds the axis up to 1, 2 or 5 × 10ⁿ', () => {
  assert.equal(niceMax(0), 1);
  assert.equal(niceMax(7), 10);
  assert.equal(niceMax(130), 200);
  assert.equal(niceMax(420), 500);
  assert.equal(niceMax(1000), 1000);
});

test('entryIndexAt finds the generation nearest to the mouse', () => {
  const history = [10, 11, 12, 13, 14].map((generation) => ({ generation, best: 1, average: 1, cleared: false, trackSeed: 1 }));
  const width = 394; // plot area from x = 44 to x = 344
  assert.equal(entryIndexAt([], 100, width), -1);
  assert.equal(entryIndexAt(history, 0, width), 0);
  assert.equal(entryIndexAt(history, 194, width), 2);
  assert.equal(entryIndexAt(history, 1000, width), 4);
});

test('the chart draws an empty history and a full one without throwing', () => {
  const calls = [];
  const ctx = new Proxy({}, { get: (target, key) => (key in target ? target[key] : () => calls.push(key)), set: (t, k, v) => ((t[k] = v), true) });
  drawProgressChart(ctx, [], 300, 140);
  const history = [
    { generation: 1, best: 500, average: 100, cleared: false, trackSeed: 1 },
    { generation: 2, best: 900, average: 300, cleared: true, trackSeed: 1 },
  ];
  drawProgressChart(ctx, history, 300, 140, { hover: 1 });
  assert.ok(calls.includes('stroke'));
});
