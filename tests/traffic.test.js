import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateTrafficLayout } from '../src/traffic.js';

test('the same seed always produces the same traffic', () => {
  assert.deepEqual(generateTrafficLayout({ seed: 99 }), generateTrafficLayout({ seed: 99 }));
  assert.notDeepEqual(generateTrafficLayout({ seed: 99 }), generateTrafficLayout({ seed: 100 }));
});

test('every row leaves at least one lane free and rows go up the road', () => {
  for (let seed = 0; seed < 50; seed++) {
    const cars = generateTrafficLayout({ seed, laneCount: 3, rows: 30 });
    const rows = Map.groupBy(cars, (c) => c.row);
    assert.equal(rows.size, 30);
    let lastY = Infinity;
    for (const [, rowCars] of rows) {
      const lanes = new Set(rowCars.map((c) => c.lane));
      assert.ok(lanes.size >= 1 && lanes.size <= 2, 'a row blocks 1 or 2 lanes');
      const y = Math.max(...rowCars.map((c) => c.y));
      assert.ok(y < lastY, 'each row is further ahead than the previous one');
      lastY = Math.min(...rowCars.map((c) => c.y));
    }
  }
});
