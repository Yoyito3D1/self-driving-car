import { test } from 'node:test';
import assert from 'node:assert/strict';
import { clamp, getIntersection, lerp, polysIntersect } from '../src/utils.js';

const p = (x, y) => ({ x, y });

test('lerp and clamp', () => {
  assert.equal(lerp(0, 10, 0.25), 2.5);
  assert.equal(clamp(5, 0, 3), 3);
  assert.equal(clamp(-1, 0, 3), 0);
});

test('getIntersection finds the crossing point and offset along the first segment', () => {
  const hit = getIntersection(p(0, 0), p(10, 10), p(0, 10), p(10, 0));
  assert.deepEqual(hit, { x: 5, y: 5, offset: 0.5 });
});

test('getIntersection returns null for parallel or non-touching segments', () => {
  assert.equal(getIntersection(p(0, 0), p(10, 0), p(0, 5), p(10, 5)), null);
  assert.equal(getIntersection(p(0, 0), p(1, 1), p(5, 0), p(6, -1)), null);
});

test('polysIntersect detects overlapping squares only', () => {
  const square = (x, y) => [p(x, y), p(x + 2, y), p(x + 2, y + 2), p(x, y + 2)];
  assert.equal(polysIntersect(square(0, 0), square(1, 1)), true);
  assert.equal(polysIntersect(square(0, 0), square(5, 5)), false);
});
