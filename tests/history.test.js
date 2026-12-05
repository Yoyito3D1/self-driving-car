import { test } from 'node:test';
import assert from 'node:assert/strict';
import { addEntry, generationStats, parseHistory, HISTORY_LIMIT } from '../src/history.js';

test('generationStats gives the best and the average distance of a generation', () => {
  assert.deepEqual(generationStats([100, 300, 200]), { best: 300, average: 200 });
  assert.deepEqual(generationStats([50]), { best: 50, average: 50 });
});

test('generationStats of an empty generation is zero, not NaN', () => {
  assert.deepEqual(generationStats([]), { best: 0, average: 0 });
});

test('addEntry appends without changing the old history', () => {
  const old = [{ generation: 1, best: 10, average: 5, cleared: false, trackSeed: 3 }];
  const entry = { generation: 2, best: 20, average: 8, cleared: true, trackSeed: 3 };
  const history = addEntry(old, entry);
  assert.equal(old.length, 1);
  assert.deepEqual(history, [...old, entry]);
});

test('addEntry keeps only the most recent generations', () => {
  let history = [];
  for (let g = 1; g <= HISTORY_LIMIT + 50; g++) {
    history = addEntry(history, { generation: g, best: g, average: g / 2, cleared: false, trackSeed: 1 });
  }
  assert.equal(history.length, HISTORY_LIMIT);
  assert.equal(history[0].generation, 51);
  assert.equal(history.at(-1).generation, HISTORY_LIMIT + 50);
  assert.equal(addEntry([], { generation: 1, best: 1, average: 1, cleared: false, trackSeed: 1 }, 0).length, 0);
});

test('parseHistory keeps valid entries and drops broken ones', () => {
  const good = { generation: 4, best: 120, average: 40, cleared: true, trackSeed: 9 };
  assert.deepEqual(parseHistory([good, null, { generation: 'x' }, { generation: 5, best: NaN, average: 1 }]), [good]);
  assert.deepEqual(parseHistory([{ ...good, best: -1 }, { ...good, average: Infinity }]), []);
  assert.deepEqual(parseHistory(undefined), []);
  assert.deepEqual(parseHistory('nope'), []);
});

test('parseHistory caps a long saved history', () => {
  const long = Array.from({ length: HISTORY_LIMIT + 10 }, (_, i) => ({
    generation: i + 1,
    best: i,
    average: i,
    cleared: false,
    trackSeed: 1,
  }));
  const history = parseHistory(long);
  assert.equal(history.length, HISTORY_LIMIT);
  assert.equal(history[0].generation, 11);
});
