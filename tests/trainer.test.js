import { test } from 'node:test';
import assert from 'node:assert/strict';
import { train } from '../src/trainer.js';
import { mulberry32 } from '../src/traffic.js';

const small = { population: 20, mutation: 0.15, seed: 7834 };

test('runs the requested generations and reports each one', () => {
  const reports = [];
  const result = train({ ...small, generations: 4, rng: mulberry32(1), onGeneration: (r) => reports.push(r) });
  assert.equal(reports.length, 4);
  assert.deepEqual(reports.map((r) => r.generation), [1, 2, 3, 4]);
  assert.equal(result.generation, 4);
  assert.ok(result.brain, 'returns the best brain');
  for (const r of reports) {
    assert.equal(typeof r.best, 'number');
    assert.ok(r.average >= 0 && r.average <= r.best, 'the average distance is at most the best');
    assert.ok(r.overtaken >= 0 && r.overtaken <= r.traffic);
  }
});

test('the record never goes down on the same track', () => {
  const records = [];
  train({ ...small, generations: 6, rng: mulberry32(2), onGeneration: (r) => records.push(r.record) });
  for (let i = 1; i < records.length; i++) assert.ok(records[i] >= records[i - 1], `record dropped: ${records}`);
});

test('same settings and rng give the same training', () => {
  const run = () => train({ ...small, generations: 3, rng: mulberry32(3) }).record;
  assert.equal(run(), run());
});

test('resuming continues the generation count and starts from the given brain', () => {
  const first = train({ ...small, generations: 2, rng: mulberry32(4) });
  const reports = [];
  const second = train({
    ...small,
    generations: 2,
    brain: first.brain,
    record: first.record,
    startGeneration: first.generation + 1,
    rng: mulberry32(5),
    onGeneration: (r) => reports.push(r),
  });
  assert.deepEqual(reports.map((r) => r.generation), [3, 4]);
  assert.ok(reports[0].best >= first.record, 'the elite reproduces the resumed record');
  assert.equal(second.generation, 4);
});

test('stops early once the requested number of tracks is cleared', () => {
  // Very short tracks (1 row of traffic) so random brains clear them quickly.
  const reports = [];
  const result = train({ ...small, rows: 1, tracks: 2, generations: 60, rng: mulberry32(6), onGeneration: (r) => reports.push(r) });
  assert.equal(result.tracksCleared, 2);
  assert.ok(result.generation < 60, `took ${result.generation} generations`);
  const cleared = reports.filter((r) => r.cleared);
  assert.equal(cleared.length, 2);
  assert.notEqual(cleared[0].trackSeed, cleared[1].trackSeed, 'moves to a new track after clearing one');
});
