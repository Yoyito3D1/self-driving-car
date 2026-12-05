import { test } from 'node:test';
import assert from 'node:assert/strict';
import { benchmark, benchmarkSeeds, isHeldOut } from '../src/benchmark.js';
import { train } from '../src/trainer.js';
import { NeuralNetwork } from '../src/network.js';
import { BRAIN_SHAPE } from '../src/car.js';
import { mulberry32 } from '../src/traffic.js';

const brain = () => new NeuralNetwork(BRAIN_SHAPE, mulberry32(9));

test('benchmark seeds are fixed, unique and held out from training', () => {
  const seeds = benchmarkSeeds(50);
  assert.equal(seeds.length, 50);
  assert.deepEqual(seeds, benchmarkSeeds(50));
  assert.equal(new Set(seeds).size, 50);
  assert.ok(seeds.every(isHeldOut));
  // The page and the trainer pick random seeds below 1e9, which are never held out.
  assert.equal(isHeldOut(0), false);
  assert.equal(isHeldOut(999_999_999), false);
});

test('benchmark is deterministic: same brain, same score', () => {
  const a = benchmark(brain(), { tracks: 5 });
  const b = benchmark(brain(), { tracks: 5 });
  assert.deepEqual(a, b);
  assert.equal(a.results.length, 5);
  assert.ok(a.clearedRate >= 0 && a.clearedRate <= 1);
  assert.ok(a.averageOvertaken >= 0 && a.averageOvertaken <= 1);
});

test('a brain that never moves scores zero', () => {
  const idle = new NeuralNetwork(BRAIN_SHAPE, () => 0.5);
  for (const level of idle.levels) level.biases.fill(-1);
  const score = benchmark(idle, { tracks: 3 });
  assert.equal(score.cleared, 0);
  assert.equal(score.averageOvertaken, 0);
});

test('training refuses held-out seeds', () => {
  const [heldOut] = benchmarkSeeds(1);
  assert.throws(() => train({ seed: heldOut, generations: 1, population: 2 }), /held out/);
  assert.throws(
    () => train({ seed: 999_999_999, tracksPerGeneration: 3, generations: 1, population: 2 }),
    /held out/,
    'a set of training tracks may not run into the held-out range',
  );
});

test('multi-track training scores every brain on several tracks', () => {
  const reports = [];
  const result = train({
    population: 12,
    generations: 4,
    seed: 100,
    tracksPerGeneration: 3,
    rng: mulberry32(1),
    onGeneration: (r) => reports.push(r),
  });
  assert.equal(reports.length, 4);
  assert.deepEqual(reports[0].seeds, [100, 101, 102]);
  for (let i = 1; i < reports.length; i++) assert.ok(reports[i].record >= reports[i - 1].record, 'record never drops');
  const again = train({ population: 12, generations: 4, seed: 100, tracksPerGeneration: 3, rng: mulberry32(1) });
  assert.equal(again.record, result.record);
});
