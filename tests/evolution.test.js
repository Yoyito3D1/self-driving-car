import { test } from 'node:test';
import assert from 'node:assert/strict';
import { adaptiveMutation, chooseParent, createPopulation } from '../src/evolution.js';
import { train } from '../src/trainer.js';
import { NeuralNetwork } from '../src/network.js';
import { BRAIN_SHAPE } from '../src/car.js';
import { mulberry32 } from '../src/traffic.js';

const opts = { patience: 5, factor: 1.5, max: 0.5 };
const close = (a, b) => Math.abs(a - b) < 1e-9;

test('adaptive mutation stays at the base rate while training improves', () => {
  for (let stagnation = 0; stagnation < 5; stagnation++) {
    assert.equal(adaptiveMutation(0.15, stagnation, opts), 0.15);
  }
});

test('adaptive mutation grows by the factor every `patience` generations without progress', () => {
  assert.ok(close(adaptiveMutation(0.15, 5, opts), 0.225));
  assert.ok(close(adaptiveMutation(0.15, 9, opts), 0.225));
  assert.ok(close(adaptiveMutation(0.15, 10, opts), 0.3375));
});

test('adaptive mutation is capped, and never goes below the base rate', () => {
  assert.equal(adaptiveMutation(0.15, 100, opts), 0.5);
  assert.equal(adaptiveMutation(0.6, 100, opts), 0.6, 'a base above the cap is left alone');
});

test('chooseParent counts generations without progress', () => {
  const parent = { brain: new NeuralNetwork(BRAIN_SHAPE), record: 500, stagnation: 3 };
  const same = { brain: new NeuralNetwork(BRAIN_SHAPE), fitness: 500 };
  const worse = { brain: new NeuralNetwork(BRAIN_SHAPE), fitness: 100 };
  const better = { brain: new NeuralNetwork(BRAIN_SHAPE), fitness: 501 };
  assert.equal(chooseParent(parent, same).stagnation, 4, 'matching the record is not progress');
  assert.equal(chooseParent(parent, worse).stagnation, 4);
  assert.equal(chooseParent(parent, better).stagnation, 0);
  assert.equal(chooseParent({ brain: null, record: 0 }, worse).stagnation, 0, 'the first brain counts as progress');
});

test('createPopulation keeps the parent first and adds random newcomers at the end', () => {
  const parent = new NeuralNetwork(BRAIN_SHAPE, mulberry32(1));
  const brains = createPopulation({ brain: parent, population: 20, mutation: 0, randomShare: 0.1, rng: mulberry32(2) });
  assert.equal(brains.length, 20);
  const sameAsParent = (b) => JSON.stringify(b) === JSON.stringify(parent);
  assert.ok(brains.slice(0, 18).every(sameAsParent), 'with mutation 0 the first 18 are copies of the parent');
  assert.ok(brains.slice(18).every((b) => !sameAsParent(b)), 'the last 2 (10%) are random');
  assert.notEqual(brains[0], parent, 'copies, not the same object');
});

test('the elite is never replaced by a newcomer, even in tiny populations', () => {
  const parent = new NeuralNetwork(BRAIN_SHAPE, mulberry32(1));
  const [only] = createPopulation({ brain: parent, population: 1, mutation: 0, randomShare: 0.5, rng: mulberry32(2) });
  assert.equal(JSON.stringify(only), JSON.stringify(parent));
});

/** A brain that never moves, so training can't improve and stagnation grows. */
function idleBrain() {
  const brain = new NeuralNetwork(BRAIN_SHAPE, () => 0.5);
  for (const level of brain.levels) level.biases.fill(-1);
  return brain;
}

test('the trainer raises the mutation rate when stuck, and only when adaptive', () => {
  const run = (adaptive) => {
    const rates = [];
    train({
      brain: idleBrain(),
      population: 4,
      generations: 17,
      mutation: 0.001,
      randomShare: 0,
      adaptive,
      seed: 7834,
      rng: mulberry32(1),
      onGeneration: (r) => rates.push(r.mutation),
    });
    return rates;
  };
  const adaptive = run(true);
  // Default patience is 15: generations 1–15 use the base rate, generation 16 the first boost.
  assert.deepEqual(adaptive.slice(0, 15), Array(15).fill(0.001));
  assert.ok(close(adaptive[15], 0.0015), `generation 16 uses ${adaptive[15]}`);
  assert.deepEqual(run(false), Array(17).fill(0.001));
});

const brainsFrom = (...seeds) => seeds.map((s) => new NeuralNetwork(BRAIN_SHAPE, mulberry32(s)));
const weightsOf = (brains) => brains.map((b) => JSON.stringify(b.levels));

test('parentPool: the elite first, then the best of the generation, up to K', async () => {
  const { parentPool } = await import('../src/evolution.js');
  const [elite, b1, b2, b3] = brainsFrom(1, 2, 3, 4);
  const brains = [elite, b1, b2, b3];
  const fitness = [500, 900, 100, 700];
  assert.deepEqual(parentPool({ elite, brains, fitness, k: 3 }), [elite, b1, b3]);
  assert.deepEqual(parentPool({ elite, brains, fitness, k: 1 }), [elite]);
  assert.deepEqual(parentPool({ elite, brains, fitness, k: 10 }), [elite, b1, b3, b2]);
  assert.deepEqual(parentPool({ elite: null, brains, fitness, k: 2 }), [b1, b3], 'first generation: no elite yet');
  assert.deepEqual(parentPool({ elite, brains, fitness: [500, 500, 100, 700], k: 3 }), [elite, b3, b1], 'ties keep car order');
});

test('parentPool: a copy of the elite (car 0 when the record was not matched) is not a second parent', async () => {
  const { parentPool } = await import('../src/evolution.js');
  const [elite, b1, b2] = brainsFrom(1, 2, 3);
  const brains = [NeuralNetwork.clone(elite), b1, b2];
  const pool = parentPool({ elite, brains, fitness: [800, 300, 600], k: 3 });
  assert.deepEqual(pool, [elite, b2, b1]);
  assert.equal(pool[0], elite);
});

test('with one parent, createPopulation is exactly the old single-parent algorithm', () => {
  const [brain] = brainsFrom(7);
  const old = createPopulation({ brain, population: 12, mutation: 0.2, randomShare: 0.2, rng: mulberry32(9) });
  for (const crossover of [false, true]) {
    const now = createPopulation({ brain, parents: [brain], crossover, population: 12, mutation: 0.2, randomShare: 0.2, rng: mulberry32(9) });
    assert.deepEqual(weightsOf(now), weightsOf(old), `crossover ${crossover}`);
  }
});

test('with several parents, every child comes from one of them (no crossover)', () => {
  const parents = brainsFrom(1, 2, 3);
  const brains = createPopulation({ brain: parents[0], parents, population: 40, mutation: 0, rng: mulberry32(4) });
  const allowed = new Set(weightsOf(parents));
  assert.equal(JSON.stringify(brains[0].levels), JSON.stringify(parents[0].levels), 'elite first, unchanged');
  assert.ok(weightsOf(brains).every((w) => allowed.has(w)));
  assert.ok(new Set(weightsOf(brains)).size > 1, 'more than one parent is used');
});

test('with crossover, children mix the values of their parents', () => {
  const parents = brainsFrom(1, 2);
  const brains = createPopulation({ brain: parents[0], parents, crossover: true, population: 20, mutation: 0, rng: mulberry32(5) });
  const values = (b) => b.levels.flatMap((l) => [...l.biases, ...l.weights.flat()]);
  const [pa, pb] = parents.map(values);
  const mixed = brains.slice(1).filter((child) => {
    const v = values(child);
    assert.ok(v.every((x, i) => x === pa[i] || x === pb[i]), 'every value from a parent');
    return v.some((x, i) => x !== pa[i]) && v.some((x, i) => x !== pb[i]);
  });
  assert.ok(mixed.length > 0, 'some children are a mix of both parents');
});

test('the trainer with K = 1 gives exactly the pinned training, with or without crossover', () => {
  const run = (extra) => {
    const reports = [];
    train({ population: 20, mutation: 0.15, seed: 7834, generations: 4, rng: mulberry32(3), onGeneration: (r) => reports.push(r.best), ...extra });
    return reports;
  };
  // Recorded with the one-parent trainer before top-K existed (commit 393fc85); re-recorded for #19, whose traffic
  // offsets change the track: from then on it pins the K = 1 trainer on the new tracks.
  const before = [877.0999999999997, 884.299999999999, 924.1500000000013, 924.1500000000013];
  assert.deepEqual(run({ parents: 1, crossover: false }), before);
  assert.deepEqual(run({ parents: 1, crossover: true }), before, 'crossover needs two parents, so it changes nothing');
});

test('with top-K and crossover, the record still never goes down', () => {
  const records = [];
  train({ population: 20, mutation: 0.15, seed: 7834, generations: 6, parents: 5, crossover: true, rng: mulberry32(8), onGeneration: (r) => records.push(r.record) });
  for (let i = 1; i < records.length; i++) assert.ok(records[i] >= records[i - 1], `generation ${i + 1}`);
});
