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
