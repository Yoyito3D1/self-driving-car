import { test } from 'node:test';
import assert from 'node:assert/strict';
import { NeuralNetwork } from '../src/network.js';
import { mulberry32 } from '../src/traffic.js';
import { BRAIN_SHAPE } from '../src/car.js';

test('builds levels with the requested shape', () => {
  const net = new NeuralNetwork([6, 6, 4]);
  assert.deepEqual(NeuralNetwork.shape(net), [6, 6, 4]);
});

test('feedForward returns one on/off value per output', () => {
  const net = new NeuralNetwork([3, 5, 4], mulberry32(1));
  const out = NeuralNetwork.feedForward([0.2, 0.9, 0], net);
  assert.equal(out.length, 4);
  assert.ok(out.every((v) => v === 0 || v === 1));
});

test('same seed gives the same network and the same decisions', () => {
  const a = new NeuralNetwork([3, 4, 2], mulberry32(42));
  const b = new NeuralNetwork([3, 4, 2], mulberry32(42));
  assert.deepEqual(a, b);
  assert.deepEqual(NeuralNetwork.feedForward([1, 0, 0.5], a), NeuralNetwork.feedForward([1, 0, 0.5], b));
});

test('mutate(0) changes nothing, mutate(>0) changes weights', () => {
  const net = new NeuralNetwork([3, 4, 2], mulberry32(7));
  const before = JSON.stringify(net);
  NeuralNetwork.mutate(net, 0);
  assert.equal(JSON.stringify(net), before);
  NeuralNetwork.mutate(net, 0.5, mulberry32(8));
  assert.notEqual(JSON.stringify(net), before);
});

test('clone is a deep, independent copy that survives JSON', () => {
  const net = new NeuralNetwork([3, 4, 2], mulberry32(3));
  const copy = NeuralNetwork.clone(net);
  assert.deepEqual(copy.levels[0].weights, net.levels[0].weights);
  copy.levels[0].weights[0][0] = 123;
  assert.notEqual(net.levels[0].weights[0][0], 123);
  assert.ok(copy instanceof NeuralNetwork);
});

test('fromJSON rejects malformed data', () => {
  assert.throws(() => NeuralNetwork.fromJSON(null));
  assert.throws(() => NeuralNetwork.fromJSON({ levels: [null] }));
  assert.throws(() => NeuralNetwork.fromJSON({ levels: [{ biases: [0], weights: [['abc']] }] }), 'not a number');
  assert.throws(() => NeuralNetwork.fromJSON({ levels: [{ biases: [0], weights: [[Infinity]] }] }), 'not finite');
  assert.throws(() => NeuralNetwork.fromJSON(JSON.parse('{"levels":[{"biases":[1e999],"weights":[[0]]}]}')), 'overflows to Infinity');
  assert.throws(() => NeuralNetwork.fromJSON({ levels: [{ biases: [0, 0], weights: [[1]] }] }));
});

test('crossover takes every weight and bias from one parent or the other', () => {
  const a = new NeuralNetwork(BRAIN_SHAPE, mulberry32(1));
  const b = new NeuralNetwork(BRAIN_SHAPE, mulberry32(2));
  const child = NeuralNetwork.crossover(a, b, mulberry32(3));
  assert.deepEqual(NeuralNetwork.shape(child), BRAIN_SHAPE);
  let fromA = 0;
  let fromB = 0;
  child.levels.forEach((level, l) => {
    const pick = (value, va, vb) => {
      assert.ok(value === va || value === vb, 'every value comes from a parent');
      if (value === va) fromA++;
      else fromB++;
    };
    level.biases.forEach((v, i) => pick(v, a.levels[l].biases[i], b.levels[l].biases[i]));
    level.weights.forEach((row, j) => row.forEach((v, i) => pick(v, a.levels[l].weights[j][i], b.levels[l].weights[j][i])));
  });
  assert.ok(fromA > 10 && fromB > 10, `roughly half from each (${fromA} / ${fromB})`);
  assert.notEqual(child.levels[0].weights, a.levels[0].weights, 'the child is a new network, not a parent');
});

test('crossover with rng always low takes everything from the second parent, always high from the first', () => {
  const a = new NeuralNetwork(BRAIN_SHAPE, mulberry32(1));
  const b = new NeuralNetwork(BRAIN_SHAPE, mulberry32(2));
  assert.deepEqual(NeuralNetwork.crossover(a, b, () => 0).levels[1].weights, b.levels[1].weights);
  assert.deepEqual(NeuralNetwork.crossover(a, b, () => 0.99).levels[1].weights, a.levels[1].weights);
});

test('crossover refuses parents of different shapes', () => {
  assert.throws(() => NeuralNetwork.crossover(new NeuralNetwork([6, 6, 4]), new NeuralNetwork([6, 5, 4])));
});
