import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseState, serializeState } from '../src/storage.js';
import { NeuralNetwork } from '../src/network.js';
import { BRAIN_SHAPE } from '../src/car.js';
import { mulberry32 } from '../src/traffic.js';

test('a saved state round-trips through the storage format', () => {
  const brain = new NeuralNetwork(BRAIN_SHAPE, mulberry32(1));
  const text = serializeState({ brain, fitness: 1234, generation: 7, trackSeed: 42 });
  const state = parseState(JSON.parse(text));
  assert.equal(state.fitness, 1234);
  assert.equal(state.generation, 7);
  assert.equal(state.trackSeed, 42);
  assert.deepEqual(NeuralNetwork.shape(state.brain), BRAIN_SHAPE);
  assert.deepEqual(state.brain.levels[0].weights, brain.levels[0].weights);
});

test('a state without a brain is valid', () => {
  const state = parseState(JSON.parse(serializeState({ brain: null, fitness: 0, generation: 1, trackSeed: 5 })));
  assert.equal(state.brain, null);
});

test('broken data gives null instead of throwing', () => {
  assert.equal(parseState(null), null);
  assert.equal(parseState({ brain: { levels: 'nope' } }), null);
});
