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

test('the chart history is saved with the brain', () => {
  const history = [{ generation: 1, best: 300, average: 90, cleared: false, trackSeed: 42 }];
  const state = parseState(JSON.parse(serializeState({ brain: null, fitness: 0, generation: 2, trackSeed: 42, history })));
  assert.deepEqual(state.history, history);
});

test('a state saved before the chart existed has an empty history', () => {
  const state = parseState(JSON.parse(serializeState({ brain: null, fitness: 0, generation: 1, trackSeed: 5 })));
  assert.deepEqual(state.history, []);
});

test('nonsense numbers in a saved state fall back to safe values', () => {
  const state = parseState({ brain: null, fitness: -5, generation: 2.5, trackSeed: 1 });
  assert.equal(state.fitness, 0);
  assert.equal(state.generation, 1);
  assert.equal(parseState(JSON.parse('{"brain":null,"fitness":1e999,"generation":1e999}')).generation, 1);
});

test('a state without a brain is valid', () => {
  const state = parseState(JSON.parse(serializeState({ brain: null, fitness: 0, generation: 1, trackSeed: 5 })));
  assert.equal(state.brain, null);
});

test('broken data gives null instead of throwing', () => {
  assert.equal(parseState(null), null);
  assert.equal(parseState({ brain: { levels: 'nope' } }), null);
});

test('brainFitsCurrentNetwork checks the network shape', async () => {
  const { brainFitsCurrentNetwork } = await import('../src/storage.js');
  assert.equal(brainFitsCurrentNetwork(new NeuralNetwork(BRAIN_SHAPE)), true);
  assert.equal(brainFitsCurrentNetwork(new NeuralNetwork([3, 4, 4])), false);
});

test('needsPretrained: first visit, broken data or an old network start from the pre-trained brain', async () => {
  const { needsPretrained } = await import('../src/storage.js');
  assert.equal(needsPretrained(null), true, 'nothing saved, or unreadable');
  assert.equal(needsPretrained({ brain: new NeuralNetwork([3, 4, 4]), fitness: 0 }), true, 'brain from an older network');
  assert.equal(needsPretrained({ brain: new NeuralNetwork(BRAIN_SHAPE), fitness: 0 }), false, 'own trained brain');
  assert.equal(needsPretrained({ brain: null, fitness: 0 }), false, 'chose random with "Reset brain"');
});

test('brainFileName names an export after its generation and track', async () => {
  const { brainFileName } = await import('../src/storage.js');
  assert.equal(brainFileName({ generation: 251, trackSeed: 2010 }), 'brain-gen250-track2010.json');
  assert.equal(brainFileName({ generation: 1, trackSeed: null }), 'brain-gen0.json');
});

test('readBrainFile accepts an exported brain and keeps its history', async () => {
  const { readBrainFile } = await import('../src/storage.js');
  const brain = new NeuralNetwork(BRAIN_SHAPE, mulberry32(3));
  const history = [{ generation: 7, best: 900, average: 120, cleared: true, trackSeed: 42 }];
  const { state, error } = readBrainFile(serializeState({ brain, fitness: 900, generation: 8, trackSeed: 42, history }));
  assert.equal(error, undefined);
  assert.deepEqual(state.brain.levels[1].weights, brain.levels[1].weights);
  assert.equal(state.generation, 8);
  assert.equal(state.trackSeed, 42);
  assert.deepEqual(state.history, history);
});

test('readBrainFile explains what is wrong with a bad file instead of throwing', async () => {
  const { readBrainFile } = await import('../src/storage.js');
  assert.match(readBrainFile('not json {').error, /not a JSON file/i);
  assert.match(readBrainFile('[1, 2, 3]').error, /not a brain file/i);
  assert.match(readBrainFile(JSON.stringify({ brain: { levels: 'nope' } })).error, /not a brain file/i);
  assert.match(readBrainFile(serializeState({ brain: null, fitness: 0, generation: 1, trackSeed: 1 })).error, /no brain/i);
  const old = serializeState({ brain: new NeuralNetwork([3, 4, 4]), fitness: 0, generation: 1, trackSeed: 1 });
  assert.match(readBrainFile(old).error, /3 → 4 → 4.*6 → 6 → 4/);
});
