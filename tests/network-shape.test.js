// Configurable sensors and hidden layers (issue #13).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  BRAIN_SHAPE,
  Car,
  DEFAULT_ARCHITECTURE,
  brainFits,
  brainShape,
  parseArchitecture,
  parseHiddenLayers,
} from '../src/car.js';
import { Simulation } from '../src/simulation.js';
import { createPopulation } from '../src/evolution.js';
import { train } from '../src/trainer.js';
import { benchmark } from '../src/benchmark.js';
import { NeuralNetwork } from '../src/network.js';
import { needsPretrained, parseState, readBrainFile, serializeState } from '../src/storage.js';
import { mulberry32 } from '../src/traffic.js';

const WIDE = { rays: 15, rayLength: 200, raySpread: 150, hidden: [8, 6] };

test('the default architecture is the network the demo brain was trained with', () => {
  assert.deepEqual(DEFAULT_ARCHITECTURE, { rays: 5, rayLength: 160, raySpread: 90, hidden: [6] });
  assert.deepEqual(brainShape(DEFAULT_ARCHITECTURE), [6, 6, 4]);
  assert.deepEqual(BRAIN_SHAPE, [6, 6, 4]);
});

test('brainShape: one input per ray plus speed, the hidden layers, then 4 controls', () => {
  assert.deepEqual(brainShape(WIDE), [16, 8, 6, 4]);
  assert.equal(brainFits(new NeuralNetwork([16, 8, 6, 4]), WIDE), true);
  assert.equal(brainFits(new NeuralNetwork(BRAIN_SHAPE), WIDE), false);
  assert.equal(brainFits(new NeuralNetwork(BRAIN_SHAPE)), true, 'default architecture');
});

test('parseArchitecture accepts sensible values and refuses the rest', () => {
  assert.deepEqual(parseArchitecture(WIDE), WIDE);
  assert.deepEqual(parseArchitecture({ ...DEFAULT_ARCHITECTURE }), DEFAULT_ARCHITECTURE);
  for (const bad of [
    null,
    'wide',
    { ...WIDE, rays: 2 },
    { ...WIDE, rays: 16 },
    { ...WIDE, rays: 5.5 },
    { ...WIDE, rayLength: 10 },
    { ...WIDE, rayLength: 1000 },
    { ...WIDE, raySpread: 0 },
    { ...WIDE, raySpread: 400 },
    { ...WIDE, hidden: [] },
    { ...WIDE, hidden: [8, 8, 8, 8] },
    { ...WIDE, hidden: [0] },
    { ...WIDE, hidden: [100] },
    { ...WIDE, hidden: '8,6' },
  ]) {
    assert.equal(parseArchitecture(bad), null, JSON.stringify(bad));
  }
});

test('parseHiddenLayers reads what a visitor types, like "6" or "8, 6"', () => {
  assert.deepEqual(parseHiddenLayers('6'), [6]);
  assert.deepEqual(parseHiddenLayers(' 8, 6 '), [8, 6]);
  assert.deepEqual(parseHiddenLayers('8 6'), [8, 6]);
  for (const bad of ['', 'six', '8,,6', '8.5', '-3', '8,6,4,2', '40']) assert.equal(parseHiddenLayers(bad), null, bad);
});

test('a car gets its sensor from the architecture', () => {
  const car = new Car(0, 0, 30, 50, { architecture: WIDE });
  assert.equal(car.sensor.rayCount, 15);
  assert.equal(car.sensor.rayLength, 200);
  assert.ok(Math.abs(car.sensor.raySpread - (150 * Math.PI) / 180) < 1e-12);
  assert.deepEqual(NeuralNetwork.shape(car.brain), [16, 8, 6, 4]);
});

test('createPopulation: random brains take the requested shape, newcomers take the parent shape', () => {
  const random = createPopulation({ shape: [16, 8, 6, 4], population: 4, rng: mulberry32(1) });
  assert.ok(random.every((b) => NeuralNetwork.shape(b).join() === '16,8,6,4'));
  const parent = new NeuralNetwork([10, 5, 4], mulberry32(2));
  const next = createPopulation({ brain: parent, population: 20, randomShare: 0.2, rng: mulberry32(3) });
  assert.ok(next.every((b) => NeuralNetwork.shape(b).join() === '10,5,4'));
});

test('a run with another architecture works and stays deterministic', () => {
  const run = () => {
    const sim = new Simulation({ population: 20, trackSeed: 7834, architecture: WIDE, rng: mulberry32(4) });
    while (!sim.step());
    return sim;
  };
  const sim = run();
  assert.ok(sim.cars.every((c) => NeuralNetwork.shape(c.brain).join() === '16,8,6,4'));
  assert.ok(sim.cars.every((c) => c.sensor.readings.length === 15));
  assert.deepEqual(run().cars.map((c) => c.fitness), sim.cars.map((c) => c.fitness));
});

test('a brain that does not fit the architecture is refused instead of crashing mid-run', () => {
  assert.throws(() => new Simulation({ brain: new NeuralNetwork(BRAIN_SHAPE), architecture: WIDE }), /does not fit/);
});

test('the trainer and the benchmark use the architecture', () => {
  const { brain } = train({ population: 10, generations: 2, seed: 7834, architecture: WIDE, rng: mulberry32(5) });
  assert.deepEqual(NeuralNetwork.shape(brain), [16, 8, 6, 4]);
  const score = benchmark(brain, { tracks: 2, architecture: WIDE });
  assert.equal(score.results.length, 2);
});

test('the architecture is saved with the brain; old saves are the default architecture', () => {
  const brain = new NeuralNetwork([16, 8, 6, 4], mulberry32(6));
  const state = parseState(JSON.parse(serializeState({ brain, fitness: 1, generation: 2, trackSeed: 3, architecture: WIDE })));
  assert.deepEqual(state.architecture, WIDE);
  assert.deepEqual(parseState({ brain: new NeuralNetwork(BRAIN_SHAPE), fitness: 1 }).architecture, DEFAULT_ARCHITECTURE);
  assert.equal(parseState({ brain, fitness: 1, architecture: { ...WIDE, rays: 99 } }), null, 'nonsense architecture');
});

test('needsPretrained: a brain that fits its own architecture is kept, whatever the architecture', () => {
  assert.equal(needsPretrained({ brain: new NeuralNetwork([16, 8, 6, 4]), architecture: WIDE }), false);
  assert.equal(needsPretrained({ brain: new NeuralNetwork(BRAIN_SHAPE), architecture: WIDE }), true, 'mismatch');
});

test('readBrainFile accepts a brain with another architecture and refuses one that does not match its own', () => {
  const brain = new NeuralNetwork([16, 8, 6, 4], mulberry32(7));
  const ok = readBrainFile(serializeState({ brain, fitness: 0, generation: 5, trackSeed: 1, architecture: WIDE }));
  assert.deepEqual(ok.state.architecture, WIDE);
  const wrong = readBrainFile(serializeState({ brain, fitness: 0, generation: 5, trackSeed: 1 }));
  assert.match(wrong.error, /16 → 8 → 6 → 4/);
  assert.match(wrong.error, /6 → 6 → 4/);
});

test('parseArchitecture refuses wrong types, missing keys and a spread where rays would overlap', () => {
  for (const bad of [
    { ...WIDE, rays: NaN },
    { ...WIDE, rays: '5' },
    { ...WIDE, rayLength: Infinity },
    { ...WIDE, hidden: [6.5] },
    { ...WIDE, hidden: [null] },
    { rays: 5, rayLength: 160, raySpread: 90 },
    { ...WIDE, raySpread: 360 }, // the first and last rays would point the same way
  ]) {
    assert.equal(parseArchitecture(bad), null, JSON.stringify(bad));
  }
  assert.deepEqual(parseArchitecture({ ...WIDE, raySpread: 270 }).raySpread, 270);
});

test('an old save (no architecture) whose brain is not the default network starts from the pre-trained brain', () => {
  const state = parseState({ brain: new NeuralNetwork([16, 8, 6, 4]), fitness: 5 });
  assert.equal(needsPretrained(state), true);
});

test('readBrainFile says why a brain with unsupported sensors or layers is refused', () => {
  const brain = new NeuralNetwork([21, 6, 4], mulberry32(8));
  const { error } = readBrainFile(JSON.stringify({ brain, fitness: 0, architecture: { ...DEFAULT_ARCHITECTURE, rays: 20 } }));
  assert.match(error, /sensors and layers/);
});

test('a brain whose layers do not connect is refused, even if its overall shape looks right', () => {
  const good = JSON.parse(JSON.stringify(new NeuralNetwork([6, 5, 4], mulberry32(9))));
  good.levels[1].weights = good.levels[1].weights.slice(0, 3); // level 1 now takes 3 inputs, level 0 gives 5
  assert.throws(() => NeuralNetwork.fromJSON(good), /connect/);
});
