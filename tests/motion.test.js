// Motion inputs: how fast each sensor reading is closing (issue #18).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Car, DEFAULT_ARCHITECTURE, brainFits, brainShape, motionInputs, parseArchitecture } from '../src/car.js';
import { Simulation } from '../src/simulation.js';
import { train } from '../src/trainer.js';
import { NeuralNetwork } from '../src/network.js';
import { parseState, serializeState } from '../src/storage.js';
import { mulberry32 } from '../src/traffic.js';

const MOTION = { ...DEFAULT_ARCHITECTURE, hidden: [6], motion: true };

test('motion is optional in the architecture: off by default, true or false only', () => {
  assert.equal(DEFAULT_ARCHITECTURE.motion, undefined);
  assert.deepEqual(parseArchitecture(MOTION), MOTION);
  assert.deepEqual(parseArchitecture({ ...DEFAULT_ARCHITECTURE, motion: false }), parseArchitecture(DEFAULT_ARCHITECTURE));
  assert.equal(parseArchitecture({ ...DEFAULT_ARCHITECTURE, motion: 'yes' }), null);
  assert.equal(parseArchitecture({ ...DEFAULT_ARCHITECTURE, motion: 1 }), null);
});

test('with motion, every ray adds a second input: its closing speed', () => {
  assert.deepEqual(brainShape(MOTION), [11, 6, 4]);
  assert.deepEqual(brainShape(DEFAULT_ARCHITECTURE), [6, 6, 4]);
  assert.equal(brainFits(new NeuralNetwork([11, 6, 4]), MOTION), true);
  assert.equal(brainFits(new NeuralNetwork([6, 6, 4]), MOTION), false);
});

test('motionInputs: positive while a reading closes in, negative as it opens up, 0 without a hit both frames', () => {
  // Readings are closeness (1 - offset along the ray), or null for no hit; scale turns a change per frame into ±1.
  const closing = motionInputs([0.2, 0.5, null, 0.4, 0.1], [0.25, 0.45, 0.3, null, 0.9], 10);
  assert.ok(Math.abs(closing[0] - 0.5) < 1e-12, 'closer by 0.05 a frame');
  assert.ok(Math.abs(closing[1] + 0.5) < 1e-12, 'further by 0.05 a frame');
  assert.deepEqual(closing.slice(2), [0, 0, 1], 'a new hit or a lost one says nothing; big jumps are capped at 1');
  assert.deepEqual(motionInputs(null, [0.2, null], 10), [0, 0], 'first frame: nothing to compare with');
});

test('a car with motion inputs sees a slower car ahead closing in', () => {
  const car = new Car(100, 0, 30, 50, { architecture: MOTION, maxSpeed: 3.5 });
  const slow = new Car(100, -150, 30, 50, { type: 'dummy', maxSpeed: 1 });
  Object.assign(car.controls, { forward: true });
  car.type = 'keys'; // drive it by hand: always forward
  for (let i = 0; i < 30; i++) {
    slow.update([], []);
    car.update([], [slow]);
  }
  const rays = MOTION.rays;
  assert.equal(car.inputs.length, 2 * rays + 1);
  const centre = Math.floor(rays / 2);
  assert.ok(car.inputs[centre] > 0, 'the centre ray sees it');
  assert.ok(car.inputs[rays + centre] > 0, 'and sees it closing in');
  assert.equal(car.inputs.at(-1), car.speed / car.maxSpeed, 'speed is still the last input');
});

test('without motion the inputs are as before: one per ray, then speed', () => {
  const car = new Car(100, 0, 30, 50);
  car.update([], []);
  assert.equal(car.inputs.length, DEFAULT_ARCHITECTURE.rays + 1);
});

test('a motion run is deterministic, and trains', () => {
  const run = () => {
    const sim = new Simulation({ population: 20, trackSeed: 7834, architecture: MOTION, traffic: 'normal', rng: mulberry32(4) });
    while (!sim.step());
    return sim.cars.map((c) => c.fitness);
  };
  assert.deepEqual(run(), run());
  const { brain } = train({ population: 10, generations: 2, seed: 7834, architecture: MOTION, rng: mulberry32(5) });
  assert.deepEqual(NeuralNetwork.shape(brain), [11, 6, 4]);
});

test('motion is saved with the brain; old saves and the demo brain have none', () => {
  const brain = new NeuralNetwork([11, 6, 4], mulberry32(6));
  const state = parseState(JSON.parse(serializeState({ brain, fitness: 1, generation: 2, trackSeed: 3, architecture: MOTION })));
  assert.equal(state.architecture.motion, true);
  assert.equal(brainFits(state.brain, state.architecture), true);

  const demo = parseState(JSON.parse(readFileSync(new URL('../brains/pretrained.json', import.meta.url), 'utf8')));
  assert.equal(demo.architecture.motion, undefined);
  assert.equal(brainFits(demo.brain, demo.architecture), true);
});
