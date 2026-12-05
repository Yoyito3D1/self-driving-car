import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Simulation } from '../src/simulation.js';
import { chooseParent } from '../src/evolution.js';
import { NeuralNetwork } from '../src/network.js';
import { BRAIN_SHAPE } from '../src/car.js';
import { STALL_FRAMES } from '../src/config.js';
import { mulberry32 } from '../src/traffic.js';

const SEED = 7834;

function runToEnd(sim, maxFrames = 50000) {
  while (!sim.finished && sim.frame < maxFrames) sim.step();
  return sim;
}

/** A brain whose outputs are always 0: the car never moves. */
function idleBrain() {
  const brain = new NeuralNetwork(BRAIN_SHAPE, () => 0.5); // every weight and bias = 0
  for (const level of brain.levels) level.biases.fill(-1);
  return brain;
}

test('a training run with random brains ends on its own', () => {
  const sim = runToEnd(new Simulation({ population: 20, trackSeed: SEED, rng: mulberry32(1) }));
  assert.equal(sim.finished, true);
  assert.ok(sim.cars.every((c) => c.damaged) || sim.cleared);
});

test('same seed and same rng give exactly the same run', () => {
  const a = runToEnd(new Simulation({ population: 20, trackSeed: SEED, rng: mulberry32(5) }));
  const b = runToEnd(new Simulation({ population: 20, trackSeed: SEED, rng: mulberry32(5) }));
  assert.equal(a.frame, b.frame);
  assert.equal(a.bestCar().fitness, b.bestCar().fitness);
});

test('a car that does not move is taken out as stalled', () => {
  const sim = runToEnd(new Simulation({ mode: 'demo', trackSeed: SEED, brain: idleBrain() }));
  const car = sim.cars[0];
  assert.equal(car.deathReason, 'stalled');
  assert.ok(sim.frame <= STALL_FRAMES + 2, `ended at frame ${sim.frame}`);
});

test('elitism: the record never goes down across generations', () => {
  const rng = mulberry32(11);
  let parent = { brain: null, record: 0 };
  for (let generation = 0; generation < 6; generation++) {
    const sim = runToEnd(new Simulation({ population: 15, trackSeed: SEED, brain: parent.brain, rng }));
    if (parent.brain) {
      assert.ok(
        sim.bestCar().fitness >= parent.record,
        `generation ${generation}: best ${sim.bestCar().fitness} < record ${parent.record}`,
      );
    }
    parent = chooseParent(parent, sim.bestCar());
  }
});

test('chooseParent keeps the old brain when the new best is worse', () => {
  const old = { brain: idleBrain(), record: 500 };
  const worse = { brain: new NeuralNetwork(BRAIN_SHAPE), fitness: 300 };
  const better = { brain: new NeuralNetwork(BRAIN_SHAPE), fitness: 800 };
  assert.equal(chooseParent(old, worse).brain, old.brain);
  assert.equal(chooseParent(old, worse).record, 500);
  assert.equal(chooseParent(old, better).brain, better.brain);
  assert.equal(chooseParent(old, better).record, 800);
  assert.equal(chooseParent({ brain: null, record: 0 }, worse).brain, worse.brain);
});

test('a training run can be given its population of brains', () => {
  const brains = [new NeuralNetwork(BRAIN_SHAPE, mulberry32(1)), new NeuralNetwork(BRAIN_SHAPE, mulberry32(2))];
  const sim = new Simulation({ trackSeed: SEED, brains });
  assert.equal(sim.cars.length, 2);
  assert.equal(sim.cars[0].brain, brains[0]);
  assert.equal(sim.cars[1].brain, brains[1]);
});
