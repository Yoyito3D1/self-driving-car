// Smooth-driving fitness (issue #12): distance minus penalties for steering changes and braking.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Car, BRAIN_SHAPE } from '../src/car.js';
import { Simulation, fitnessPenalties } from '../src/simulation.js';
import { benchmark } from '../src/benchmark.js';
import { train } from '../src/trainer.js';
import { parseState, recordFor, serializeState } from '../src/storage.js';
import { bestIndex } from '../src/evolution.js';
import { NeuralNetwork } from '../src/network.js';
import { mulberry32 } from '../src/traffic.js';
import { BRAKING_PENALTY, CLEAR_MARGIN, STEERING_PENALTY } from '../src/config.js';

const SEED = 7834;

/** Drives a car by hand: one entry per frame, 'L', 'R', 'B' (brake) or '.' (straight on). */
function drive(car, frames) {
  for (const f of frames) {
    Object.assign(car.controls, { forward: f !== 'B', left: f === 'L', right: f === 'R', reverse: f === 'B' });
    car.update([], []);
  }
  return car;
}

test('a car counts its steering changes and braking frames', () => {
  const car = drive(new Car(0, 0, 30, 50, { type: 'dummy' }), '..LL.RRR.BB...');
  // straight → left, left → straight, straight → right, right → straight
  assert.equal(car.steeringChanges, 4);
  assert.equal(car.brakingFrames, 2);
});

test('without penalties fitness is the distance, as before', () => {
  const car = drive(new Car(0, 0, 30, 50, { type: 'dummy' }), '..LRLR.BB..');
  assert.ok(car.progress > 0);
  assert.equal(car.fitness, car.progress);
});

test('with penalties fitness is distance minus steering changes and braking, but never less than half the distance', () => {
  const penalties = { steering: 2, braking: 1 };
  const car = drive(new Car(0, 0, 30, 50, { type: 'dummy', penalties }), '.'.repeat(30) + 'LRLR' + 'BB');
  // 5 changes: straight → L → R → L → R, then straight again while braking
  assert.equal(car.steeringChanges, 5);
  assert.equal(car.fitness, car.progress - 2 * 5 - 1 * 2);

  // Distance stays the main term: a car that gets twice as far always scores more, and cars that moved
  // still beat cars that didn't (with penalties alone, early random brains would all tie at 0).
  const twitchy = drive(new Car(0, 0, 30, 50, { type: 'dummy', penalties: { steering: 1000, braking: 0 } }), '.....LRLR');
  assert.ok(twitchy.progress > 0);
  assert.equal(twitchy.fitness, twitchy.progress / 2);
});

test('a crashed car stops counting', () => {
  const car = new Car(0, 0, 30, 50, { type: 'dummy' });
  car.kill('crashed');
  drive(car, 'LRBB');
  assert.equal(car.steeringChanges, 0);
  assert.equal(car.brakingFrames, 0);
});

test('fitnessPenalties: distance has none, smooth uses the config weights, anything else is refused', () => {
  assert.deepEqual(fitnessPenalties('distance'), { steering: 0, braking: 0 });
  assert.deepEqual(fitnessPenalties('smooth'), { steering: STEERING_PENALTY, braking: BRAKING_PENALTY });
  assert.throws(() => fitnessPenalties('fast'), /fitness/);
});

test('a smooth-fitness run scores every car by distance minus penalties, and is deterministic', () => {
  const run = () => {
    const sim = new Simulation({ population: 30, trackSeed: SEED, fitness: 'smooth', rng: mulberry32(4) });
    while (!sim.step());
    return sim;
  };
  const sim = run();
  for (const car of sim.cars) {
    const penalty = STEERING_PENALTY * car.steeringChanges + BRAKING_PENALTY * car.brakingFrames;
    assert.equal(car.fitness, car.progress - Math.min(penalty, car.progress / 2));
  }
  assert.ok(sim.cars.some((car) => car.fitness < car.progress), 'random brains steer, so someone pays a penalty');
  assert.deepEqual(run().cars.map((c) => c.fitness), sim.cars.map((c) => c.fitness));
});

test('the trainer passes the fitness mode on: the first generation scores lower when smooth', () => {
  const best = (fitness) => {
    let report;
    train({ population: 30, generations: 1, seed: SEED, fitness, rng: mulberry32(5), onGeneration: (r) => (report = r) });
    return report.best;
  };
  assert.ok(best('smooth') < best('distance'));
});

test('with smooth fitness the record still never goes down', () => {
  const records = [];
  train({ population: 20, generations: 6, seed: SEED, fitness: 'smooth', rng: mulberry32(8), onGeneration: (r) => records.push(r.record) });
  for (let i = 1; i < records.length; i++) assert.ok(records[i] >= records[i - 1], `generation ${i + 1}`);
});

test('the benchmark reports real distance and how often the car steers and brakes', () => {
  const brain = new NeuralNetwork(BRAIN_SHAPE, mulberry32(9));
  const score = benchmark(brain, { tracks: 3 });
  for (const r of score.results) {
    assert.ok(Number.isInteger(r.steeringChanges) && r.steeringChanges >= 0);
    assert.ok(Number.isInteger(r.brakingFrames) && r.brakingFrames >= 0);
  }
  const km = score.results.reduce((sum, r) => sum + r.distance, 0) / 10_000;
  const changes = score.results.reduce((sum, r) => sum + r.steeringChanges, 0);
  assert.equal(score.steeringPerKm, km > 0 ? changes / km : 0);
  assert.ok(Number.isFinite(score.brakingPerKm));
});

test('the fitness mode is saved with the brain; old saves and nonsense mean distance', () => {
  const brain = new NeuralNetwork(BRAIN_SHAPE, mulberry32(1));
  const saved = (extra) => parseState(JSON.parse(serializeState({ brain, fitness: 10, generation: 2, trackSeed: 3, ...extra })));
  assert.equal(saved({ fitnessMode: 'smooth' }).fitnessMode, 'smooth');
  assert.equal(saved({}).fitnessMode, 'distance');
  assert.equal(parseState({ brain, fitness: 10, fitnessMode: 'zigzag' }).fitnessMode, 'distance');
  assert.equal(parseState({ brain, fitness: 10 }).fitnessMode, 'distance', 'saved before #12');
});

test('bestIndex: a brain that cleared more tracks wins, then the highest fitness, then the first', () => {
  assert.equal(bestIndex([5, 9, 7]), 1);
  assert.equal(bestIndex([5, 9, 7], [0, 0, 1]), 2, 'the car that cleared beats a smoother car that did not');
  assert.equal(bestIndex([5, 9, 7, 8], [2, 1, 2, 2]), 3);
  assert.equal(bestIndex([4, 4, 4]), 0, 'ties keep the elite');
});

test('when a car clears the track, it is the best car even if a smoother car scored more', () => {
  const sim = new Simulation({ population: 3, trackSeed: SEED, fitness: 'smooth', rng: mulberry32(1) });
  const [, clearer, smooth] = sim.cars;
  clearer.y = sim.lastTraffic.y - CLEAR_MARGIN - 10;
  clearer.progress = clearer.startY - clearer.y;
  clearer.steeringChanges = 1_000_000;
  smooth.progress = clearer.progress - 5;
  assert.ok(smooth.fitness > clearer.fitness && sim.hasCleared(clearer) && !sim.hasCleared(smooth));
  assert.equal(sim.bestCar(), clearer);
});

test('recordFor: a saved record only counts on the same track, scored the same way', () => {
  const state = { fitness: 900, fitnessMode: 'smooth', trackSeed: 12 };
  assert.equal(recordFor(state, { trackSeed: 12, fitnessMode: 'smooth' }), 900);
  assert.equal(recordFor(state, { trackSeed: 12, fitnessMode: 'distance' }), 0);
  assert.equal(recordFor(state, { trackSeed: 13, fitnessMode: 'smooth' }), 0);
  assert.equal(recordFor(null, { trackSeed: 12, fitnessMode: 'smooth' }), 0);
});

test('chooseParent: a car that cleared the track becomes the parent, even below a smoother record', async () => {
  const { chooseParent } = await import('../src/evolution.js');
  const old = { brain: 'smooth but stuck', record: 900, stagnation: 3 };
  assert.deepEqual(chooseParent(old, { brain: 'cleared', fitness: 800, cleared: true }), { brain: 'cleared', record: 800, stagnation: 0 });
  assert.deepEqual(chooseParent(old, { brain: 'not cleared', fitness: 800 }), { ...old, stagnation: 4 });
});
