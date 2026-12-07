// Performance work must not change behaviour (issue #16).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Simulation } from '../src/simulation.js';
import { mulberry32 } from '../src/traffic.js';
import { Car, drawGhosts } from '../src/car.js';
import { CAR_H, CAR_W } from '../src/config.js';

// Fingerprints of whole training runs, recorded before any optimisation: the sum of every car's fitness is
// compared exactly, so any change to a collision, a sensor reading or a decision shows up. Re-recorded for #19
// (traffic offsets), an intended change to the tracks themselves.
const PINNED = [
  {
    options: { trackSeed: 101, architecture: { rays: 5, rayLength: 160, raySpread: 90, hidden: [6] } },
    expected: { frame: 1091, sum: 23621.310275249623, best: 2790.7290905866316, crashed: 55 },
  },
  {
    options: {
      trackSeed: 202,
      traffic: 'chaotic',
      road: 'curvy',
      architecture: { rays: 9, rayLength: 200, raySpread: 200, hidden: [8, 6], motion: true },
    },
    expected: { frame: 423, sum: 16722.753419143577, best: 1184.6637426226484, crashed: 47 },
  },
  {
    options: { trackSeed: 303, fitness: 'smooth' },
    expected: { frame: 395, sum: 10175.644746020245, best: 844.8649345065431, crashed: 55 },
  },
];

test('a training run gives exactly the same fitness as before the optimisations', () => {
  for (const { options, expected } of PINNED) {
    const sim = new Simulation({ population: 150, rng: mulberry32(7), ...options });
    while (!sim.step());
    const fitness = sim.cars.map((car) => car.fitness);
    assert.deepEqual(
      {
        frame: sim.frame,
        sum: fitness.reduce((a, b) => a + b, 0),
        best: Math.max(...fitness),
        crashed: sim.cars.filter((c) => c.deathReason === 'crashed').length,
      },
      expected,
      `track ${options.trackSeed}`,
    );
  }
});

/** A canvas context that only counts calls. */
function countingContext() {
  const calls = {};
  return new Proxy(
    { calls },
    {
      get: (target, name) => (name in target ? target[name] : (...args) => void (calls[name] = (calls[name] ?? 0) + 1)),
      set: () => true,
    },
  );
}

test('the cars behind the leader are drawn as one path: one fill for any number of cars', () => {
  const cars = Array.from({ length: 500 }, (_, i) => new Car(100 + (i % 7), -i * 3, CAR_W, CAR_H, { type: 'dummy' }));
  const ctx = countingContext();
  drawGhosts(ctx, cars, { alpha: 0.25 });
  assert.equal(ctx.calls.fill, 1);
  assert.equal(ctx.calls.moveTo, 500, 'one outline per car');
  assert.equal(ctx.calls.save, 1);

  const empty = countingContext();
  drawGhosts(empty, [], { alpha: 0.25 });
  assert.equal(empty.calls.fill, undefined, 'nothing to draw, no fill');
});
