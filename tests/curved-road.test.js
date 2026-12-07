// Curved roads generated from the track seed (issue #15).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Simulation, createRoad } from '../src/simulation.js';
import { Traffic, mulberry32 } from '../src/traffic.js';
import { Car } from '../src/car.js';
import { train } from '../src/trainer.js';
import { benchmark } from '../src/benchmark.js';
import { parseState, recordFor, serializeState } from '../src/storage.js';
import { NeuralNetwork } from '../src/network.js';
import { BRAIN_SHAPE } from '../src/car.js';
import { polysIntersect } from '../src/utils.js';
import { CAR_H, CAR_W, CURVES, LANES, ROAD, START_Y } from '../src/config.js';

const SEED = 7834;
const ys = (from, to, step = 25) => Array.from({ length: Math.floor((from - to) / step) }, (_, i) => from - i * step);

test('straight is the default and is the original road: two endless borders', () => {
  assert.equal(ROAD, 'straight');
  const road = createRoad();
  assert.equal(road.curved, false);
  assert.equal(road.borders.length, 2);
  assert.equal(road.bordersNear(-5000, -4000), road.borders);
  assert.equal(road.centerAt(-12345), road.x);
  assert.equal(road.headingAt(-12345), 0);
});

test('a curvy road is reproducible from the seed, and starts straight', () => {
  const a = createRoad('curvy', SEED);
  const b = createRoad('curvy', SEED);
  const c = createRoad('curvy', SEED + 1);
  const centre = (road) => ys(START_Y, -30000, 500).map((y) => road.centerAt(y));
  assert.deepEqual(centre(a), centre(b));
  assert.notDeepEqual(centre(a), centre(c));
  assert.equal(a.centerAt(START_Y), a.x, 'the cars start on the straight bit');
  assert.ok(centre(a).some((x) => Math.abs(x - a.x) > 20), 'it does curve');
});

test('curves are never steeper than the limit, and the heading follows the centre line', () => {
  for (let seed = 1; seed <= 20; seed++) {
    const road = createRoad('curvy', seed * 977);
    for (const y of ys(START_Y, -40000, 37)) {
      const slope = (road.centerAt(y - 0.5) - road.centerAt(y + 0.5)) / -1; // dx/dy
      assert.ok(Math.abs(slope) <= CURVES.maxSlope + 1e-6, `seed ${seed * 977}, y ${y}: slope ${slope}`);
      assert.ok(Math.abs(Math.tan(road.headingAt(y)) - slope) < 1e-4, `heading at y ${y}`);
    }
  }
});

test('lanes follow the curve, inside the borders', () => {
  const road = createRoad('curvy', SEED);
  for (const y of ys(START_Y, -20000, 400)) {
    const centres = [...Array(LANES).keys()].map((lane) => road.getLaneCenter(lane, y));
    const left = road.centerAt(y) - road.width / 2;
    const right = road.centerAt(y) + road.width / 2;
    centres.forEach((x, lane) => {
      assert.ok(Math.abs(x - road.centerAt(y) - (lane - 1) * (road.width / LANES)) < 1e-9);
      assert.ok(x - CAR_W / 2 > left && x + CAR_W / 2 < right);
    });
  }
});

test('bordersNear gives the border segments around a stretch of road, the same objects every time', () => {
  const road = createRoad('curvy', SEED);
  const near = road.bordersNear(-3000, -2600);
  assert.equal(near, near); // sanity
  const ysCovered = near.flatMap(([p, q]) => [p.y, q.y]);
  assert.ok(Math.min(...ysCovered) <= -3000 && Math.max(...ysCovered) >= -2600, 'covers the stretch');
  for (const [p, q] of near) {
    const side = Math.sign(p.x - road.centerAt(p.y));
    for (const point of [p, q]) {
      assert.ok(Math.abs(Math.abs(point.x - road.centerAt(point.y)) - road.width / 2) < 1e-9, 'on a border');
      assert.equal(Math.sign(point.x - road.centerAt(point.y)), side, 'one side per segment');
    }
  }
  const again = road.bordersNear(-3000, -2600);
  near.forEach((segment, i) => assert.equal(again[i], segment));
});

test('traffic follows its lane round the curves', () => {
  const road = createRoad('curvy', SEED);
  const traffic = new Traffic({ road, seed: SEED });
  for (let f = 0; f < 3000; f++) traffic.step();
  for (const car of traffic.cars) {
    assert.equal(car.damaged, false);
    const target = road.getLaneCenter(car.lane, car.y) + car.laneOffset;
    assert.ok(Math.abs(car.x - target) < 2, `${car.x} vs lane ${car.lane} + offset`);
  }
});

test('moving traffic on a curvy road never crashes into itself', () => {
  for (const seed of [1013, 2026]) {
    const road = createRoad('curvy', seed);
    const traffic = new Traffic({ road, seed, mode: 'chaotic' });
    for (let frame = 0; frame < 6000; frame++) {
      traffic.step();
      const cars = [...traffic.cars].sort((a, b) => a.y - b.y);
      for (let i = 0; i < cars.length; i++) {
        assert.equal(cars[i].damaged, false, `seed ${seed}, frame ${frame}: a traffic car hit the border`);
        for (let j = i + 1; j < cars.length && cars[j].y - cars[i].y < CAR_H * 1.2; j++) {
          if (Math.abs(cars[i].x - cars[j].x) > CAR_W * 1.5) continue;
          assert.ok(!polysIntersect(cars[i].polygon, cars[j].polygon), `seed ${seed}, frame ${frame}`);
        }
      }
    }
  }
});

test('curves matter: a car that only drives straight ahead leaves a curvy road, not a straight one', () => {
  const drive = (shape) => {
    const road = createRoad(shape, SEED);
    const car = new Car(road.getLaneCenter(1, START_Y), START_Y, CAR_W, CAR_H);
    car.type = 'manual'; // its brain still runs, but nothing reads it: always forward, never steering
    car.controls.forward = true;
    for (let f = 0; f < 6000 && !car.damaged; f++) car.update(road.bordersNear(car.y - 300, car.y + 300), []);
    return car;
  };
  assert.equal(drive('straight').damaged, false);
  assert.equal(drive('curvy').deathReason, 'crashed');
});

test('a curvy run is deterministic; an unknown road is refused', () => {
  const run = () => {
    const sim = new Simulation({ population: 20, trackSeed: SEED, road: 'curvy', rng: mulberry32(4) });
    while (!sim.step());
    return sim.cars.map((c) => c.fitness);
  };
  assert.deepEqual(run(), run());
  assert.throws(() => new Simulation({ road: 'loop' }), /road/);
});

test('the trainer and the benchmark take the road', () => {
  const { brain } = train({ population: 10, generations: 2, seed: SEED, road: 'curvy', rng: mulberry32(5) });
  const straight = benchmark(brain, { tracks: 2 });
  const curvy = benchmark(brain, { tracks: 2, road: 'curvy' });
  assert.equal(curvy.results.length, 2);
  assert.ok(Number.isFinite(curvy.averageDistance) && Number.isFinite(straight.averageDistance));
});

test('the road is saved with the brain; old saves and nonsense mean straight; records only count on the same road', () => {
  const brain = new NeuralNetwork(BRAIN_SHAPE, mulberry32(1));
  const saved = (extra) => parseState(JSON.parse(serializeState({ brain, fitness: 10, generation: 2, trackSeed: 3, ...extra })));
  assert.equal(saved({ road: 'curvy' }).road, 'curvy');
  assert.equal(saved({}).road, 'straight');
  assert.equal(parseState({ brain, fitness: 10, road: 'spiral' }).road, 'straight');

  const state = { fitness: 900, fitnessMode: 'distance', trackSeed: 12, road: 'curvy' };
  assert.equal(recordFor(state, { trackSeed: 12, fitnessMode: 'distance', road: 'curvy' }), 900);
  assert.equal(recordFor(state, { trackSeed: 12, fitnessMode: 'distance', road: 'straight' }), 0);
  assert.equal(recordFor({ fitness: 5, fitnessMode: 'distance', trackSeed: 12 }, { trackSeed: 12, fitnessMode: 'distance' }), 5, 'old saves');
});
