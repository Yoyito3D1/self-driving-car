// Traffic with varied speeds and lane changes (issue #14).
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { Traffic, generateTrafficLayout, mulberry32 } from '../src/traffic.js';
import { Simulation, createRoad } from '../src/simulation.js';
import { train } from '../src/trainer.js';
import { benchmark } from '../src/benchmark.js';
import { parseState, recordFor, serializeState } from '../src/storage.js';
import { NeuralNetwork } from '../src/network.js';
import { BRAIN_SHAPE } from '../src/car.js';
import { polysIntersect } from '../src/utils.js';
import { CAR_H, CAR_W, LANES, TRAFFIC, TRAFFIC_MODES, TRAFFIC_SPEED, WALL_GAP } from '../src/config.js';

const SEED = 7834;
const road = createRoad();
// The lane a car has settled in: its centre plus the car's offset (issue #19); undefined while changing lanes.
const laneOf = (car) =>
  [...Array(LANES).keys()].find((lane) => Math.abs(road.getLaneCenter(lane) + car.laneOffset - car.x) < 0.5);

function drive(traffic, frames) {
  for (let i = 0; i < frames; i++) traffic.step();
  return traffic;
}

/** Hand-placed traffic: [{ lane, y }], in `mode`. */
const place = (layout, mode = 'normal') => new Traffic({ road, seed: 1, mode, layout });

test('calm is the default: one speed, no lane changes, every car stays where the layout put it', () => {
  assert.equal(TRAFFIC, 'calm');
  const traffic = drive(new Traffic({ road, seed: SEED }), 600);
  const layout = generateTrafficLayout({ seed: SEED, laneCount: LANES });
  traffic.cars.forEach((car, i) => {
    assert.equal(car.x, road.getLaneCenter(layout[i].lane) + layout[i].offset);
    assert.equal(car.speed, TRAFFIC_SPEED);
    assert.equal(car.angle, 0);
  });
});

test('every mode starts from the same layout: only the driving differs', () => {
  const start = (mode) => new Traffic({ road, seed: SEED, mode }).cars.map((c) => [c.x, c.y]);
  assert.deepEqual(start('normal'), start('calm'));
  assert.deepEqual(start('chaotic'), start('calm'));
});

for (const mode of ['normal', 'chaotic']) {
  test(`${mode}: speeds vary within the range, cars change lanes, and the same seed gives the same traffic`, () => {
    const { speedSpread } = TRAFFIC_MODES[mode];
    const a = new Traffic({ road, seed: SEED, mode });
    const cruise = a.cars.map((c) => c.cruise);
    assert.ok(cruise.every((s) => s >= TRAFFIC_SPEED - speedSpread && s <= TRAFFIC_SPEED + speedSpread));
    assert.ok(new Set(cruise).size > cruise.length / 2, 'speeds differ');

    const lanes = a.cars.map(laneOf);
    drive(a, 3000);
    assert.ok(a.cars.some((c, i) => laneOf(c) !== undefined && laneOf(c) !== lanes[i]), 'someone changed lanes');

    const b = drive(new Traffic({ road, seed: SEED, mode }), 3000);
    assert.deepEqual(b.cars.map((c) => [c.x, c.y, c.speed]), a.cars.map((c) => [c.x, c.y, c.speed]));
    const other = drive(new Traffic({ road, seed: SEED + 1, mode }), 3000);
    assert.notDeepEqual(other.cars.map((c) => c.y), a.cars.map((c) => c.y));
  });

  test(`${mode}: traffic never crashes into itself`, () => {
    for (let seed = 1; seed <= 8; seed++) {
      const traffic = new Traffic({ road, seed: seed * 1013, mode });
      for (let frame = 0; frame < 8000; frame++) {
        traffic.step();
        const cars = [...traffic.cars].sort((a, b) => a.y - b.y); // only cars close in y can touch
        for (let i = 0; i < cars.length; i++) {
          for (let j = i + 1; j < cars.length && cars[j].y - cars[i].y < CAR_H * 1.2; j++) {
            const [a, b] = [cars[i], cars[j]];
            if (Math.abs(a.x - b.x) > CAR_W * 1.5) continue;
            assert.ok(!polysIntersect(a.polygon, b.polygon), `seed ${seed * 1013}, frame ${frame}`);
          }
        }
      }
    }
  });
}

test('a faster car slows to the speed of a slower car ahead in its lane, without touching it', () => {
  const traffic = place([{ lane: 1, y: -400 }, { lane: 1, y: 0 }]);
  const [ahead, behind] = traffic.cars;
  ahead.cruise = 1.5;
  behind.cruise = 2.5;
  for (const car of traffic.cars) car.nextChange = Infinity; // no lane changes here
  drive(traffic, 2000);
  assert.ok(Math.abs(behind.speed - ahead.speed) < 0.31, `${behind.speed} vs ${ahead.speed}`);
  assert.ok(behind.y - ahead.y > CAR_H, 'a gap stays between them');
});

test('a lane change happens only when the target lane is clear', () => {
  // Lane 0 wants to change; its only option, lane 1, is taken right next to it.
  const blocked = place([{ lane: 0, y: 0 }, { lane: 1, y: -60 }]);
  blocked.cars[0].nextChange = 0;
  blocked.cars[1].nextChange = Infinity;
  for (const car of blocked.cars) car.cruise = 2; // they stay side by side
  drive(blocked, 300);
  assert.equal(laneOf(blocked.cars[0]), 0);

  const clear = place([{ lane: 0, y: 0 }, { lane: 1, y: -1000 }]);
  clear.cars[0].nextChange = 0;
  clear.cars[1].nextChange = Infinity;
  drive(clear, 1);
  assert.equal(clear.cars[0].targetLane, 1);
  clear.cars[0].nextChange = Infinity; // just this one change
  drive(clear, 400);
  assert.equal(laneOf(clear.cars[0]), 1, 'moved over to lane 1 and settled on its centre');
  assert.equal(clear.cars[0].angle, 0);
});

test('a lane change never closes the last free lane', () => {
  // Lanes 0 and 2 taken side by side: moving 0 → 1 would wall off the road while it changes.
  const traffic = place([{ lane: 0, y: 0 }, { lane: 2, y: 0 }]);
  traffic.cars[0].nextChange = 0;
  traffic.cars[1].nextChange = Infinity;
  for (const car of traffic.cars) car.cruise = 2;
  drive(traffic, 300);
  assert.equal(laneOf(traffic.cars[0]), 0);
});

test('a faster car never pulls up alongside cars that fill the other lanes', () => {
  // Lanes 0 and 1 side by side ahead; a faster car in lane 2 would close the road when it caught up.
  const traffic = place([{ lane: 0, y: -400 }, { lane: 1, y: -400 }, { lane: 2, y: 0 }]);
  const [left, middle, right] = traffic.cars;
  for (const car of traffic.cars) car.nextChange = Infinity;
  left.cruise = middle.cruise = 1.6;
  right.cruise = 2.6;
  drive(traffic, 3000);
  assert.ok(right.y - left.y >= WALL_GAP, `${right.y - left.y} px behind`);
  assert.ok(Math.abs(right.speed - middle.speed) < 0.31, 'it keeps their pace instead');
});

test('the stall rule measures cars against how far traffic has really gone on average', () => {
  // Cars held up behind slower ones make moving traffic slower than TRAFFIC_SPEED on average (about 12% in chaotic):
  // measured against TRAFFIC_SPEED, a car stuck in a slow group would be taken out for the traffic's slowness.
  const traffic = drive(new Traffic({ road, seed: SEED, mode: 'chaotic' }), 3000);
  const average = traffic.cars.reduce((sum, c) => sum + (c.startY - c.y), 0) / traffic.cars.length;
  assert.equal(traffic.travel, average);
  assert.ok(average < 3000 * TRAFFIC_SPEED * 0.95, 'slower than TRAFFIC_SPEED');

  const sim = new Simulation({ mode: 'demo', trackSeed: SEED, traffic: 'normal', brain: new NeuralNetwork(BRAIN_SHAPE, mulberry32(3)) });
  sim.step();
  assert.equal(sim.trafficTravel, sim.flow.travel);

  // Calm traffic all moves together: its travel is the front car's, exactly as before.
  const calm = drive(new Traffic({ road, seed: SEED }), 500);
  assert.equal(calm.travel, calm.front().startY - calm.front().y);
});

test('the track is cleared past the front-most traffic car, whichever it is now', () => {
  const sim = new Simulation({ population: 5, trackSeed: SEED, traffic: 'chaotic', rng: mulberry32(2) });
  for (let i = 0; i < 1500; i++) sim.step();
  const front = sim.traffic.reduce((a, b) => (b.y < a.y ? b : a));
  assert.equal(sim.lastTraffic.y, front.y);
});

test('an unknown traffic mode is refused', () => {
  assert.throws(() => new Simulation({ traffic: 'rush hour' }), /traffic/);
});

test('the trainer and the benchmark take the traffic mode, and the record never goes down', () => {
  const records = [];
  train({ population: 20, generations: 4, seed: SEED, traffic: 'chaotic', rng: mulberry32(8), onGeneration: (r) => records.push(r.record) });
  for (let i = 1; i < records.length; i++) assert.ok(records[i] >= records[i - 1], `generation ${i + 1}`);

  // The demo brain drives far enough to meet the traffic, so the mode shows in the distances.
  const { brain, architecture } = parseState(JSON.parse(readFileSync(new URL('../brains/pretrained.json', import.meta.url), 'utf8')));
  const calm = benchmark(brain, { tracks: 2, architecture });
  const chaotic = benchmark(brain, { tracks: 2, architecture, traffic: 'chaotic' });
  assert.equal(chaotic.results.length, 2);
  assert.notDeepEqual(chaotic.results.map((r) => r.distance), calm.results.map((r) => r.distance));
});

test('the traffic mode is saved with the brain; old saves and nonsense mean calm; records only count in the same traffic', () => {
  const brain = new NeuralNetwork(BRAIN_SHAPE, mulberry32(1));
  const saved = (extra) => parseState(JSON.parse(serializeState({ brain, fitness: 10, generation: 2, trackSeed: 3, ...extra })));
  assert.equal(saved({ traffic: 'chaotic' }).traffic, 'chaotic');
  assert.equal(saved({}).traffic, 'calm');
  assert.equal(parseState({ brain, fitness: 10, traffic: 'jammed' }).traffic, 'calm');

  const state = { fitness: 900, fitnessMode: 'distance', trackSeed: 12, traffic: 'normal' };
  assert.equal(recordFor(state, { trackSeed: 12, fitnessMode: 'distance', traffic: 'normal' }), 900);
  assert.equal(recordFor(state, { trackSeed: 12, fitnessMode: 'distance', traffic: 'calm' }), 0);
});
