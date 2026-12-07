// Traffic sits a little off its lane centre, so a car can't park on a lane line and never steer (issue #19).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Traffic, generateTrafficLayout } from '../src/traffic.js';
import { createRoad } from '../src/simulation.js';
import { Car } from '../src/car.js';
import { AI_SPEED, CAR_H, CAR_W, LANES, START_Y, TRAFFIC_DRIFT, TRAFFIC_SQUEEZE } from '../src/config.js';

const road = createRoad();
const LANE_W = road.width / road.laneCount;
const SEEDS = Array.from({ length: 20 }, (_, i) => 500 + i * 13);

test('offsets keep traffic inside its lane, and side-by-side cars lean towards each other', () => {
  const limit = (LANE_W - CAR_W) / 2; // a car further off than this would touch the lane next to it
  assert.ok(TRAFFIC_SQUEEZE < limit && TRAFFIC_DRIFT < limit);
  for (const seed of SEEDS) {
    const layout = generateTrafficLayout({ seed, laneCount: LANES });
    for (const car of layout) assert.ok(Math.abs(car.offset) <= Math.max(TRAFFIC_DRIFT, TRAFFIC_SQUEEZE), `${car.offset}`);
    for (const row of Map.groupBy(layout, (c) => c.row).values()) {
      if (row.length === 2 && row[1].lane - row[0].lane === 1) {
        assert.ok(row[0].offset >= 0 && row[1].offset <= 0, `seed ${seed}: a pair leans towards each other`);
      }
    }
  }
});

test('offsets come from their own random stream: lanes and positions are the same as before them', () => {
  // Recorded from the layout before offsets existed.
  const before = {
    1: { count: 52, first: [[2, -90], [0, -398], [2, -698], [2, -923], [1, -1199], [1, -1454], [2, -1456], [1, -1727]], sum: -9478843 },
    7834: { count: 61, first: [[1, -91], [1, -365], [1, -637], [0, -883], [2, -883], [0, -1173], [1, -1167], [0, -1370]], sum: -13322220 },
  };
  for (const [seed, expected] of Object.entries(before)) {
    const layout = generateTrafficLayout({ seed: Number(seed) });
    assert.equal(layout.length, expected.count);
    assert.deepEqual(layout.slice(0, 8).map((c) => [c.lane, c.y]), expected.first);
    assert.equal(layout.reduce((sum, c, i) => sum + (i + 1) * (c.lane * 7 + c.y), 0), expected.sum);
  }
  assert.deepEqual(generateTrafficLayout({ seed: 42 }), generateTrafficLayout({ seed: 42 }), 'same seed, same offsets');
  assert.ok(generateTrafficLayout({ seed: 42 }).some((c) => c.offset !== 0));
});

test('every row still leaves a gap at least 90 px wide', () => {
  for (const seed of SEEDS) {
    for (const row of Map.groupBy(generateTrafficLayout({ seed, laneCount: LANES }), (c) => c.row).values()) {
      const edges = row
        .map((c) => (c.lane + 0.5) * LANE_W + c.offset)
        .sort((a, b) => a - b)
        .flatMap((x) => [x - CAR_W / 2, x + CAR_W / 2]);
      const points = [0, ...edges, road.width];
      let widest = 0;
      for (let i = 0; i < points.length; i += 2) widest = Math.max(widest, points[i + 1] - points[i]);
      assert.ok(widest >= 90, `seed ${seed}, row ${row[0].row}: widest gap ${widest}`);
    }
  }
});

test('traffic starts at its lane centre plus its offset; a hand-placed layout has none', () => {
  const layout = generateTrafficLayout({ seed: 7834, laneCount: LANES });
  new Traffic({ road, seed: 7834 }).cars.forEach((car, i) => {
    assert.equal(car.x, road.getLaneCenter(layout[i].lane) + layout[i].offset);
  });
  const placed = new Traffic({ road, seed: 1, layout: [{ lane: 0, y: -200 }] });
  assert.equal(placed.cars[0].x, road.getLaneCenter(0));
});

/** A car with no brain that drives dead straight at full speed along x: does it get through the whole track? */
function lineParkerClears(seed, x) {
  const traffic = new Traffic({ road, seed });
  const car = new Car(x, START_Y, CAR_W, CAR_H, { type: 'dummy', maxSpeed: AI_SPEED });
  const last = Math.min(...traffic.cars.map((c) => c.y));
  while (!car.damaged && car.y > last - CAR_H * 2) {
    traffic.step();
    car.update(road.bordersNear(car.y - CAR_H, car.y + CAR_H), traffic.cars);
  }
  return !car.damaged;
}

test('a car parked on a lane line, never steering, crashes on nearly every track', () => {
  for (const line of [1, 2]) {
    const x = road.left + line * LANE_W;
    const cleared = SEEDS.filter((seed) => lineParkerClears(seed, x)).length;
    assert.ok(cleared <= SEEDS.length / 10, `on lane line ${line}: cleared ${cleared} of ${SEEDS.length}`);
  }
});
