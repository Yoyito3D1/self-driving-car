import { Car } from './car.js';
import { clamp } from './utils.js';
import {
  CAR_H,
  CAR_W,
  LANE_CHANGE_WINDOW,
  TRAFFIC,
  WALL_GAP,
  TRAFFIC_COLORS,
  TRAFFIC_DRIFT,
  TRAFFIC_MODES,
  TRAFFIC_ROWS,
  TRAFFIC_SAFE_GAP,
  TRAFFIC_SPEED,
  TRAFFIC_SQUEEZE,
} from './config.js';

/** Small, fast seeded PRNG so every generation faces exactly the same traffic. */
export function mulberry32(seed) {
  let s = seed >>> 0;
  return function next() {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(items, rng) {
  const a = [...items];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/**
 * Builds a deterministic list of traffic cars: rows ahead of the start line,
 * each blocking 1 or 2 lanes (never all of them).
 * Returns plain data: [{ row, lane, y, offset }], so it can be tested without a canvas. `offset` is px off the lane
 * centre: two cars side by side lean towards each other, a car on its own drifts a little either way. Offsets come
 * from a second random stream of the seed, so lanes and y are the same as before offsets existed.
 */
export function generateTrafficLayout({
  seed,
  laneCount = 3,
  rows = 40,
  startY = -100,
  minGap = 200,
  maxGap = 300,
} = {}) {
  const rng = mulberry32(seed);
  const offsetRng = mulberry32(seed ^ 0x27d4eb2f);
  const allLanes = [...Array(laneCount).keys()];
  const cars = [];
  let y = startY;
  let prevFree = null;

  for (let row = 0; row < rows; row++) {
    // Ease in: the first rows block a single lane.
    const maxBlocked = Math.min(laneCount - 1, row < 2 ? 1 : 2);
    const blockedCount = 1 + Math.floor(rng() * maxBlocked);
    const blocked = shuffle(allLanes, rng).slice(0, blockedCount).sort((a, b) => a - b);
    const free = allLanes.filter((lane) => !blocked.includes(lane));

    // If the only gap jumps across the road, leave extra room to get there.
    if (prevFree && prevFree.length === 1 && free.length === 1 && Math.abs(free[0] - prevFree[0]) > 1) {
      y -= 120;
    }

    const pair = blocked.length === 2 && blocked[1] - blocked[0] === 1;
    for (const [i, lane] of blocked.entries()) {
      const offset = pair ? (i === 0 ? 1 : -1) * offsetRng() * TRAFFIC_SQUEEZE : (offsetRng() * 2 - 1) * TRAFFIC_DRIFT;
      cars.push({ row, lane, y: Math.round(y + (rng() - 0.5) * 20), offset });
    }

    prevFree = free;
    y -= minGap + rng() * (maxGap - minGap);
  }
  return cars;
}

/** The settings of a traffic mode (see TRAFFIC_MODES in config.js); throws on an unknown one. */
export function trafficMode(name) {
  if (!Object.hasOwn(TRAFFIC_MODES, name)) {
    throw new Error(`Unknown traffic "${name}": use ${Object.keys(TRAFFIC_MODES).join(', ')}`);
  }
  return TRAFFIC_MODES[name];
}

const STEER_GAIN = 0.03; // radians per px off the target lane centre
const MAX_STEER = 0.25; // radians: a lane change takes about 3 seconds
const RETRY_FRAMES = 30; // a car that couldn't change lanes tries again this much later
const TOO_CLOSE_SLOWDOWN = 0.3; // px/frame below the car ahead, to open the gap again

const sharesLane = (a, b) =>
  a.lane === b.lane || a.lane === b.targetLane || a.targetLane === b.lane || a.targetLane === b.targetLane;

/**
 * The traffic cars of one track and how they drive. Every mode starts from the same layout (generateTrafficLayout);
 * speeds and lane changes come from a second random stream of the same seed, so the same seed always gives the
 * same traffic. Traffic ignores the AI cars (they share it, so it can't react to one of them): it only avoids itself.
 * `layout` ([{ lane, y, offset }], offset optional) replaces the generated one, for tests. Each car keeps its offset
 * from the lane centre as it drives, lane changes included.
 */
export class Traffic {
  constructor({ road, seed, mode = TRAFFIC, rows = TRAFFIC_ROWS, layout }) {
    const { speedSpread, laneChangeEvery } = trafficMode(mode);
    layout ??= generateTrafficLayout({ seed, laneCount: road.laneCount, rows });
    this.road = road;
    this.laneChangeEvery = laneChangeEvery;
    // Cars at different speeds or changing lanes have to keep out of each other's way. Calm traffic doesn't, and
    // on a straight road it needs no decisions at all; on a curvy road every car still steers along its lane.
    this.interacting = speedSpread > 0 || Boolean(laneChangeEvery);
    this.moving = this.interacting || road.curved;
    this.frame = 0;
    this.rng = mulberry32(seed ^ 0x5bd1e995); // calm draws nothing from it

    this.cars = layout.map(({ lane, y, offset = 0 }, i) => {
      const cruise = speedSpread > 0 ? TRAFFIC_SPEED + (this.rng() * 2 - 1) * speedSpread : TRAFFIC_SPEED;
      const car = new Car(road.getLaneCenter(lane, y) + offset, y, CAR_W, CAR_H, {
        type: 'dummy',
        maxSpeed: cruise,
        color: TRAFFIC_COLORS[i % TRAFFIC_COLORS.length],
      });
      car.angle = road.headingAt(y);
      return Object.assign(car, { lane, targetLane: lane, laneOffset: offset, cruise, nextChange: this.#nextChange() });
    });
  }

  /**
   * Px travelled by traffic on average; the stall rule measures the AI cars against it. Cars held up behind slower
   * ones make moving traffic slower than TRAFFIC_SPEED. Calm traffic all moves together: the front car's travel.
   */
  get travel() {
    if (!this.moving) {
      const front = this.front();
      return front.startY - front.y;
    }
    return this.cars.reduce((sum, car) => sum + (car.startY - car.y), 0) / this.cars.length;
  }

  /** The traffic car furthest up the road. */
  front() {
    return this.cars.reduce((a, b) => (b.y < a.y ? b : a));
  }

  step() {
    this.frame++;
    if (this.moving) for (const car of this.cars) this.#drive(car);
    for (const car of this.cars) car.update(this.road.bordersNear(car.y - CAR_H, car.y + CAR_H), []);
  }

  #nextChange() {
    if (!this.laneChangeEvery) return Infinity;
    const [min, max] = this.laneChangeEvery;
    return this.frame + min + this.rng() * (max - min);
  }

  #drive(car) {
    if (this.interacting) this.#keepClear(car);

    // Steer smoothly towards the target lane (its centre plus the car's offset), along the road's direction.
    const dx = this.road.getLaneCenter(car.targetLane, car.y) + car.laneOffset - car.x;
    const heading = this.road.headingAt(car.y);
    if (Math.abs(dx) < 0.5) {
      car.x += dx;
      car.angle = heading;
      car.lane = car.targetLane;
    } else {
      car.angle = heading + clamp(-dx * STEER_GAIN, -MAX_STEER, MAX_STEER);
    }
  }

  /** Speed and lane changes among traffic: keep a safe distance, never wall off the road, change lanes when due. */
  #keepClear(car) {
    // Keep a safe distance: no faster than the car ahead once close, a little slower if too close.
    let limit = car.cruise;
    const ahead = this.#carAhead(car);
    if (ahead) {
      const gap = car.y - ahead.y - CAR_H;
      if (gap < TRAFFIC_SAFE_GAP) limit = Math.min(limit, ahead.speed - (gap < TRAFFIC_SAFE_GAP / 2 ? TOO_CLOSE_SLOWDOWN : 0));
    }
    // Never close the road: if the cars just ahead fill every other lane, keep their pace a safe gap before
    // WALL_GAP, and drop back if already closer.
    const wall = this.#wallAhead(car, WALL_GAP + TRAFFIC_SAFE_GAP);
    if (wall) {
      const tooClose = wall.some((other) => car.y - other.y < WALL_GAP);
      limit = Math.min(limit, Math.min(...wall.map((other) => other.speed)) - (tooClose ? TOO_CLOSE_SLOWDOWN : 0));
    }
    car.maxSpeed = Math.max(0, limit);

    if (car.lane === car.targetLane && this.frame >= car.nextChange) this.#changeLane(car);
  }

  /**
   * The nearest traffic car ahead in the same lane. A car changing lanes is in both lanes from the moment it
   * decides, so the cars behind it in either lane keep their distance (by x alone they would see it too late).
   */
  #carAhead(car) {
    let nearest = null;
    for (const other of this.cars) {
      if (other === car || other.y >= car.y || !sharesLane(car, other)) continue;
      if (!nearest || other.y > nearest.y) nearest = other;
    }
    return nearest;
  }

  /** The cars up to `distance` ahead, if together with `car` they fill every lane; otherwise null. */
  #wallAhead(car, distance) {
    const near = this.cars.filter((other) => other !== car && other.y < car.y && car.y - other.y < distance);
    const lanes = new Set([car.lane, car.targetLane]);
    for (const other of near) lanes.add(other.lane).add(other.targetLane);
    return lanes.size === this.road.laneCount ? near : null;
  }

  /**
   * Moves to a neighbouring lane if nobody is in it (or moving into it) near the car, and another lane stays
   * free there too: a lane change never walls off the road. Otherwise tries again a little later.
   */
  #changeLane(car) {
    const lanes = [car.lane - 1, car.lane + 1].filter((lane) => lane >= 0 && lane < this.road.laneCount);
    const target = lanes.length === 1 ? lanes[0] : lanes[this.rng() < 0.5 ? 0 : 1];
    const taken = new Set();
    for (const other of this.cars) {
      if (other === car || Math.abs(other.y - car.y) >= LANE_CHANGE_WINDOW) continue;
      taken.add(other.lane).add(other.targetLane);
    }
    const otherFree = [...Array(this.road.laneCount).keys()].some((l) => l !== car.lane && l !== target && !taken.has(l));
    // (LANE_CHANGE_WINDOW < WALL_GAP, so a car further than the window but closer than WALL_GAP can still make a
    // wall with this one: the wall rule above then holds that car back.)
    if (taken.has(target) || !otherFree) {
      car.nextChange = this.frame + RETRY_FRAMES;
      return;
    }
    car.targetLane = target;
    car.nextChange = this.#nextChange();
  }
}
