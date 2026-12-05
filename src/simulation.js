// One run of the world: a road, the traffic and a set of cars, stepped frame by frame.
// Pure logic, no rendering, so it runs the same in the page and in Node (tests, headless training).
import { Road } from './road.js';
import { Car, DEFAULT_ARCHITECTURE, brainFits, brainShape } from './car.js';
import { NeuralNetwork } from './network.js';
import { bestIndex, createPopulation } from './evolution.js';
import { Traffic } from './traffic.js';
import {
  AI_SPEED,
  BEHIND_LIMIT,
  BRAKING_PENALTY,
  CAR_H,
  CAR_W,
  CLEAR_MARGIN,
  LANES,
  MAX_FRAMES,
  ROAD_WIDTH,
  STALL_FRAMES,
  STALL_GAIN,
  START_Y,
  ROAD,
  STEERING_PENALTY,
  TRAFFIC,
  TRAFFIC_ROWS,
} from './config.js';

/** The road of a track: 'straight' or 'curvy' (its curves come from the track seed). */
export const createRoad = (shape = ROAD, seed = 1) => new Road(ROAD_WIDTH / 2, ROAD_WIDTH * 0.9, LANES, { shape, seed });

/** What a car's fitness takes off its distance: nothing for 'distance', steering and braking for 'smooth'. */
export function fitnessPenalties(fitness) {
  if (fitness === 'distance') return { steering: 0, braking: 0 };
  if (fitness === 'smooth') return { steering: STEERING_PENALTY, braking: BRAKING_PENALTY };
  throw new Error(`Unknown fitness "${fitness}": use "distance" or "smooth"`);
}

/**
 * Modes:
 *  - 'train': `population` cars; car 0 drives `brain` unchanged (elitism), the others drive mutated copies.
 *             With no brain, every car gets a random one. Or pass `brains` (from createPopulation) to choose
 *             the exact population, e.g. to drive the same brains on several tracks; `elite` marks car 0.
 *  - 'demo' : one AI car driving `brain`.
 *  - 'drive': one keyboard car (browser only); its brain still runs, to show what the AI would do.
 *
 * `fitness` is 'distance' or 'smooth' (distance minus penalties for steering changes and braking).
 * `architecture` is the cars' sensors and network (see DEFAULT_ARCHITECTURE in car.js); brains must fit it.
 * `traffic` is how traffic drives: 'calm', 'normal' or 'chaotic' (see TRAFFIC_MODES in config.js).
 * `road` is 'straight' or 'curvy' (see CURVES in config.js).
 */
export class Simulation {
  constructor({
    mode = 'train',
    population = 150,
    mutation = 0.15,
    trackSeed = 1,
    brain = null,
    brains = null,
    elite = false,
    randomShare = 0,
    parents,
    crossover = false,
    fitness = 'distance',
    architecture = DEFAULT_ARCHITECTURE,
    traffic = TRAFFIC,
    road = ROAD,
    rows = TRAFFIC_ROWS,
    rng = Math.random,
  } = {}) {
    this.mode = mode;
    this.penalties = fitnessPenalties(fitness);
    this.architecture = architecture;
    const misfit = [brain, ...(brains ?? [])].find((b) => b && !brainFits(b, architecture));
    if (misfit) {
      const shape = (s) => s.join(' → ');
      throw new Error(`A brain of shape ${shape(NeuralNetwork.shape(misfit))} does not fit ${shape(brainShape(architecture))}`);
    }
    this.road = createRoad(road, trackSeed);

    this.flow = new Traffic({ road: this.road, seed: trackSeed, mode: traffic, rows });
    this.traffic = this.flow.cars;
    this.lastTraffic = this.flow.front(); // the front-most traffic car: past it, the track is cleared

    this.cars = this.#createCars({ population, mutation, brain, brains, elite, randomShare, parents, crossover, rng });
    for (const car of this.cars) {
      car.bestGain = 0;
      car.stall = 0;
    }

    this.frame = 0;
    this.trafficTravel = 0;
    this.finished = false;
    this.cleared = false;
    this.leader = this.cars[0];
  }

  #createCars({ population, mutation, brain, brains, elite, randomShare, parents, crossover, rng }) {
    const x = this.road.getLaneCenter(Math.floor(LANES / 2), START_Y);
    const make = (type, carBrain, color) =>
      new Car(x, START_Y, CAR_W, CAR_H, {
        type,
        maxSpeed: AI_SPEED,
        brain: carBrain,
        color,
        penalties: this.penalties,
        architecture: this.architecture,
      });
    const shape = brainShape(this.architecture);
    const copy = () => (brain ? NeuralNetwork.clone(brain) : new NeuralNetwork(shape, rng));

    if (this.mode === 'drive') return [make('keys', copy(), '#f472b6')];
    if (this.mode === 'demo') return [make('ai', copy(), '#22d3ee')];

    const generation = brains ?? createPopulation({ brain, shape, parents, crossover, population, mutation, randomShare, rng });
    const cars = generation.map((carBrain) => make('ai', carBrain));
    cars[0].isElite = brains ? elite : Boolean(brain);
    return cars;
  }

  /** Advances one frame. Returns true once the run is over. */
  step() {
    if (this.finished) return true;
    this.frame++;

    this.flow.step();
    this.trafficTravel = this.flow.travel; // how far traffic has gone on average, for the stall rule
    this.lastTraffic = this.flow.front();

    // Each car only needs the borders it can touch or its rays can reach (on a straight road: both lines).
    const { rayLength, raySpread } = this.architecture;
    const ahead = rayLength + CAR_H;
    const behind = CAR_H + rayLength * Math.max(0, -Math.cos((raySpread * Math.PI) / 360)); // rays past 90° look back
    for (const car of this.cars) car.update(this.road.bordersNear(car.y - ahead, car.y + behind), this.traffic);
    this.leader = this.#pickLeader();

    if (this.mode !== 'drive') this.#dropStalledCars();
    if (this.mode === 'train') this.#dropStragglers();

    this.cleared = this.cars.some((c) => this.hasCleared(c));
    this.finished = this.cleared || this.frame >= MAX_FRAMES || this.cars.every((c) => c.damaged);
    return this.finished;
  }

  /** True if `car` made it past the last traffic car. */
  hasCleared(car) {
    return !car.damaged && car.y < this.lastTraffic.y - CLEAR_MARGIN;
  }

  /** The car that cleared the track, if one did, otherwise the highest fitness (see bestIndex). */
  bestCar() {
    const cars = this.cars;
    return cars[bestIndex(cars.map((c) => c.fitness), cars.map((c) => (this.hasCleared(c) ? 1 : 0)))];
  }

  aliveCount() {
    return this.cars.filter((c) => !c.damaged).length;
  }

  /** How many traffic cars the leader has left behind. */
  overtakenCount() {
    return this.traffic.filter((t) => t.y > this.leader.y + CAR_H).length;
  }

  dispose() {
    for (const car of this.cars) car.dispose();
  }

  /** Front-most living car, or the furthest car if all of them are out. */
  #pickLeader() {
    let leader = null;
    for (const car of this.cars) {
      if (!car.damaged && (!leader || car.y < leader.y)) leader = car;
    }
    return leader ?? this.bestCar();
  }

  /** A car that stops gaining ground on the traffic (parked, tailgating, crawling, reversing) is taken out. */
  #dropStalledCars() {
    for (const car of this.cars) {
      if (car.damaged) continue;
      const gain = car.progress - this.trafficTravel;
      if (gain >= car.bestGain + STALL_GAIN) {
        car.bestGain = gain;
        car.stall = 0;
      } else if (++car.stall > STALL_FRAMES) {
        car.kill('stalled');
      }
    }
  }

  /** Cars far behind the leader can't win this generation; dropping them keeps runs short. The elite is never dropped. */
  #dropStragglers() {
    if (this.leader.damaged) return;
    for (const car of this.cars) {
      if (!car.damaged && !car.isElite && car.y - this.leader.y > BEHIND_LIMIT) car.kill('behind');
    }
  }
}
