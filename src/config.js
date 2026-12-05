// All simulation tunables in one place. Units: pixels and frames.

export const ROAD_WIDTH = 240;
export const LANES = 3;

export const CAR_W = 30;
export const CAR_H = 50;
export const START_Y = 100;
export const AI_SPEED = 3.5;

export const TRAFFIC_SPEED = 2;
export const TRAFFIC_ROWS = 40;
export const TRAFFIC_COLORS = ['#a78bfa', '#f472b6', '#fb923c', '#4ade80', '#facc15'];

/** A car must gain STALL_GAIN px on the traffic within STALL_FRAMES frames, or it is taken out. */
export const STALL_FRAMES = 300;
export const STALL_GAIN = 60;
/** Px behind the leader before a car is dropped (training only). */
export const BEHIND_LIMIT = 500;
/** Px ahead of the last traffic car to clear the track. */
export const CLEAR_MARGIN = 200;
/** Safety net: no run lasts longer than this. */
export const MAX_FRAMES = 20000;

export const PX_PER_METRE = 10;

/**
 * The car's sensors and network (issue #13). These defaults are what the demo brain was trained with;
 * the page and the trainer can choose others within the limits ([min, max]). Ray spread is in degrees.
 */
export const SENSOR_RAYS = 5;
export const RAY_LENGTH = 160;
export const RAY_SPREAD = 90;
export const HIDDEN_LAYERS = [6];
export const ARCHITECTURE_LIMITS = {
  rays: [3, 15],
  rayLength: [60, 400],
  raySpread: [10, 270], // at 360° the first and last rays would point the same way
  hiddenLayers: [1, 3],
  hiddenSize: [1, 16],
};

/**
 * Track seeds from here up are held out for the benchmark and never used for training.
 * Training and the page pick random seeds below this.
 */
export const HELD_OUT_SEED_START = 1_000_000_000;
export const BENCHMARK_TRACKS = 50;

/**
 * Adaptive mutation (opt-in): every MUTATION_PATIENCE generations without a new record, mutation × MUTATION_BOOST,
 * up to MUTATION_MAX. 15 tested better than 5, which disrupted runs that were still making slow progress.
 */
export const MUTATION_PATIENCE = 15;
export const MUTATION_BOOST = 1.5;
export const MUTATION_MAX = 0.5;
/** Share of each generation that is brand-new random brains. */
export const RANDOM_SHARE = 0.05;
/**
 * Parents of the next generation: the record holder plus the generation's best other brains, up to PARENTS.
 * With CROSSOVER, a child mixes the weights of two of them. 1 parent = the classic one-parent algorithm.
 * 5 with crossover cleared the training track in 16 of 32 runs against 7 of 32, and generalised better (issue #9).
 * More parents without crossover did not help, and 10 with crossover was worse.
 */
export const PARENTS = 5;
export const CROSSOVER = true;

/**
 * Fitness: 'distance' (how far the car got) or 'smooth' (distance minus penalties, issue #12).
 * Smooth fitness subtracts STEERING_PENALTY px (0.2 m) every time the car starts, stops or switches steering,
 * and BRAKING_PENALTY px for every frame it brakes or reverses. Penalties take at most half the distance,
 * so distance stays the main term.
 */
export const FITNESS = 'distance';
export const STEERING_PENALTY = 2;
export const BRAKING_PENALTY = 1;
