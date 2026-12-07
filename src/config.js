// All simulation tunables in one place. Units: pixels and frames.

export const ROAD_WIDTH = 240;
export const LANES = 3;

/**
 * Road shape (issue #15): 'straight' (the original) or 'curvy'. A curvy road's centre line is `terms` sine waves
 * with seeded amplitudes (px), wavelengths (px of y) and phases, scaled down if needed so the road is never steeper
 * than maxSlope (sideways px per px up the road). It eases in over easeIn px from the start line, so cars start
 * on a straight stretch, and it never turns back down, so progress up the road (y) still ranks the cars.
 */
export const ROAD = 'straight';
export const ROADS = ['straight', 'curvy'];
export const CURVES = { terms: 2, amplitude: [80, 140], wavelength: [2500, 5000], maxSlope: 0.35, easeIn: 1500 };
/**
 * Px of y per border segment on a curvy road (the borders are straight segments between these points). With
 * wavelengths of 2,500 px or more, an 80 px chord strays under 1 px from the curve.
 */
export const CURVE_STEP = 80;

export const CAR_W = 30;
export const CAR_H = 50;
export const START_Y = 100;
export const AI_SPEED = 3.5;

export const TRAFFIC_SPEED = 2;
export const TRAFFIC_ROWS = 40;
export const TRAFFIC_COLORS = ['#a78bfa', '#f472b6', '#fb923c', '#4ade80', '#facc15'];
/**
 * Px a traffic car sits off its lane centre (issue #19), so a car can't sit on a lane line and never steer. Two cars
 * side by side lean towards each other by up to TRAFFIC_SQUEEZE, which usually closes the gap between them; a car on
 * its own drifts either way by up to TRAFFIC_DRIFT. Both stay under (lane width − CAR_W) / 2 = 21: traffic never
 * leaves its lane, and every row keeps a gap at least 90 px wide.
 */
export const TRAFFIC_DRIFT = 8;
export const TRAFFIC_SQUEEZE = 14;

/**
 * How traffic drives (issue #14). 'calm': every car at TRAFFIC_SPEED, never changing lanes.
 * Otherwise each car cruises at TRAFFIC_SPEED ± speedSpread and changes lanes every laneChangeEvery frames
 * ([min, max]), when the lane is clear. Every mode starts from the same layout.
 */
export const TRAFFIC = 'calm';
export const TRAFFIC_MODES = {
  calm: { speedSpread: 0, laneChangeEvery: null },
  normal: { speedSpread: 0.3, laneChangeEvery: [600, 1500] },
  chaotic: { speedSpread: 0.6, laneChangeEvery: [200, 600] },
};
/** Px between bumpers under which a traffic car drops to the speed of the car ahead (and below it at half that). */
export const TRAFFIC_SAFE_GAP = 60;
/** Px ahead and behind that must be free of traffic in the lane a car moves into (and in one other lane). */
export const LANE_CHANGE_WINDOW = 150;
/**
 * Px between traffic cars (centre to centre) under which cars filling every lane count as a wall the AI can't get
 * through. The layout never builds one (its rows are at least 190 px apart), and moving traffic never closes one.
 */
export const WALL_GAP = 190;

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
