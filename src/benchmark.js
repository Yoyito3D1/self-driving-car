// Measures how well a brain drives on tracks it has never seen.
import { Simulation } from './simulation.js';
import { BENCHMARK_TRACKS, HELD_OUT_SEED_START, PX_PER_METRE } from './config.js';

export const isHeldOut = (seed) => seed >= HELD_OUT_SEED_START;

/** The fixed benchmark tracks: always the same seeds, all in the held-out range. */
export function benchmarkSeeds(count = BENCHMARK_TRACKS) {
  return Array.from({ length: count }, (_, i) => HELD_OUT_SEED_START + i * 7919);
}

/**
 * Drives `brain` (with its `architecture`, default: the default network; in `traffic`, default: calm; on `road`, default: straight) alone on each benchmark track (same rules as Demo mode) and returns
 * { tracks, cleared, clearedRate, averageDistance, averageOvertaken, steeringPerKm, brakingPerKm, results }.
 * averageOvertaken is the average fraction of traffic left behind (0 to 1). steeringPerKm and brakingPerKm
 * (steering changes and braking frames per km driven) measure how smoothly it drives: lower is smoother.
 */
export function benchmark(brain, { tracks = BENCHMARK_TRACKS, architecture, traffic, road, rows } = {}) {
  const results = benchmarkSeeds(tracks).map((seed) => {
    const sim = new Simulation({ mode: 'demo', trackSeed: seed, brain, architecture, traffic, road, rows });
    while (!sim.step());
    const car = sim.cars[0];
    return {
      seed,
      cleared: sim.cleared,
      distance: car.progress,
      steeringChanges: car.steeringChanges,
      brakingFrames: car.brakingFrames,
      overtaken: sim.overtakenCount(),
      traffic: sim.traffic.length,
    };
  });

  const average = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const cleared = results.filter((r) => r.cleared).length;
  const total = (key) => results.reduce((sum, r) => sum + r[key], 0);
  const km = total('distance') / PX_PER_METRE / 1000;
  const perKm = (count) => (km > 0 ? count / km : 0);
  return {
    tracks,
    cleared,
    clearedRate: cleared / tracks,
    averageDistance: average(results.map((r) => r.distance)),
    averageOvertaken: average(results.map((r) => r.overtaken / r.traffic)),
    steeringPerKm: perKm(total('steeringChanges')),
    brakingPerKm: perKm(total('brakingFrames')),
    results,
  };
}
