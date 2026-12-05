// Measures how well a brain drives on tracks it has never seen.
import { Simulation } from './simulation.js';
import { BENCHMARK_TRACKS, HELD_OUT_SEED_START } from './config.js';

export const isHeldOut = (seed) => seed >= HELD_OUT_SEED_START;

/** The fixed benchmark tracks: always the same seeds, all in the held-out range. */
export function benchmarkSeeds(count = BENCHMARK_TRACKS) {
  return Array.from({ length: count }, (_, i) => HELD_OUT_SEED_START + i * 7919);
}

/**
 * Drives `brain` alone on each benchmark track (same rules as Demo mode) and returns
 * { tracks, cleared, clearedRate, averageDistance, averageOvertaken, results }.
 * averageOvertaken is the average fraction of traffic left behind (0 to 1).
 */
export function benchmark(brain, { tracks = BENCHMARK_TRACKS, rows } = {}) {
  const results = benchmarkSeeds(tracks).map((seed) => {
    const sim = new Simulation({ mode: 'demo', trackSeed: seed, brain, rows });
    while (!sim.step());
    const car = sim.cars[0];
    return {
      seed,
      cleared: sim.cleared,
      distance: car.fitness,
      overtaken: sim.overtakenCount(),
      traffic: sim.traffic.length,
    };
  });

  const average = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const cleared = results.filter((r) => r.cleared).length;
  return {
    tracks,
    cleared,
    clearedRate: cleared / tracks,
    averageDistance: average(results.map((r) => r.distance)),
    averageOvertaken: average(results.map((r) => r.overtaken / r.traffic)),
    results,
  };
}
