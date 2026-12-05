// Training without a browser: runs generations back to back as fast as the CPU allows.
// Used by `npm run train` (scripts/train.js).
import { Simulation } from './simulation.js';
import { adaptiveMutation, bestIndex, chooseParent, createPopulation, parentPool } from './evolution.js';
import { CROSSOVER, FITNESS, PARENTS, RANDOM_SHARE, ROAD, TRAFFIC } from './config.js';
import { isHeldOut } from './benchmark.js';
import { generationStats } from './history.js';
import { DEFAULT_ARCHITECTURE, brainShape } from './car.js';

/**
 * Runs up to `generations` generations and returns the best brain.
 *
 * Each generation drives the same population on `tracksPerGeneration` tracks (seed, seed + 1, …);
 * a brain's fitness is its average distance over them. Training on several tracks is slower,
 * but rewards brains that can drive rather than brains that memorised one layout.
 *
 * A share of every generation is brand-new random brains (`randomShare`), which keeps some variety.
 * Children come from the record holder plus the generation's best other brains, up to `parents`;
 * with `crossover` each child mixes two of them (see createPopulation).
 * `fitness` is 'distance' or 'smooth' (see fitnessPenalties in simulation.js). `architecture` is the cars' sensors
 * and network (see car.js); a starting `brain` must fit it. `traffic` is 'calm', 'normal' or 'chaotic', `road` 'straight' or 'curvy' (see config.js).
 * With `adaptive`, the mutation rate also grows while the record stops improving (off by default:
 * it gets runs past early stalls, but in tests the resulting brains generalised worse; see issue #3).
 *
 * When the best brain clears all of the generation's tracks, training moves on to the next ones,
 * and stops once `tracks` tracks have been cleared in total.
 *
 * `onGeneration(report, parent)` is called after every generation, with
 * report = { generation, trackSeed, seeds, best, average, record, stagnation, mutation, cleared, overtaken, traffic, frames }.
 */
export function train({
  generations = 100,
  population = 150,
  mutation = 0.15,
  adaptive = false,
  randomShare = RANDOM_SHARE,
  parents = PARENTS,
  crossover = CROSSOVER,
  fitness: fitnessMode = FITNESS,
  architecture = DEFAULT_ARCHITECTURE,
  traffic = TRAFFIC,
  road = ROAD,
  seed = 1,
  tracks = 1,
  tracksPerGeneration = 1,
  brain = null,
  record = 0,
  startGeneration = 1,
  rows,
  rng = Math.random,
  onGeneration = () => {},
} = {}) {
  let parent = { brain, record, stagnation: 0 };
  let pool = brain ? [brain] : [];
  let trackSeed = seed;
  let tracksCleared = 0;
  let generation = startGeneration - 1;

  while (generation < startGeneration - 1 + generations) {
    generation++;
    const seeds = Array.from({ length: tracksPerGeneration }, (_, i) => trackSeed + i);
    if (seeds.some(isHeldOut)) {
      throw new Error(`Track seed ${seeds.find(isHeldOut)} is held out for the benchmark; train on lower seeds.`);
    }

    const rate = adaptive ? adaptiveMutation(mutation, parent.stagnation) : mutation;
    const brains = createPopulation({
      brain: parent.brain, shape: brainShape(architecture), parents: pool, crossover, population, mutation: rate, randomShare, rng,
    });
    const runs = seeds.map((s) => {
      const sim = new Simulation({ trackSeed: s, brains, elite: Boolean(parent.brain), fitness: fitnessMode, architecture, traffic, road, rows });
      while (!sim.step());
      return sim;
    });

    // Average fitness per brain over all tracks. The best is the brain that cleared the most tracks, then the
    // highest fitness; the first wins ties (keeps the elite stable).
    const fitness = brains.map((_, i) => runs.reduce((sum, sim) => sum + sim.cars[i].fitness, 0) / runs.length);
    const clears = brains.map((_, i) => runs.filter((sim) => sim.hasCleared(sim.cars[i])).length);
    const top = bestIndex(fitness, clears);
    const cleared = clears[top] === runs.length;
    const best = { brain: brains[top], fitness: fitness[top], cleared };
    const { average } = generationStats(fitness);

    parent = chooseParent(parent, best);
    pool = parentPool({ elite: parent.brain, brains, fitness, k: parents });
    onGeneration(
      {
        generation,
        trackSeed,
        seeds,
        best: best.fitness,
        average,
        record: parent.record,
        stagnation: parent.stagnation,
        mutation: rate,
        cleared,
        overtaken: runs.reduce((sum, sim) => sum + sim.overtakenCount(), 0),
        traffic: runs.reduce((sum, sim) => sum + sim.traffic.length, 0),
        frames: runs.reduce((sum, sim) => sum + sim.frame, 0),
      },
      parent,
    );

    if (cleared) {
      tracksCleared += seeds.length;
      if (tracksCleared >= tracks) break;
      // New tracks: keep the brain, but the record from the old ones doesn't apply.
      trackSeed += seeds.length;
      parent = { brain: parent.brain, record: 0, stagnation: 0 };
      pool = [parent.brain];
    }
  }

  return { brain: parent.brain, record: parent.record, generation, trackSeed, tracksCleared };
}
