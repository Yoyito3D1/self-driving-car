// Training without a browser: runs generations back to back as fast as the CPU allows.
// Used by `npm run train` (scripts/train.js).
import { Simulation, chooseParent, createPopulation } from './simulation.js';
import { isHeldOut } from './benchmark.js';

/**
 * Runs up to `generations` generations and returns the best brain.
 *
 * Each generation drives the same population on `tracksPerGeneration` tracks (seed, seed + 1, …);
 * a brain's fitness is its average distance over them. Training on several tracks is slower,
 * but rewards brains that can drive rather than brains that memorised one layout.
 *
 * When the best brain clears all of the generation's tracks, training moves on to the next ones,
 * and stops once `tracks` tracks have been cleared in total.
 *
 * `onGeneration(report, parent)` is called after every generation, with
 * report = { generation, trackSeed, seeds, best, record, cleared, overtaken, traffic, frames }.
 */
export function train({
  generations = 100,
  population = 150,
  mutation = 0.15,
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
  let parent = { brain, record };
  let trackSeed = seed;
  let tracksCleared = 0;
  let generation = startGeneration - 1;

  while (generation < startGeneration - 1 + generations) {
    generation++;
    const seeds = Array.from({ length: tracksPerGeneration }, (_, i) => trackSeed + i);
    if (seeds.some(isHeldOut)) {
      throw new Error(`Track seed ${seeds.find(isHeldOut)} is held out for the benchmark; train on lower seeds.`);
    }

    const brains = createPopulation({ brain: parent.brain, population, mutation, rng });
    const runs = seeds.map((s) => {
      const sim = new Simulation({ trackSeed: s, brains, elite: Boolean(parent.brain), rows });
      while (!sim.step());
      return sim;
    });

    // Average distance per brain over all tracks; the first best wins ties (keeps the elite stable).
    const fitness = brains.map((_, i) => runs.reduce((sum, sim) => sum + sim.cars[i].fitness, 0) / runs.length);
    const bestIndex = fitness.indexOf(Math.max(...fitness));
    const best = { brain: brains[bestIndex], fitness: fitness[bestIndex] };
    const cleared = runs.every((sim) => sim.hasCleared(sim.cars[bestIndex]));

    parent = chooseParent(parent, best);
    onGeneration(
      {
        generation,
        trackSeed,
        seeds,
        best: best.fitness,
        record: parent.record,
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
      parent = { brain: parent.brain, record: 0 };
    }
  }

  return { brain: parent.brain, record: parent.record, generation, trackSeed, tracksCleared };
}
