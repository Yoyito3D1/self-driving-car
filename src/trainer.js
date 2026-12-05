// Training without a browser: runs generations back to back as fast as the CPU allows.
// Used by `npm run train` (scripts/train.js).
import { Simulation, chooseParent } from './simulation.js';

/**
 * Runs up to `generations` generations and returns the best brain.
 * After a track is cleared, training moves to the next seed (seed + 1, seed + 2, …)
 * and stops once `tracks` tracks have been cleared.
 *
 * `onGeneration(report, parent)` is called after every generation, with
 * report = { generation, trackSeed, best, record, cleared, overtaken, traffic, frames }.
 */
export function train({
  generations = 100,
  population = 150,
  mutation = 0.15,
  seed = 1,
  tracks = 1,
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
    const sim = new Simulation({ population, mutation, trackSeed, brain: parent.brain, rng, rows });
    while (!sim.step());

    const best = sim.bestCar();
    parent = chooseParent(parent, best);
    onGeneration(
      {
        generation,
        trackSeed,
        best: best.fitness,
        record: parent.record,
        cleared: sim.cleared,
        overtaken: sim.overtakenCount(),
        traffic: sim.traffic.length,
        frames: sim.frame,
      },
      parent,
    );

    if (sim.cleared) {
      tracksCleared++;
      if (tracksCleared >= tracks) break;
      // New track: keep the brain, but the record from the old track doesn't apply.
      trackSeed++;
      parent = { brain: parent.brain, record: 0 };
    }
  }

  return { brain: parent.brain, record: parent.record, generation, trackSeed, tracksCleared };
}
