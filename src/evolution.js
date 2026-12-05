// The genetic algorithm: who becomes the next parent, and how the next generation is made from it.
import { NeuralNetwork } from './network.js';
import { BRAIN_SHAPE } from './car.js';
import { MUTATION_BOOST, MUTATION_MAX, MUTATION_PATIENCE } from './config.js';

/**
 * Elitism: the next parent is the generation's best car only if it matches or beats the record.
 * `parent` is { brain, record, stagnation }; `best` is anything with { brain, fitness }.
 * `stagnation` counts generations in a row that didn't beat the record (matching it isn't progress).
 */
export function chooseParent(parent, best) {
  const stagnation = parent.stagnation ?? 0;
  if (!parent.brain || best.fitness > parent.record) {
    return { brain: best.brain, record: best.fitness, stagnation: 0 };
  }
  if (best.fitness === parent.record) {
    // Same score (usually the elite again): take the newest brain, but it's still no progress.
    return { brain: best.brain, record: parent.record, stagnation: stagnation + 1 };
  }
  return { ...parent, stagnation: stagnation + 1 };
}

/**
 * Mutation rate for the next generation. While training improves it stays at `base`;
 * every `patience` generations without progress it is multiplied by `factor`, up to `max`.
 * The bigger jumps help the population escape a plateau; it drops back to `base` on the next record.
 */
export function adaptiveMutation(
  base,
  stagnation,
  { patience = MUTATION_PATIENCE, factor = MUTATION_BOOST, max = MUTATION_MAX } = {},
) {
  const boosted = base * factor ** Math.floor(stagnation / patience);
  return Math.max(base, Math.min(max, boosted));
}

/**
 * The brains for one generation: an unchanged copy of `brain` first (elitism), then mutated copies,
 * and finally a share of completely random newcomers, which keep some variety in the population.
 * With no brain, every one is random.
 */
export function createPopulation({ brain = null, population = 150, mutation = 0.15, randomShare = 0, rng = Math.random } = {}) {
  const newcomers = brain ? Math.min(Math.round(population * randomShare), population - 1) : 0;
  return Array.from({ length: population }, (_, i) => {
    if (!brain || i >= population - newcomers) return new NeuralNetwork(BRAIN_SHAPE, rng);
    const copy = NeuralNetwork.clone(brain);
    if (i > 0) NeuralNetwork.mutate(copy, mutation, rng);
    return copy;
  });
}
