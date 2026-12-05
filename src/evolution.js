// The genetic algorithm: who becomes the next parent, and how the next generation is made from it.
import { NeuralNetwork } from './network.js';
import { BRAIN_SHAPE } from './car.js';
import { MUTATION_BOOST, MUTATION_MAX, MUTATION_PATIENCE } from './config.js';

/**
 * Elitism: the next parent is the generation's best car only if it matches or beats the record, or cleared the
 * track (with smooth fitness, a car that zig-zagged past the last traffic can score below a smoother one that got
 * stuck; clearing is still the bigger step).
 * `parent` is { brain, record, stagnation }; `best` is anything with { brain, fitness, cleared? }.
 * `stagnation` counts generations in a row that didn't beat the record (matching it isn't progress).
 */
export function chooseParent(parent, best) {
  const stagnation = parent.stagnation ?? 0;
  if (!parent.brain || best.fitness > parent.record || best.cleared) {
    return { brain: best.brain, record: best.fitness, stagnation: 0 };
  }
  if (best.fitness === parent.record) {
    // Same score (usually the elite again): take the newest brain, but it's still no progress.
    return { brain: best.brain, record: parent.record, stagnation: stagnation + 1 };
  }
  return { ...parent, stagnation: stagnation + 1 };
}

/**
 * Index of the generation's best brain: the one that cleared the most tracks (`cleared[i]`), then the highest
 * fitness; the first wins ties, which keeps the elite (car 0). Clearing comes first because a fitness with
 * penalties can rank a smoother car that didn't clear above the one that did.
 */
export function bestIndex(fitness, cleared = fitness.map(() => 0)) {
  let best = 0;
  for (let i = 1; i < fitness.length; i++) {
    if (cleared[i] > cleared[best] || (cleared[i] === cleared[best] && fitness[i] > fitness[best])) best = i;
  }
  return best;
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
 * The parents of the next generation: the elite (the record holder, see chooseParent) first, then the
 * generation's best other brains, up to `k` in all. `brains[i]` scored `fitness[i]`; ties keep car order.
 * Copies of the elite (car 0 drives one) are left out, compared by weights: it is often a different object.
 */
export function parentPool({ elite = null, brains, fitness, k = 1 }) {
  const eliteWeights = elite && JSON.stringify(elite.levels);
  const ranked = brains
    .map((brain, i) => ({ brain, fitness: fitness[i], i }))
    .sort((a, b) => b.fitness - a.fitness || a.i - b.i)
    .map((r) => r.brain)
    .filter((brain) => brain !== elite && JSON.stringify(brain.levels) !== eliteWeights);
  return (elite ? [elite, ...ranked] : ranked).slice(0, Math.max(1, k));
}

/**
 * The brains for one generation: an unchanged copy of `brain` first (elitism), then mutated children,
 * and finally a share of completely random newcomers, which keep some variety in the population.
 * With no brain, every one is random, with `shape` (default: the parent's shape, or the default network).
 *
 * Each child copies a parent picked at random from `parents` (default: just `brain`). With `crossover`,
 * it takes every weight from one of two random parents instead. Then it is mutated.
 * With a single parent no extra random numbers are drawn, so the result is the classic one-parent algorithm.
 */
export function createPopulation({
  brain = null,
  shape = brain ? NeuralNetwork.shape(brain) : BRAIN_SHAPE,
  parents = brain ? [brain] : [],
  crossover = false,
  population = 150,
  mutation = 0.15,
  randomShare = 0,
  rng = Math.random,
} = {}) {
  const newcomers = brain ? Math.min(Math.round(population * randomShare), population - 1) : 0;
  const pick = () => parents[Math.floor(rng() * parents.length)];
  const child = () => {
    if (parents.length <= 1) return NeuralNetwork.clone(brain);
    const a = pick();
    if (!crossover) return NeuralNetwork.clone(a);
    const b = pick();
    return a === b ? NeuralNetwork.clone(a) : NeuralNetwork.crossover(a, b, rng);
  };
  return Array.from({ length: population }, (_, i) => {
    if (!brain || i >= population - newcomers) return new NeuralNetwork(shape, rng);
    if (i === 0) return NeuralNetwork.clone(brain);
    return NeuralNetwork.mutate(child(), mutation, rng);
  });
}
