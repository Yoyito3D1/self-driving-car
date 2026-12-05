import { NeuralNetwork } from './network.js';
import { BRAIN_SHAPE } from './car.js';
import { parseHistory } from './history.js';

// v2: a saved state with no brain now means "chose random" (Reset brain); v1 saved that on every first visit.
const KEY = 'self-driving-car:v2';

// Saved state format, shared by localStorage and brain files written by `npm run train`:
// { brain, fitness, generation, trackSeed, history }
// `history` feeds the progress chart (see history.js); it is optional, so older saves still load.

export function serializeState({ brain, fitness, generation, trackSeed, history = [] }) {
  return JSON.stringify({ brain, fitness, generation, trackSeed, history });
}

/** Turns parsed JSON into { brain, fitness, generation, trackSeed, history }, or null if it is broken. */
export function parseState(data) {
  if (!data || typeof data !== 'object') return null;
  try {
    return {
      brain: data.brain ? NeuralNetwork.fromJSON(data.brain) : null,
      fitness: Number(data.fitness) || 0,
      generation: Number(data.generation) || 1,
      trackSeed: Number.isInteger(data.trackSeed) ? data.trackSeed : null,
      history: parseHistory(data.history),
    };
  } catch {
    return null;
  }
}

/** True if `brain` has the shape of the current network (brains saved by an older version may not). */
export function brainFitsCurrentNetwork(brain) {
  const shape = NeuralNetwork.shape(brain);
  return shape.length === BRAIN_SHAPE.length && shape.every((n, i) => n === BRAIN_SHAPE[i]);
}

/**
 * Should the page start from the pre-trained brain? Yes on a first visit, when the saved data is
 * unreadable, or when the saved brain is from an older network. A saved state with no brain means
 * the visitor chose random networks ("Reset brain"), so that choice is kept.
 */
export function needsPretrained(stored) {
  return !stored || (stored.brain !== null && !brainFitsCurrentNetwork(stored.brain));
}

/** The state saved in this browser, or null. A broken entry is ignored. */
export function loadState() {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? parseState(JSON.parse(raw)) : null;
  } catch {
    return null;
  }
}

export function saveState(state) {
  try {
    localStorage.setItem(KEY, serializeState(state));
  } catch {
    // Storage full or disabled (e.g. private mode): training still works, it just won't persist.
  }
}
