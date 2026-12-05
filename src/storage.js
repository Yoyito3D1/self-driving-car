import { NeuralNetwork } from './network.js';
import { BRAIN_SHAPE } from './car.js';
import { parseHistory } from './history.js';

// v2: a saved state with no brain now means "chose random" (Reset brain); v1 saved that on every first visit.
const KEY = 'self-driving-car:v2';

// Saved state format, shared by localStorage and brain files written by `npm run train`:
// { brain, fitness, fitnessMode, generation, trackSeed, history }
// `history` feeds the progress chart (see history.js). `fitnessMode` says how `fitness` (the record) was scored:
// 'distance' or 'smooth' (issue #12). Both are optional, so older saves still load (as 'distance').

export function serializeState({ brain, fitness, fitnessMode = 'distance', generation, trackSeed, history = [] }) {
  return JSON.stringify({ brain, fitness, fitnessMode, generation, trackSeed, history });
}

/** Turns parsed JSON into { brain, fitness, fitnessMode, generation, trackSeed, history }, or null if it is broken. */
export function parseState(data) {
  if (!data || typeof data !== 'object') return null;
  try {
    return {
      brain: data.brain ? NeuralNetwork.fromJSON(data.brain) : null,
      fitness: Number.isFinite(data.fitness) && data.fitness >= 0 ? data.fitness : 0,
      fitnessMode: data.fitnessMode === 'smooth' ? 'smooth' : 'distance',
      generation: Number.isSafeInteger(data.generation) && data.generation >= 1 ? data.generation : 1,
      trackSeed: Number.isInteger(data.trackSeed) ? data.trackSeed : null,
      history: parseHistory(data.history),
    };
  } catch {
    return null;
  }
}

/**
 * The record a saved state brings to training on `trackSeed` with `fitnessMode`: its fitness if it was scored
 * on that track the same way, otherwise 0 (a smooth score and a distance aren't comparable).
 */
export function recordFor(state, { trackSeed, fitnessMode }) {
  return state && state.trackSeed === trackSeed && state.fitnessMode === fitnessMode ? state.fitness : 0;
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

/** File name for an exported brain, e.g. brain-gen250-track2010.json (generations trained, training track). */
export function brainFileName({ generation, trackSeed }) {
  const trained = Math.max(0, (Number(generation) || 1) - 1);
  return `brain-gen${trained}${Number.isInteger(trackSeed) ? `-track${trackSeed}` : ''}.json`;
}

/**
 * Reads a brain file (exported from the page or written by `npm run train`).
 * Returns { state } if it holds a brain for the current network, otherwise { error } with a message for the visitor.
 */
export function readBrainFile(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    return { error: 'This is not a JSON file.' };
  }
  const state = data && typeof data === 'object' && !Array.isArray(data) && 'brain' in data ? parseState(data) : null;
  if (!state) return { error: 'This is not a brain file: its format is not recognised.' };
  if (!state.brain) return { error: 'This file has no brain in it.' };
  if (!brainFitsCurrentNetwork(state.brain)) {
    const shape = (s) => s.join(' → ');
    return { error: `This brain has the shape ${shape(NeuralNetwork.shape(state.brain))}; this version needs ${shape(BRAIN_SHAPE)}.` };
  }
  return { state };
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

/** Saves the state; false if the browser refused (storage full or disabled). */
export function saveState(state) {
  try {
    localStorage.setItem(KEY, serializeState(state));
    return true;
  } catch {
    // Storage full or disabled (e.g. private mode): training still works, it just won't persist.
    return false;
  }
}
