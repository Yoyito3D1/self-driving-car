import { NeuralNetwork } from './network.js';

const KEY = 'self-driving-car:v1';

// Saved state format, shared by localStorage and brain files written by `npm run train`:
// { brain, fitness, generation, trackSeed }

export function serializeState({ brain, fitness, generation, trackSeed }) {
  return JSON.stringify({ brain, fitness, generation, trackSeed });
}

/** Turns parsed JSON into { brain, fitness, generation, trackSeed }, or null if it is broken. */
export function parseState(data) {
  if (!data || typeof data !== 'object') return null;
  try {
    return {
      brain: data.brain ? NeuralNetwork.fromJSON(data.brain) : null,
      fitness: Number(data.fitness) || 0,
      generation: Number(data.generation) || 1,
      trackSeed: Number.isInteger(data.trackSeed) ? data.trackSeed : null,
    };
  } catch {
    return null;
  }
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

export function clearState() {
  localStorage.removeItem(KEY);
}
