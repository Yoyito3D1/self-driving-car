import { NeuralNetwork } from './network.js';

const KEY = 'self-driving-car:v1';

/** Returns { brain, fitness, generation, trackSeed } or null. A broken entry is ignored. */
export function loadState() {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const data = JSON.parse(raw);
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

export function saveState(state) {
  try {
    localStorage.setItem(KEY, JSON.stringify(state));
  } catch {
    // Storage full or disabled (e.g. private mode): training still works, it just won't persist.
  }
}

export function clearState() {
  localStorage.removeItem(KEY);
}
