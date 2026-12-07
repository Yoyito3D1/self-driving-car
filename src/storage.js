import { NeuralNetwork } from './network.js';
import { DEFAULT_ARCHITECTURE, brainFits, brainShape, parseArchitecture } from './car.js';
import { parseHistory } from './history.js';
import { ROADS, TRAFFIC_MODES } from './config.js';

// v2: a saved state with no brain now means "chose random" (Reset brain); v1 saved that on every first visit.
// v3: #19 moved traffic off its lane centres, so a saved record no longer means what it says on its track.
const KEY = 'self-driving-car:v3';

// Saved state format, shared by localStorage and brain files written by `npm run train`:
// { brain, architecture, fitness, fitnessMode, traffic, road, generation, trackSeed, history }
// `architecture` is the sensors and network the brain was made for (issue #13; see car.js). `history` feeds the
// progress chart (see history.js). `fitnessMode` says how `fitness` (the record) was scored: 'distance' or 'smooth'
// (issue #12), `traffic` in which traffic it was set: 'calm', 'normal' or 'chaotic' (issue #14), and `road` on which
// road: 'straight' or 'curvy' (issue #15). All five are optional, so older saves still load (default network, scored
// by distance, calm traffic, straight road).

export function serializeState({
  brain,
  architecture = DEFAULT_ARCHITECTURE,
  fitness,
  fitnessMode = 'distance',
  traffic = 'calm',
  road = 'straight',
  generation,
  trackSeed,
  history = [],
}) {
  return JSON.stringify({ brain, architecture, fitness, fitnessMode, traffic, road, generation, trackSeed, history });
}

/**
 * Turns parsed JSON into { brain, architecture, fitness, fitnessMode, traffic, road, generation, trackSeed, history },
 * or null if it is broken (a nonsense architecture included).
 */
export function parseState(data) {
  if (!data || typeof data !== 'object') return null;
  const architecture = data.architecture === undefined ? parseArchitecture(DEFAULT_ARCHITECTURE) : parseArchitecture(data.architecture);
  if (!architecture) return null;
  try {
    return {
      brain: data.brain ? NeuralNetwork.fromJSON(data.brain) : null,
      architecture,
      fitness: Number.isFinite(data.fitness) && data.fitness >= 0 ? data.fitness : 0,
      fitnessMode: data.fitnessMode === 'smooth' ? 'smooth' : 'distance',
      traffic: Object.hasOwn(TRAFFIC_MODES, data.traffic ?? '') ? data.traffic : 'calm',
      road: ROADS.includes(data.road) ? data.road : 'straight',
      generation: Number.isSafeInteger(data.generation) && data.generation >= 1 ? data.generation : 1,
      trackSeed: Number.isInteger(data.trackSeed) ? data.trackSeed : null,
      history: parseHistory(data.history),
    };
  } catch {
    return null;
  }
}

/**
 * The record a saved state brings to training on `trackSeed` with `fitnessMode`, in `traffic` on `road`: its fitness if it
 * was scored there the same way, otherwise 0 (a smooth score and a distance aren't comparable, nor are two roads).
 */
export function recordFor(state, { trackSeed, fitnessMode, traffic = 'calm', road = 'straight' }) {
  const same =
    state &&
    state.trackSeed === trackSeed &&
    state.fitnessMode === fitnessMode &&
    (state.traffic ?? 'calm') === traffic &&
    (state.road ?? 'straight') === road;
  return same ? state.fitness : 0;
}

/**
 * Should the page start from the pre-trained brain? Yes on a first visit, when the saved data is
 * unreadable, or when the saved brain doesn't fit the network saved with it (e.g. a brain from before #13 with an
 * older network). A saved state with no brain means
 * the visitor chose random networks ("Reset brain"), so that choice is kept.
 */
export function needsPretrained(stored) {
  return !stored || (stored.brain !== null && !brainFits(stored.brain, stored.architecture ?? DEFAULT_ARCHITECTURE));
}

/** File name for an exported brain, e.g. brain-gen250-track2010.json (generations trained, training track). */
export function brainFileName({ generation, trackSeed }) {
  const trained = Math.max(0, (Number(generation) || 1) - 1);
  return `brain-gen${trained}${Number.isInteger(trackSeed) ? `-track${trackSeed}` : ''}.json`;
}

/**
 * Reads a brain file (exported from the page or written by `npm run train`).
 * Returns { state } (with the brain's own architecture) if it holds a usable brain, otherwise { error } with a
 * message for the visitor.
 */
export function readBrainFile(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    return { error: 'This is not a JSON file.' };
  }
  const state = data && typeof data === 'object' && !Array.isArray(data) && 'brain' in data ? parseState(data) : null;
  if (state === null && data?.brain && data.architecture !== undefined && !parseArchitecture(data.architecture)) {
    return { error: "This brain's sensors and layers are outside what this page supports." };
  }
  if (!state) return { error: 'This is not a brain file: its format is not recognised.' };
  if (!state.brain) return { error: 'This file has no brain in it.' };
  if (!brainFits(state.brain, state.architecture)) {
    const shape = (s) => s.join(' → ');
    return {
      error:
        `This brain has the shape ${shape(NeuralNetwork.shape(state.brain))}, ` +
        `but the sensors and layers saved with it need ${shape(brainShape(state.architecture))}.`,
    };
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
