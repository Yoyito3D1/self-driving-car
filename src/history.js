// Progress over generations, for the chart in the page and the trainer's output.
// One entry per generation: { generation, best, average, cleared, trackSeed }, distances in pixels.

export const HISTORY_LIMIT = 200;

/** Best and average distance of one generation, from every car's fitness. */
export function generationStats(fitnesses) {
  if (fitnesses.length === 0) return { best: 0, average: 0 };
  return {
    best: Math.max(...fitnesses),
    average: fitnesses.reduce((sum, f) => sum + f, 0) / fitnesses.length,
  };
}

/** A new history with `entry` added, keeping only the last `limit` generations. */
export function addEntry(history, entry, limit = HISTORY_LIMIT) {
  if (limit <= 0) return [];
  return [...history, entry].slice(-limit);
}

/** The valid entries of saved history data (anything else becomes []), capped at `limit`. */
export function parseHistory(data, limit = HISTORY_LIMIT) {
  if (!Array.isArray(data)) return [];
  const valid = data.filter(
    (e) =>
      e &&
      Number.isInteger(e.generation) &&
      Number.isFinite(e.best) &&
      e.best >= 0 &&
      Number.isFinite(e.average) &&
      e.average >= 0 &&
      typeof e.cleared === 'boolean' &&
      Number.isInteger(e.trackSeed),
  );
  return valid.slice(-limit).map(({ generation, best, average, cleared, trackSeed }) => ({
    generation,
    best,
    average,
    cleared,
    trackSeed,
  }));
}
