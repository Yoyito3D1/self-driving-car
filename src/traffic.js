/** Small, fast seeded PRNG so every generation faces exactly the same traffic. */
export function mulberry32(seed) {
  let s = seed >>> 0;
  return function next() {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(items, rng) {
  const a = [...items];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/**
 * Builds a deterministic list of traffic cars: rows ahead of the start line,
 * each blocking 1 or 2 lanes (never all of them).
 * Returns plain data: [{ row, lane, y }], so it can be tested without a canvas.
 */
export function generateTrafficLayout({
  seed,
  laneCount = 3,
  rows = 40,
  startY = -100,
  minGap = 200,
  maxGap = 300,
} = {}) {
  const rng = mulberry32(seed);
  const allLanes = [...Array(laneCount).keys()];
  const cars = [];
  let y = startY;
  let prevFree = null;

  for (let row = 0; row < rows; row++) {
    // Ease in: the first rows block a single lane.
    const maxBlocked = Math.min(laneCount - 1, row < 2 ? 1 : 2);
    const blockedCount = 1 + Math.floor(rng() * maxBlocked);
    const blocked = shuffle(allLanes, rng).slice(0, blockedCount).sort((a, b) => a - b);
    const free = allLanes.filter((lane) => !blocked.includes(lane));

    // If the only gap jumps across the road, leave extra room to get there.
    if (prevFree && prevFree.length === 1 && free.length === 1 && Math.abs(free[0] - prevFree[0]) > 1) {
      y -= 120;
    }

    for (const lane of blocked) {
      cars.push({ row, lane, y: Math.round(y + (rng() - 0.5) * 20) });
    }

    prevFree = free;
    y -= minGap + rng() * (maxGap - minGap);
  }
  return cars;
}
