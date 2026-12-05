/** Linear interpolation between a and b for t in [0, 1]. */
export const lerp = (a, b, t) => a + (b - a) * t;

export const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

/**
 * Intersection of segments AB and CD.
 * Returns { x, y, offset } where offset is how far along AB the hit is (0..1),
 * or null when the segments do not touch.
 */
export function getIntersection(a, b, c, d) {
  const rx = b.x - a.x;
  const ry = b.y - a.y;
  const sx = d.x - c.x;
  const sy = d.y - c.y;
  const denom = rx * sy - ry * sx;
  if (denom === 0) return null; // parallel or collinear

  const t = (sy * (c.x - a.x) - sx * (c.y - a.y)) / denom;
  const u = (ry * (c.x - a.x) - rx * (c.y - a.y)) / denom;
  if (t < 0 || t > 1 || u < 0 || u > 1) return null;

  return { x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), offset: t };
}

/** The bounding box of some points: { minX, maxX, minY, maxY }. */
export function boundingBox(points) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const { x, y } of points) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { minX, maxX, minY, maxY };
}

/**
 * False when segment PQ lies entirely to one side of the box, so it cannot cross anything inside: a cheap test
 * that skips the exact one. Everything else still gets the exact test, so results never change.
 */
export function segmentNearBox(p, q, box) {
  return !(
    (p.x < box.minX && q.x < box.minX) ||
    (p.x > box.maxX && q.x > box.maxX) ||
    (p.y < box.minY && q.y < box.minY) ||
    (p.y > box.maxY && q.y > box.maxY)
  );
}

/** True when two boxes overlap or touch. */
export const boxesTouch = (a, b) => a.minX <= b.maxX && b.minX <= a.maxX && a.minY <= b.maxY && b.minY <= a.maxY;

/** True when any edge of polygon p1 crosses any edge of polygon p2. */
export function polysIntersect(p1, p2) {
  for (let i = 0; i < p1.length; i++) {
    const a = p1[i];
    const b = p1[(i + 1) % p1.length];
    for (let j = 0; j < p2.length; j++) {
      if (getIntersection(a, b, p2[j], p2[(j + 1) % p2.length])) return true;
    }
  }
  return false;
}
