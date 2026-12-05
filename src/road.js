import { CURVES, CURVE_STEP, ROADS, START_Y } from './config.js';
import { clamp, lerp } from './utils.js';
import { mulberry32 } from './traffic.js';

const FAR = 1e7;
const DASH = 22;
const DRAW_STEP = 20; // px of y between the points of a drawn curve

/**
 * A curvy road's centre line, as a sideways offset from the straight road: offset(y) and its slope dx/dy.
 * Seeded sine waves (see CURVES in config.js), eased in from `startY` and scaled so |slope| <= maxSlope.
 */
export function curveFromSeed(seed, { terms, amplitude, wavelength, maxSlope, easeIn } = CURVES, startY = START_Y) {
  const rng = mulberry32(seed ^ 0x2545f491); // its own stream: the traffic layout stays the same on every road
  const waves = Array.from({ length: terms }, () => ({
    a: lerp(amplitude[0], amplitude[1], rng()),
    k: (2 * Math.PI) / lerp(wavelength[0], wavelength[1], rng()),
    phase: rng() * 2 * Math.PI,
  }));
  // |slope| <= scale * (sum of a·k + 1.5 · sum of a / easeIn): the waves' own slope plus the ease-in's.
  const sumA = waves.reduce((s, w) => s + w.a, 0);
  const steepest = waves.reduce((s, w) => s + w.a * w.k, 0) + (1.5 * sumA) / easeIn;
  const scale = Math.min(1, maxSlope / steepest);

  const wave = (y) => waves.reduce((s, w) => s + w.a * Math.sin(w.k * y + w.phase), 0);
  const waveSlope = (y) => waves.reduce((s, w) => s + w.a * w.k * Math.cos(w.k * y + w.phase), 0);
  // Smoothstep from 0 at the start line to 1 after easeIn px up the road (y decreases going up).
  const ease = (y) => {
    const r = clamp((startY - y) / easeIn, 0, 1);
    return { value: r * r * (3 - 2 * r), slope: (-6 * r * (1 - r)) / easeIn };
  };
  return {
    offset: (y) => scale * ease(y).value * wave(y),
    slope: (y) => {
      const e = ease(y);
      return scale * (e.slope * wave(y) + e.value * waveSlope(y));
    },
  };
}

export class Road {
  /** `shape` is 'straight' or 'curvy' (see ROADS); a curvy road's curves come from `seed`. */
  constructor(x, width, laneCount = 3, { shape = 'straight', seed = 1 } = {}) {
    if (!ROADS.includes(shape)) throw new Error(`Unknown road "${shape}": use ${ROADS.join(', ')}`);
    this.x = x;
    this.width = width;
    this.laneCount = laneCount;
    this.left = x - width / 2;
    this.right = x + width / 2;
    this.curved = shape === 'curvy';
    this.curve = this.curved ? curveFromSeed(seed) : null;
    this.segments = new Map(); // curvy: border segments by index, made on first use

    const topLeft = { x: this.left, y: -FAR };
    const topRight = { x: this.right, y: -FAR };
    const bottomLeft = { x: this.left, y: FAR };
    const bottomRight = { x: this.right, y: FAR };
    this.borders = [
      [topLeft, bottomLeft],
      [topRight, bottomRight],
    ];
  }

  /** x of the middle of the road at height y. */
  centerAt(y) {
    return this.curved ? this.x + this.curve.offset(y) : this.x;
  }

  /** The road's direction at height y, as a car angle (0 = straight up; see Car#move). */
  headingAt(y) {
    return this.curved ? Math.atan(this.curve.slope(y)) : 0;
  }

  getLaneCenter(index, y = 0) {
    const laneWidth = this.width / this.laneCount;
    const lane = Math.max(0, Math.min(index, this.laneCount - 1));
    return this.centerAt(y) - this.width / 2 + laneWidth / 2 + lane * laneWidth;
  }

  /**
   * The border segments a car between heights `top` and `bottom` (top < bottom) can touch or see:
   * the two endless lines on a straight road, the nearby pieces of the curves on a curvy one.
   */
  bordersNear(top, bottom) {
    if (!this.curved) return this.borders;
    const near = [];
    for (let k = Math.floor(top / CURVE_STEP); k * CURVE_STEP < bottom; k++) near.push(...this.#segment(k));
    return near;
  }

  /** The left and right border pieces from y = k·CURVE_STEP to (k + 1)·CURVE_STEP. */
  #segment(k) {
    let pair = this.segments.get(k);
    if (!pair) {
      const [y0, y1] = [k * CURVE_STEP, (k + 1) * CURVE_STEP];
      const half = this.width / 2;
      const [c0, c1] = [this.centerAt(y0), this.centerAt(y1)];
      pair = [
        [{ x: c0 - half, y: y0 }, { x: c1 - half, y: y1 }],
        [{ x: c0 + half, y: y0 }, { x: c1 + half, y: y1 }],
      ];
      this.segments.set(k, pair);
    }
    return pair;
  }

  /** Draws only the slice of road between viewTop and viewBottom (world coordinates). */
  draw(ctx, viewTop, viewBottom) {
    if (this.curved) {
      this.#drawCurvy(ctx, viewTop, viewBottom);
      return;
    }
    ctx.save();
    ctx.fillStyle = '#1f2937';
    ctx.fillRect(this.left, viewTop, this.width, viewBottom - viewTop);

    // Lane dashes, aligned to world space so they scroll with the road.
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
    ctx.lineWidth = 3;
    const firstDash = Math.floor(viewTop / (DASH * 2)) * DASH * 2;
    for (let lane = 1; lane < this.laneCount; lane++) {
      const x = this.left + (this.width * lane) / this.laneCount;
      ctx.beginPath();
      for (let y = firstDash; y < viewBottom; y += DASH * 2) {
        ctx.moveTo(x, y);
        ctx.lineTo(x, y + DASH);
      }
      ctx.stroke();
    }

    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 4;
    for (const [top] of this.borders) {
      ctx.beginPath();
      ctx.moveTo(top.x, viewTop);
      ctx.lineTo(top.x, viewBottom);
      ctx.stroke();
    }
    ctx.restore();
  }

  /** The same picture along the curves: the surface, the lane dashes and the borders follow the centre line. */
  #drawCurvy(ctx, viewTop, viewBottom) {
    const first = Math.floor(viewTop / DRAW_STEP) * DRAW_STEP;
    const ys = [];
    for (let y = first; y <= viewBottom + DRAW_STEP; y += DRAW_STEP) ys.push(y);
    const side = (offset) => ys.map((y) => ({ x: this.centerAt(y) + offset, y }));
    const half = this.width / 2;
    const [left, right] = [side(-half), side(half)];

    ctx.save();
    ctx.fillStyle = '#1f2937';
    ctx.beginPath();
    [...left, ...right.reverse()].forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.fill();
    right.reverse();

    ctx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
    ctx.lineWidth = 3;
    const firstDash = Math.floor(viewTop / (DASH * 2)) * DASH * 2;
    for (let lane = 1; lane < this.laneCount; lane++) {
      const offset = -half + (this.width * lane) / this.laneCount;
      ctx.beginPath();
      for (let y = firstDash; y < viewBottom; y += DASH * 2) {
        ctx.moveTo(this.centerAt(y) + offset, y);
        ctx.lineTo(this.centerAt(y + DASH) + offset, y + DASH);
      }
      ctx.stroke();
    }

    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 4;
    for (const points of [left, right]) {
      ctx.beginPath();
      points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.stroke();
    }
    ctx.restore();
  }
}
