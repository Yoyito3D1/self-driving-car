import { Controls } from './controls.js';
import { Sensor } from './sensor.js';
import { NeuralNetwork } from './network.js';
import { clamp, polysIntersect } from './utils.js';
import { ARCHITECTURE_LIMITS, HIDDEN_LAYERS, RAY_LENGTH, RAY_SPREAD, SENSOR_RAYS } from './config.js';

/**
 * The car's sensors and network: { rays, rayLength (px), raySpread (degrees), hidden (neurons per hidden layer) }.
 * It is saved with the brain, because ray length and spread don't show in the brain's shape.
 */
export const DEFAULT_ARCHITECTURE = Object.freeze({
  rays: SENSOR_RAYS,
  rayLength: RAY_LENGTH,
  raySpread: RAY_SPREAD,
  hidden: Object.freeze([...HIDDEN_LAYERS]),
});

/** Network layer sizes: one input per ray + current speed, the hidden layers, then 4 outputs (↑ ← → ↓). */
export const brainShape = ({ rays, hidden }) => [rays + 1, ...hidden, 4];

/** The default network. */
export const BRAIN_SHAPE = brainShape(DEFAULT_ARCHITECTURE);

/** True if `brain` has the shape `architecture` needs. */
export function brainFits(brain, architecture = DEFAULT_ARCHITECTURE) {
  return NeuralNetwork.shape(brain).join() === brainShape(architecture).join();
}

const within = (value, [min, max]) => Number.isFinite(value) && value >= min && value <= max;
const wholeWithin = (value, range) => Number.isInteger(value) && within(value, range);

/** A valid architecture (a plain copy) from saved or typed data, or null if anything is off. */
export function parseArchitecture(data) {
  if (!data || typeof data !== 'object') return null;
  const { rays, rayLength, raySpread, hidden } = data;
  const L = ARCHITECTURE_LIMITS;
  const ok =
    wholeWithin(rays, L.rays) &&
    within(rayLength, L.rayLength) &&
    within(raySpread, L.raySpread) &&
    Array.isArray(hidden) &&
    wholeWithin(hidden.length, L.hiddenLayers) &&
    hidden.every((n) => wholeWithin(n, L.hiddenSize));
  return ok ? { rays, rayLength, raySpread, hidden: [...hidden] } : null;
}

/** Hidden layer sizes typed by a visitor, like "6" or "8, 6"; null if they aren't valid. */
export function parseHiddenLayers(text) {
  const parts = String(text).trim().split(/\s*,\s*|\s+/);
  if (!parts.every((p) => /^\d+$/.test(p))) return null;
  return parseArchitecture({ ...DEFAULT_ARCHITECTURE, hidden: parts.map(Number) })?.hidden ?? null;
}

export class Car {
  /**
   * `penalties` = { steering, braking }: px taken off the fitness per steering change and per braking frame
   * (see fitnessPenalties in simulation.js). With none, fitness is the distance travelled.
   */
  constructor(
    x,
    y,
    width,
    height,
    { type = 'ai', maxSpeed = 3, color = '#38bdf8', brain, penalties, architecture = DEFAULT_ARCHITECTURE } = {},
  ) {
    this.x = x;
    this.y = y;
    this.width = width;
    this.height = height;
    this.type = type;
    this.color = color;

    this.speed = 0;
    this.maxSpeed = maxSpeed;
    this.acceleration = 0.2;
    this.friction = 0.05;
    this.steering = 0.03;
    this.angle = 0;

    this.startY = y;
    this.progress = 0; // furthest distance travelled up the road
    this.steeringChanges = 0; // times the steering went straight → left/right, back, or left ↔ right
    this.brakingFrames = 0; // frames spent braking or reversing
    this.steeringNow = 0; // -1 right, 0 straight, 1 left
    this.penalties = penalties ?? { steering: 0, braking: 0 };
    this.damaged = false;
    this.deathReason = null;
    this.outputs = [0, 0, 0, 0];

    if (type !== 'dummy') {
      this.sensor = new Sensor(this, {
        rayCount: architecture.rays,
        rayLength: architecture.rayLength,
        raySpread: (architecture.raySpread * Math.PI) / 180,
      });
      this.brain = brain ?? new NeuralNetwork(brainShape(architecture));
    }
    this.controls = new Controls(type);
    this.polygon = this.#createPolygon();
  }

  /** Distance, minus the penalties if any. They take at most half of it, so distance stays the main term. */
  get fitness() {
    const { steering, braking } = this.penalties;
    const penalty = steering * this.steeringChanges + braking * this.brakingFrames;
    return this.progress - Math.min(penalty, this.progress / 2);
  }

  update(borders, traffic) {
    if (this.damaged) return;

    this.#countSmoothness();
    this.#move();
    this.polygon = this.#createPolygon();
    this.progress = Math.max(this.progress, this.startY - this.y);
    if (this.#hasCollided(borders, traffic)) {
      this.kill('crashed');
      return;
    }

    if (this.sensor) {
      this.sensor.update(borders, traffic);
      const distances = this.sensor.readings.map((hit) => (hit ? 1 - hit.offset : 0));
      this.outputs = NeuralNetwork.feedForward([...distances, this.speed / this.maxSpeed], this.brain);

      if (this.type === 'ai') {
        const [forward, left, right, reverse] = this.outputs;
        this.controls.forward = forward === 1;
        this.controls.left = left === 1;
        this.controls.right = right === 1;
        this.controls.reverse = reverse === 1;
      }
    }
  }

  kill(reason) {
    if (this.damaged) return;
    this.damaged = true;
    this.deathReason = reason;
    this.speed = 0;
  }

  dispose() {
    this.controls.dispose();
  }

  #countSmoothness() {
    const c = this.controls;
    const steering = (c.left ? 1 : 0) - (c.right ? 1 : 0);
    if (steering !== this.steeringNow) this.steeringChanges++;
    this.steeringNow = steering;
    if (c.reverse) this.brakingFrames++;
  }

  #move() {
    const c = this.controls;
    if (c.forward) this.speed += this.acceleration;
    if (c.reverse) this.speed -= this.acceleration;

    if (Math.abs(this.speed) <= this.friction) this.speed = 0;
    else this.speed -= Math.sign(this.speed) * this.friction;
    this.speed = clamp(this.speed, -this.maxSpeed / 2, this.maxSpeed);

    // Steering flips when reversing, like a real car.
    if (this.speed !== 0) {
      const direction = this.speed > 0 ? 1 : -1;
      if (c.left) this.angle += this.steering * direction;
      if (c.right) this.angle -= this.steering * direction;
    }

    this.x -= Math.sin(this.angle) * this.speed;
    this.y -= Math.cos(this.angle) * this.speed;
  }

  #hasCollided(borders, traffic) {
    for (const border of borders) {
      if (polysIntersect(this.polygon, border)) return true;
    }
    for (const other of traffic) {
      if (Math.abs(other.y - this.y) > this.height * 2) continue;
      if (polysIntersect(this.polygon, other.polygon)) return true;
    }
    return false;
  }

  /** The four corners of the (rotated) car, used for collisions. */
  #createPolygon() {
    const radius = Math.hypot(this.width, this.height) / 2;
    const alpha = Math.atan2(this.width, this.height);
    return [
      this.angle - alpha,
      this.angle + alpha,
      Math.PI + this.angle - alpha,
      Math.PI + this.angle + alpha,
    ].map((a) => ({ x: this.x - Math.sin(a) * radius, y: this.y - Math.cos(a) * radius }));
  }

  draw(ctx, { alpha = 1, drawSensor = false, highlight = false } = {}) {
    if (drawSensor && this.sensor && !this.damaged) this.sensor.draw(ctx);

    const w = this.width;
    const h = this.height;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(this.x, this.y);
    ctx.rotate(-this.angle);

    if (highlight) {
      ctx.shadowColor = this.color;
      ctx.shadowBlur = 18;
    }
    ctx.fillStyle = this.damaged ? '#64748b' : this.color;
    ctx.beginPath();
    ctx.roundRect(-w / 2, -h / 2, w, h, 6);
    ctx.fill();
    ctx.shadowBlur = 0;

    // Windscreen and rear window.
    ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
    ctx.beginPath();
    ctx.roundRect(-w / 2 + 4, -h / 2 + 9, w - 8, 10, 3);
    ctx.roundRect(-w / 2 + 5, h / 2 - 12, w - 10, 6, 2);
    ctx.fill();
    ctx.restore();
  }
}
