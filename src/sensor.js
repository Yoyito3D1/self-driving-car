import { boundingBox, boxesTouch, getIntersection, lerp, segmentNearBox } from './utils.js';

/** A fan of rays in front of the car that reports the closest obstacle on each one. */
export class Sensor {
  constructor(car, { rayCount = 5, rayLength = 160, raySpread = Math.PI / 2 } = {}) {
    this.car = car;
    this.rayCount = rayCount;
    this.rayLength = rayLength;
    this.raySpread = raySpread;
    this.rays = [];
    this.readings = [];
  }

  update(borders, traffic) {
    this.#castRays();
    const reach = this.rayLength + this.car.height;
    const nearby = traffic.filter((t) => Math.abs(t.y - this.car.y) < reach);
    this.readings = this.rays.map((ray) => this.#closestHit(ray, borders, nearby));
  }

  /** Rays go from left to right, centred on the car's heading. */
  #castRays() {
    const { x, y, angle } = this.car;
    this.rays = [];
    for (let i = 0; i < this.rayCount; i++) {
      const t = this.rayCount === 1 ? 0.5 : i / (this.rayCount - 1);
      const a = lerp(this.raySpread / 2, -this.raySpread / 2, t) + angle;
      this.rays.push([
        { x, y },
        { x: x - Math.sin(a) * this.rayLength, y: y - Math.cos(a) * this.rayLength },
      ]);
    }
  }

  #closestHit([start, end], borders, traffic) {
    let closest = null;
    const test = (p, q) => {
      const hit = getIntersection(start, end, p, q);
      if (hit && (!closest || hit.offset < closest.offset)) closest = hit;
    };
    // Box tests skip what the ray can't reach; whatever is left gets the exact test, so readings never change.
    const box = boundingBox([start, end]);
    for (const [p, q] of borders) if (segmentNearBox(p, q, box)) test(p, q);
    for (const other of traffic) {
      if (!boxesTouch(box, other.box)) continue;
      const poly = other.polygon;
      for (let k = 0; k < poly.length; k++) test(poly[k], poly[(k + 1) % poly.length]);
    }
    return closest;
  }

  draw(ctx) {
    ctx.save();
    ctx.lineWidth = 2;
    this.rays.forEach(([start, end], i) => {
      const hit = this.readings[i];
      const reach = hit ?? end;

      ctx.strokeStyle = hit ? 'rgba(250, 204, 21, 0.95)' : 'rgba(250, 204, 21, 0.45)';
      ctx.beginPath();
      ctx.moveTo(start.x, start.y);
      ctx.lineTo(reach.x, reach.y);
      ctx.stroke();

      if (hit) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
        ctx.beginPath();
        ctx.moveTo(hit.x, hit.y);
        ctx.lineTo(end.x, end.y);
        ctx.stroke();

        ctx.fillStyle = '#f87171';
        ctx.beginPath();
        ctx.arc(hit.x, hit.y, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    });
    ctx.restore();
  }
}
