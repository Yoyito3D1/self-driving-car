const FAR = 1e7;
const DASH = 22;

export class Road {
  constructor(x, width, laneCount = 3) {
    this.x = x;
    this.width = width;
    this.laneCount = laneCount;
    this.left = x - width / 2;
    this.right = x + width / 2;

    const topLeft = { x: this.left, y: -FAR };
    const topRight = { x: this.right, y: -FAR };
    const bottomLeft = { x: this.left, y: FAR };
    const bottomRight = { x: this.right, y: FAR };
    this.borders = [
      [topLeft, bottomLeft],
      [topRight, bottomRight],
    ];
  }

  getLaneCenter(index) {
    const laneWidth = this.width / this.laneCount;
    const lane = Math.max(0, Math.min(index, this.laneCount - 1));
    return this.left + laneWidth / 2 + lane * laneWidth;
  }

  /** Draws only the slice of road between viewTop and viewBottom (world coordinates). */
  draw(ctx, viewTop, viewBottom) {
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
}
