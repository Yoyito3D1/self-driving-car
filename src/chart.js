// The progress chart: best and average distance per generation (see history.js for the data).
// Drawing only; the page owns the canvas and passes its context in.

// Colours checked with a colour-blindness validator against the panel colour (#111a2e).
export const CHART_COLORS = {
  best: '#338ced', // blue
  average: '#e76624', // orange
  cleared: '#0aac23', // green
  surface: '#111a2e', // ring around markers, the panel colour
  grid: '#24314d',
  text: '#94a3b8',
  crosshair: '#e2e8f0',
};

const PAD = { left: 44, right: 50, top: 10, bottom: 20 };

/** Rounds `max` up to a clean axis maximum (1, 2 or 5 × 10ⁿ). */
export function niceMax(max) {
  if (!(max > 0)) return 1;
  const magnitude = 10 ** Math.floor(Math.log10(max));
  return [1, 2, 5, 10].map((m) => m * magnitude).find((v) => v >= max);
}

/** Where the plot area is, and how generations and distances map onto it. */
function layout(history, width, height, toUnits) {
  const left = PAD.left;
  const right = width - PAD.right;
  const top = PAD.top;
  const bottom = height - PAD.bottom;
  const first = history[0].generation;
  const last = history.at(-1).generation;
  const yMax = niceMax(Math.max(...history.map((e) => toUnits(e.best))));
  return {
    left,
    right,
    top,
    bottom,
    yMax,
    x: (generation) => (last === first ? (left + right) / 2 : left + ((generation - first) / (last - first)) * (right - left)),
    y: (px) => bottom - (toUnits(px) / yMax) * (bottom - top),
  };
}

/** The history index nearest to the canvas x coordinate `x`, for the hover tooltip; -1 if empty. */
export function entryIndexAt(history, x, width) {
  if (history.length === 0) return -1;
  const first = history[0].generation;
  const last = history.at(-1).generation;
  const t = (x - PAD.left) / (width - PAD.left - PAD.right);
  const generation = first + Math.min(1, Math.max(0, t)) * (last - first);
  let nearest = 0;
  history.forEach((e, i) => {
    if (Math.abs(e.generation - generation) < Math.abs(history[nearest].generation - generation)) nearest = i;
  });
  return nearest;
}

function dot(ctx, x, y, color, radius = 4) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = CHART_COLORS.surface;
  ctx.stroke();
}

/**
 * Draws the chart. `toUnits` turns pixels into the unit shown on the axis (metres in the page),
 * `unit` is its label, and `hover` is the history index under the mouse, or -1.
 */
export function drawProgressChart(ctx, history, width, height, { toUnits = (px) => px, unit = 'm', hover = -1 } = {}) {
  ctx.save();
  ctx.clearRect(0, 0, width, height);
  ctx.font = '11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  ctx.fillStyle = CHART_COLORS.text;

  if (history.length === 0) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Fills in as generations finish.', width / 2, height / 2);
    ctx.restore();
    return;
  }

  const L = layout(history, width, height, toUnits);

  // Gridlines and y labels: 0, half and the top of the scale.
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const value of [0, L.yMax / 2, L.yMax]) {
    const y = Math.round(L.bottom - (value / L.yMax) * (L.bottom - L.top)) + 0.5;
    ctx.strokeStyle = CHART_COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(L.left, y);
    ctx.lineTo(L.right, y);
    ctx.stroke();
    ctx.fillText(`${value.toLocaleString('en')} ${unit}`, L.left - 6, y);
  }

  // x labels: first and last generation.
  ctx.textBaseline = 'alphabetic';
  const first = history[0].generation;
  const last = history.at(-1).generation;
  ctx.textAlign = history.length === 1 ? 'center' : 'left';
  ctx.fillText(`gen ${first}`, L.x(first), height - 4);
  if (last !== first) {
    ctx.textAlign = 'right';
    ctx.fillText(`gen ${last}`, L.x(last), height - 4);
  }

  // Lines: average first, so best is drawn on top.
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  for (const key of ['average', 'best']) {
    ctx.strokeStyle = CHART_COLORS[key];
    ctx.beginPath();
    history.forEach((e, i) => (i === 0 ? ctx.moveTo(L.x(e.generation), L.y(e[key])) : ctx.lineTo(L.x(e.generation), L.y(e[key]))));
    ctx.stroke();
  }

  // Generations whose best car cleared the track.
  for (const e of history) if (e.cleared) dot(ctx, L.x(e.generation), L.y(e.best), CHART_COLORS.cleared);

  // End dots and values; the average's value is skipped when it would overlap the best's.
  const end = history.at(-1);
  const endX = L.x(end.generation);
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = CHART_COLORS.text;
  const label = (px) => `${Math.round(toUnits(px)).toLocaleString('en')} ${unit}`;
  if (!end.cleared) dot(ctx, endX, L.y(end.best), CHART_COLORS.best);
  dot(ctx, endX, L.y(end.average), CHART_COLORS.average);
  ctx.fillStyle = CHART_COLORS.text;
  ctx.fillText(label(end.best), endX + 8, L.y(end.best));
  if (L.y(end.average) - L.y(end.best) >= 12) ctx.fillText(label(end.average), endX + 8, L.y(end.average));

  // Hover: a crosshair and dots on the generation under the mouse.
  if (hover >= 0 && hover < history.length) {
    const e = history[hover];
    const x = Math.round(L.x(e.generation)) + 0.5;
    ctx.strokeStyle = CHART_COLORS.crosshair;
    ctx.globalAlpha = 0.5;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, L.top);
    ctx.lineTo(x, L.bottom);
    ctx.stroke();
    ctx.globalAlpha = 1;
    dot(ctx, x, L.y(e.average), CHART_COLORS.average);
    dot(ctx, x, L.y(e.best), e.cleared ? CHART_COLORS.cleared : CHART_COLORS.best);
  }

  ctx.restore();
}
