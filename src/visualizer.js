import { lerp } from './utils.js';

const POSITIVE = [251, 191, 36]; // amber
const NEGATIVE = [56, 189, 248]; // sky

export function valueColor(value) {
  const [r, g, b] = value >= 0 ? POSITIVE : NEGATIVE;
  return `rgba(${r}, ${g}, ${b}, ${Math.min(1, Math.abs(value)).toFixed(3)})`;
}

/**
 * Draws the network bottom-up: inputs at the bottom, outputs at the top.
 * Line colour = sign of the weight, opacity = its strength.
 * Node fill = current activation; dashed ring = bias.
 */
export function drawNetwork(ctx, network, width, height, { inputLabels = [], outputLabels = [] } = {}) {
  const pad = 30;
  const left = pad;
  const right = width - pad;
  const top = pad;
  const layers = [network.levels[0].inputs, ...network.levels.map((l) => l.outputs)];
  // Nodes shrink to fit their layer (e.g. 15 sensor inputs); crowded input labels alternate between two rows.
  const spacing = (count) => (right - left) / Math.max(1, count - 1);
  const radiusOf = (count) => Math.max(5, Math.min(17, spacing(count) * 0.38));
  const crowded = spacing(layers[0].length) < 26;
  const bottom = height - (crowded ? 40 : pad);
  const layerY = (i) => lerp(bottom, top, i / (layers.length - 1));
  const nodeX = (count, j) => lerp(left, right, count === 1 ? 0.5 : j / (count - 1));

  ctx.save();
  ctx.clearRect(0, 0, width, height);

  // 1. Connections, so nodes are drawn on top of them.
  ctx.lineWidth = 1.5;
  network.levels.forEach((level, li) => {
    const yIn = layerY(li);
    const yOut = layerY(li + 1);
    for (let j = 0; j < level.inputs.length; j++) {
      for (let i = 0; i < level.outputs.length; i++) {
        ctx.strokeStyle = valueColor(level.weights[j][i]);
        ctx.beginPath();
        ctx.moveTo(nodeX(level.inputs.length, j), yIn);
        ctx.lineTo(nodeX(level.outputs.length, i), yOut);
        ctx.stroke();
      }
    }
  });

  // 2. Nodes.
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  layers.forEach((values, li) => {
    const y = layerY(li);
    const isOutput = li === layers.length - 1;
    const radius = radiusOf(values.length);
    values.forEach((value, j) => {
      const x = nodeX(values.length, j);

      ctx.fillStyle = '#0b1220';
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = valueColor(value);
      ctx.beginPath();
      ctx.arc(x, y, radius * 0.62, 0, Math.PI * 2);
      ctx.fill();

      if (li > 0) {
        ctx.strokeStyle = valueColor(network.levels[li - 1].biases[j]);
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.arc(x, y, radius * 0.9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      if (isOutput && outputLabels[j]) {
        ctx.fillStyle = value ? '#0b1220' : 'rgba(226, 232, 240, 0.7)';
        ctx.font = `bold ${Math.round(radius * 0.95)}px system-ui, sans-serif`;
        ctx.fillText(outputLabels[j], x, y + 1);
      }
      if (li === 0 && inputLabels[j]) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.9)';
        ctx.font = `${crowded ? 10 : 11}px system-ui, sans-serif`;
        ctx.fillText(inputLabels[j], x, y + radius + (crowded && j % 2 ? 21 : 10));
      }
    });
  });
  ctx.restore();
}
