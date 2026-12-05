import { lerp } from './utils.js';

const randomWeight = (rng) => rng() * 2 - 1;
const step = (x) => (x > 0 ? 1 : 0);

/** One fully connected layer: weights[input][output], one bias per output. */
export class Level {
  constructor(inputCount, outputCount, rng = Math.random) {
    this.inputs = new Array(inputCount).fill(0);
    this.outputs = new Array(outputCount).fill(0);
    this.biases = Array.from({ length: outputCount }, () => randomWeight(rng));
    this.weights = Array.from({ length: inputCount }, () =>
      Array.from({ length: outputCount }, () => randomWeight(rng)),
    );
  }

  static feedForward(inputs, level, activation) {
    for (let j = 0; j < level.inputs.length; j++) level.inputs[j] = inputs[j];

    for (let i = 0; i < level.outputs.length; i++) {
      let sum = level.biases[i];
      for (let j = 0; j < level.inputs.length; j++) sum += level.inputs[j] * level.weights[j][i];
      level.outputs[i] = activation(sum);
    }
    return level.outputs;
  }
}

/**
 * A small feed-forward network.
 * Hidden layers use tanh; the output layer is a step function, so every
 * output is an on/off control (forward, left, right, reverse).
 */
export class NeuralNetwork {
  constructor(neuronCounts, rng = Math.random) {
    this.levels = [];
    for (let i = 0; i < neuronCounts.length - 1; i++) {
      this.levels.push(new Level(neuronCounts[i], neuronCounts[i + 1], rng));
    }
  }

  static feedForward(inputs, network) {
    let outputs = inputs;
    const last = network.levels.length - 1;
    network.levels.forEach((level, i) => {
      outputs = Level.feedForward(outputs, level, i === last ? step : Math.tanh);
    });
    return outputs;
  }

  /** Pulls every weight and bias towards a random value by `amount` (0 = no change, 1 = fully random). */
  static mutate(network, amount = 0.1, rng = Math.random) {
    for (const level of network.levels) {
      for (let i = 0; i < level.biases.length; i++) {
        level.biases[i] = lerp(level.biases[i], randomWeight(rng), amount);
      }
      for (const row of level.weights) {
        for (let i = 0; i < row.length; i++) row[i] = lerp(row[i], randomWeight(rng), amount);
      }
    }
    return network;
  }

  /**
   * A child of two parents of the same shape: every weight and bias is taken from one parent or the
   * other, with equal chance (uniform crossover).
   */
  static crossover(a, b, rng = Math.random) {
    const shapeA = NeuralNetwork.shape(a).join();
    if (shapeA !== NeuralNetwork.shape(b).join()) throw new Error('Crossover needs parents of the same shape');
    const child = NeuralNetwork.clone(a);
    child.levels.forEach((level, l) => {
      const other = b.levels[l];
      for (let i = 0; i < level.biases.length; i++) if (rng() < 0.5) level.biases[i] = other.biases[i];
      level.weights.forEach((row, j) => {
        for (let i = 0; i < row.length; i++) if (rng() < 0.5) row[i] = other.weights[j][i];
      });
    });
    return child;
  }

  static shape(network) {
    return [network.levels[0].inputs.length, ...network.levels.map((l) => l.outputs.length)];
  }

  static clone(network) {
    return NeuralNetwork.fromJSON(JSON.parse(JSON.stringify(network)));
  }

  /** Rebuilds a network from plain data (e.g. localStorage or a file). Throws on malformed input. */
  static fromJSON(data) {
    const finite = (v) => {
      if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error('Invalid weight or bias');
      return v;
    };
    if (!data || !Array.isArray(data.levels) || data.levels.length === 0) {
      throw new Error('Invalid network data');
    }
    const network = Object.create(NeuralNetwork.prototype);
    network.levels = data.levels.map((l) => {
      const ok =
        l &&
        Array.isArray(l.biases) &&
        Array.isArray(l.weights) &&
        l.weights.every((row) => Array.isArray(row) && row.length === l.biases.length);
      if (!ok) throw new Error('Invalid level data');
      const level = Object.create(Level.prototype);
      level.inputs = new Array(l.weights.length).fill(0);
      level.outputs = new Array(l.biases.length).fill(0);
      level.biases = l.biases.map(finite);
      level.weights = l.weights.map((row) => row.map(finite));
      return level;
    });
    network.levels.forEach((level, i) => {
      const next = network.levels[i + 1];
      if (next && next.inputs.length !== level.outputs.length) throw new Error('Network levels do not connect');
    });
    return network;
  }
}
