// Guards the brain the live demo ships with (brains/pretrained.json).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseState } from '../src/storage.js';
import { DEFAULT_ARCHITECTURE, brainFits } from '../src/car.js';
import { benchmark } from '../src/benchmark.js';

const file = new URL('../brains/pretrained.json', import.meta.url);
const state = parseState(JSON.parse(readFileSync(file, 'utf8')));

test('the pre-trained brain is valid and fits the default network', () => {
  assert.ok(state?.brain, 'brains/pretrained.json must contain a brain');
  assert.deepEqual(state.architecture, DEFAULT_ARCHITECTURE, 'the demo uses the default sensors and layers');
  assert.ok(
    brainFits(state.brain),
    'the network shape changed: retrain the pre-trained brain (see README, "Pre-trained brain")',
  );
});

test('the pre-trained brain still drives well on unseen tracks', () => {
  // The score is deterministic (78% when it was shipped). If physics, sensors or traffic change,
  // this catches a demo brain that no longer drives well.
  const score = benchmark(state.brain);
  assert.ok(score.clearedRate >= 0.7, `clears ${Math.round(score.clearedRate * 100)}% of the benchmark tracks`);
});
