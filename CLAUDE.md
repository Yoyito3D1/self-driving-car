# CLAUDE.md

A car that learns to drive through traffic with a neural network and a genetic algorithm.
Vanilla JavaScript, live at https://yoyito3d1.github.io/self-driving-car/. The plan is the pinned Roadmap issue (#17).

## Commands

- `npm start`: local server at http://localhost:8080 (ES modules don't load from `file://`)
- `npm test`: all tests (Node 22+, built-in `node:test`, no dependencies)
- `npm run train -- --help`: headless trainer; writes brains to `brains/` (git-ignored except `brains/pretrained.json`)
- `npm run benchmark -- --brain <file>`: score a brain on the 50 held-out tracks

## Rules

These are enforced by tests in `tests/architecture.test.js`, `tests/simulation.test.js`, `tests/benchmark.test.js` and `tests/pretrained.test.js`. Don't weaken a test to make a change pass.

1. **Zero runtime dependencies, no build step.** Plain ES modules served as-is. No frameworks, no bundler, no npm packages in `dependencies`.
2. **The core never touches the browser.** `simulation`, `evolution`, `trainer`, `benchmark`, `config`, `car`, `sensor`, `network`, `road`, `traffic`, `utils` and `history` must not use `document`, `window`, `localStorage` or `requestAnimationFrame`, so they run in Node. Browser code lives only in `main.js` (UI, rendering, timers), `storage.js` and `controls.js`. Drawing methods take a canvas context as an argument.
3. **Deterministic.** The same track seed gives the same traffic; the same brain on the same seed gives the same fitness. Randomness goes through an injectable `rng` (default `Math.random`); tests use `mulberry32(seed)`. No `Math.random` inside the simulation step.
4. **Elitism never loses progress.** In training, car 0 drives the parent brain unchanged and is never dropped as a straggler. `chooseParent` only replaces the parent when the new best matches or beats the record, or cleared the track.
5. **Relative URLs only.** The site is served from the `/self-driving-car/` subpath on GitHub Pages (a test rejects absolute paths in `fetch`, `new URL`, `src` and `href`).
6. **Saved brains never crash the page.** `localStorage` data and brain files share one format (`serializeState` / `parseState` in `storage.js`) and are validated (`NeuralNetwork.fromJSON`, `parseArchitecture`, and `brainFits`: the brain must fit the sensors and layers saved with it, the default network when there are none). A new optional field (like `history` or `architecture`) is fine; if old data would load wrongly, bump the storage key.
7. **Held-out tracks stay held out.** Seeds from `HELD_OUT_SEED_START` (1e9) up belong to the benchmark; the trainer throws if asked to train on one, and the page only picks random seeds below 1e9.
8. **The demo brain keeps working.** `brains/pretrained.json` must fit the network saved with it (7 rays over 120°, 8 hidden: see README) and clear at least 70% of the benchmark tracks on both roads, straight and curvy (`tests/pretrained.test.js`). If a change breaks it, retrain it (see README) instead of lowering the bar.

## How to work

- **Tests first.** Write or update the failing test, then the code. Prefer pure functions and seeded rng over mocks.
- **Work on `main`, no PRs.** One commit (or a few) per issue, message ending with `Closes #N`. `main` deploys on every push, so before pushing: `npm test` passes and the app is checked in the browser (all three modes, no console errors).
- **Keep it simple.** Small modules, plain functions and classes, no abstraction without a second use. Tunables go in `src/config.js`.
- **No claims without numbers.** Changes to the genetic algorithm are measured on several seeds; results go in a comment on the issue.

## Map

- `src/simulation.js`: one run of the world (traffic, cars, stall and straggler rules, leader, end of run)
- `src/evolution.js`: the genetic algorithm: `bestIndex` (a car that cleared wins, then fitness), `chooseParent` (elitism, stagnation count), `parentPool` (record holder + top K), `createPopulation` (elite, children of the pool with optional crossover, random newcomers), `adaptiveMutation`
- `src/trainer.js`: generations back to back for headless training (one or several tracks per generation); `scripts/train.js` is its command line
- `src/benchmark.js`: held-out seeds and the generalisation score (plus steering and braking per km); `scripts/benchmark.js` is its command line
- `src/car.js`: physics, collisions, sensor → brain → controls, fitness (distance, or minus steering and braking penalties: `fitnessPenalties` in simulation.js), drawing (`drawGhosts`: the cars behind the leader in one path); every car keeps a bounding `box` so collisions and rays skip the exact test when boxes don't touch (`tests/performance.test.js` pins whole runs to the exact fitness); also the architecture (`DEFAULT_ARCHITECTURE`, `brainShape`, `brainFits`, `parseArchitecture`): rays, ray length, spread, hidden layers and optional motion inputs (`motionInputs`: closing speed per ray), defaults and limits in config.js
- `src/network.js`: feed-forward network, mutation, crossover, clone, JSON
- `src/traffic.js`: seeded layout (lane, y, and an `offset` from the lane centre from its own stream: side-by-side cars lean together so no car can park on a lane line; `tests/traffic-offset.test.js`), and `Traffic`: how traffic drives in each mode (calm, normal, chaotic: speeds, lane changes, keeping its distance, never walling off the road), and how far it has gone on average (the stall rule's reference)
- `src/road.js`: lanes and borders, straight or curvy (`curveFromSeed`: seeded sine waves, eased in from the start, slope capped by `CURVES.maxSlope`); `bordersNear` hands the simulation only the nearby border segments. Progress stays y-based, since the road never turns back
- `src/sensor.js`, `src/utils.js` (geometry)
- `src/main.js`: page, camera, rendering, UI, generations and saving
- `src/history.js`: per-generation best/average for the progress chart; `src/chart.js`: draws it
- `src/visualizer.js`: draws the network (any number of layers; crowded inputs get two rows of labels); `src/storage.js`: saved-state format and `localStorage`; `src/controls.js`: keyboard
