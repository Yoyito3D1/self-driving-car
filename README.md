# Self-Driving Car 🚗🧠

A car that **teaches itself to drive through traffic**, using a small neural network trained with a genetic algorithm.
Written in **vanilla JavaScript**: no frameworks, no ML libraries, no build step, zero dependencies.

**▶ [Try the live demo](https://yoyito3d1.github.io/self-driving-car/)**

Everything is implemented from scratch: the car physics, ray-cast sensors, segment and polygon collisions, the neural
network, mutation, and the canvas rendering of both the road and the network.

## Features

- **Drives on the first visit**: the demo opens with a brain pre-trained on many tracks, which clears 78% of
  tracks it has never seen.

- **Three modes**: *Train* (a population evolves), *Demo best* (the saved brain drives alone) and *Drive yourself*
  (keyboard, while the network panel shows what the AI would do in your place).
- **Live network visualizer**: weights, biases and activations of the leading car, updated every frame.
- **Progress chart**: best and average distance of every training generation (the last 200), with the generations that
  cleared the track marked. Hover it for the numbers. It is saved with the brain.
- **Reproducible tracks**: traffic comes from a seeded PRNG, so every car in a generation faces exactly the same road
  and results can be compared fairly.
- **Elitism**: the best brain always drives unchanged in the next generation, so the record can never go backwards.
- **Early stopping**: cars that crash, fall far behind or stop gaining on the traffic are taken out, so generations
  stay short.
- **Curriculum**: once a track is cleared, the brain can move to a new random track, to check it generalises.
- **Persistence**: the best brain, generation and track are saved in `localStorage`.
- **Tunable**: population size, mutation rate and simulation speed (up to 10×).
- **Headless training** from the command line, as fast as the CPU allows, on one or several tracks per generation.
- **Generalisation benchmark** on 50 held-out tracks that training never sees.
- **Unit tests** for the geometry, the network, the traffic generator, the simulation rules and the trainer, using Node's built-in test runner.

## How it works

```
 5 ray sensors ─┐
                ├─► [6 inputs] ─► [6 hidden, tanh] ─► [4 outputs, step] ─► ↑ ← → ↓
 current speed ─┘
```

1. **Sensors**: each ray reports how close the nearest obstacle is (road border or another car), from `0` (nothing)
   to `1` (touching). Hits are found with segment–segment intersection.
2. **Brain**: a feed-forward network turns the 6 inputs into 4 on/off controls: accelerate, turn left, turn right,
   brake/reverse.
3. **Evolution**: each generation, N cars drive the same traffic. Fitness is the distance travelled. The best brain is
   saved, and the next generation is made of mutated copies of it (every weight is pulled towards a random value by
   the mutation rate), plus one unmutated copy and 5% brand-new random brains that keep some variety.
   Optionally, the mutation rate rises while the record stops improving.

No gradients and no training data: driving behaviour emerges from selection alone.

## Run it locally

ES modules don't load from `file://`, so serve the folder:

```bash
npm start          # zero-dependency Node server at http://localhost:8080
# or
python -m http.server 8080
```

### Train from the command line

Training in the browser is capped by the screen's frame rate. In Node it runs as fast as the CPU allows:

```bash
npm run train -- --generations 50                     # random start, writes brains/best.json
npm run train -- --generations 50 --resume brains/best.json   # keep going
npm run train -- --tracks 5 --generations 500         # clear 5 different tracks in a row
npm run train -- --tracks-per-gen 5                   # rank brains by their average over 5 tracks
npm run train -- --help                               # all options
```

Each generation prints one line (best distance, record, cars overtaken, time). The brain file is written after every
generation in the same format the page saves, so Ctrl+C never loses progress. Add `--rng <n>` for a fully reproducible
run.

### Measure generalisation

A brain trained on one track might just memorise it. The benchmark drives a brain alone on 50 fixed tracks that
training is never allowed to use (their seeds are held out), and reports how many it clears:

```bash
npm run benchmark -- --brain brains/best.json             # add --verbose for one line per track
```

First results (100 generations × 150 cars each, scored on the 50 unseen tracks):

| Training | Run 1 | Run 2 |
| --- | --- | --- |
| 1 track per generation | 0% cleared (stuck early) | 48% cleared |
| 5 tracks per generation | 6% cleared (stuck early) | 78% cleared |

When training gets going, ranking brains on several tracks generalises better. But half the runs got stuck early
whichever way they trained. Issue #3 measured two fixes over 8 runs each: random newcomers helped (3/8 runs cleared
the track instead of 2/8, 21% of unseen tracks cleared on average instead of 15%), so they are on by default.
Raising the mutation rate when stuck got stalled runs further, but those brains generalised worse, so it is opt-in.

### Pre-trained brain

The live demo starts from `brains/pretrained.json`. It was trained headless, ranking brains over 5 tracks per generation
and moving to new tracks each time it cleared a set:

```bash
npm run train -- --tracks-per-gen 5 --generations 100 --seed 7834 --rng 2 --random-share 0 --out brains/run1.json
npm run train -- --tracks-per-gen 5 --tracks 1000 --generations 150 --seed 2000 --rng 22 --resume brains/run1.json --out brains/run2.json
```

250 generations × 150 cars in about 12 minutes (the first 100 ran before random newcomers existed, hence `--random-share 0`). It was the best of 9 candidates on the benchmark: **39 of 50 unseen tracks
cleared (78%), 89% of traffic overtaken**. A test re-runs that benchmark, so any change to the physics, sensors or traffic
that breaks the demo brain fails CI. "Load pre-trained" in the page brings it back; "Reset brain" starts from random brains.

Run the tests (Node 22+):

```bash
npm test
```

### Controls

| Key | Action |
| --- | --- |
| Arrows / WASD | Drive (in *Drive yourself* mode) |
| `P` | Pause / resume |
| `R` | Restart the current run |

**Tip:** start with population 150 and mutation 0.15 at 5–10× speed. Usually within a few dozen generations a car
learns to weave through the traffic. If training gets stuck, raise the mutation rate for a few generations.

## Project structure

```
index.html            Page layout and controls
css/style.css         Styles (dark theme, responsive)
src/
  simulation.js       One run of the world: traffic, cars, stall rules, elitism (no browser code)
  trainer.js          Generations back to back, for headless training (one or several tracks per generation)
  benchmark.js        Scores a brain on 50 held-out tracks
  config.js           All tunables
  main.js             Page: rendering, camera, UI, generations, saving
  car.js              Car physics, collisions, drawing; connects sensor → brain → controls
  sensor.js           Ray casting and readings
  network.js          Neural network: feed-forward, mutation, clone, (de)serialisation
  road.js             Lanes and borders
  traffic.js          Seeded PRNG and deterministic traffic layout
  controls.js         Keyboard / dummy / AI controls
  visualizer.js       Draws the network on a canvas
  history.js          Best and average distance per generation, for the chart
  chart.js            Draws the progress chart on a canvas
  storage.js          Saves and loads the best brain and the chart history
  utils.js            lerp, clamp, segment and polygon intersection
tests/                Unit tests (node:test)
scripts/serve.js      Tiny static server for local development
scripts/train.js      Command-line trainer (npm run train)
scripts/benchmark.js  Generalisation benchmark (npm run benchmark)
```

## Ideas for next steps

- Crossover between the two best brains instead of mutation only
- Curved roads and lane changes by other cars
- Export / import trained brains as JSON
- Fitness that also rewards smooth driving

## Credits

The idea of a ray-sensor car learning to drive through traffic is inspired by
Radu Mariescu-Istodor's free "Self-driving car with JavaScript" course.
This implementation is my own and adds seeded tracks, elitism, early stopping, curriculum tracks, the drive-yourself
mode and unit tests.

## License

[MIT](LICENSE)
