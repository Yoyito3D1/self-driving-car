# Self-Driving Car 🚗🧠

[![CI](https://github.com/Yoyito3D1/self-driving-car/actions/workflows/ci.yml/badge.svg)](https://github.com/Yoyito3D1/self-driving-car/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](package.json)

A car that **teaches itself to drive through traffic**, using a small neural network trained with a genetic algorithm.
Written in **vanilla JavaScript**: no frameworks, no ML libraries, no build step, zero dependencies.

**▶ [Try the live demo](https://yoyito3d1.github.io/self-driving-car/)**

![Train mode at 10× speed on a curvy road: generation 25, bred from random brains, weaves through the traffic round the bends until it clears the track, while the progress chart adds a green "cleared" point and the network panel shows the leading car's brain](docs/media/training.gif)

Everything is implemented from scratch: the car physics, ray-cast sensors, segment and polygon collisions, the neural
network, mutation, and the canvas rendering of both the road and the network.

## Features

- **Drives on the first visit**: the demo opens with a pre-trained brain that clears 50 of 50 straight and 49 of 50
  curvy benchmark tracks it has never seen.
- **Three modes**: *Train* (a population evolves), *Demo best* (the saved brain drives alone) and *Drive yourself*
  (keyboard, or on-screen buttons on phones, while the network panel shows what the AI would do in your place).
- **Live network visualizer**: weights, biases and activations of the leading car, updated every frame.
- **Configurable sensors and network**: 3 to 15 rays, their length and spread, 1 to 3 hidden layers, and optionally
  how fast each ray's reading is closing in, in the page (*Sensors and network*) or the trainer. The choice is saved, exported and imported with the brain.
- **Progress chart**: best and average distance of every training generation (the last 200), with the generations that
  cleared the track marked. Hover it for the numbers. It is saved with the brain.
- **Reproducible tracks**: traffic comes from a seeded PRNG, so every car in a generation faces exactly the same road
  and results can be compared fairly.
- **Moving traffic**: calm (one speed, no lane changes), normal or chaotic (varied speeds and lane changes). Traffic
  never hits itself and never walls off the road, and the same seed always gives the same traffic.
- **Curvy roads**: a straight road, or one that bends left and right, with curves generated from the track seed. Traffic
  follows its lanes round the bends and the camera follows the road.
- **Elitism**: the best brain always drives unchanged in the next generation, so the record can never go backwards.
- **Early stopping**: cars that crash, fall far behind or stop gaining on the traffic are taken out, so generations
  stay short.
- **Curriculum**: once a track is cleared, the brain can move to a new random track, to check it generalises.
- **Persistence**: the best brain, generation and track are saved in `localStorage`.
- **Export / import**: download the saved brain as a JSON file and load it back, here or in another browser. It is the
  same format `npm run train` writes, so brains trained from the command line can be watched in the page.
- **Tunable**: population size, mutation rate, number of parents (top K), crossover, smooth-driving fitness and
  simulation speed (up to 10×).
- **Headless training** from the command line, as fast as the CPU allows, on one or several tracks per generation.
- **Generalisation benchmark** on 50 held-out tracks that training never sees, which also counts how often a brain
  steers and brakes per km.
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
3. **Evolution**: each generation, N cars drive the same traffic. Fitness is the distance travelled (optionally minus
   penalties for zig-zagging and braking). The best brain is
   saved, and the next generation is bred from it and the 4 next-best cars: each child takes every weight from one of
   two of these parents (crossover), then is mutated (every weight is pulled towards a random value by the mutation
   rate). One unmutated copy of the best brain always drives too, and 5% brand-new random brains keep some variety.
   Optionally, the mutation rate rises while the record stops improving.

No gradients and no training data: driving behaviour emerges from selection alone.

## Design decisions and what I learned

The tutorial gets a car driving. Most of the work here went into making the learning reliable and measurable.
Each finding was measured on the tracks of its time. [#19](https://github.com/Yoyito3D1/self-driving-car/issues/19)
later moved traffic slightly off its lane centres. Only that section and the demo brain's figures were measured again
on the new tracks.

**On/off outputs instead of continuous steering.** The network ends in a step function, so its four outputs are exactly
the four keys a person presses. The same controls object drives the car whether the input comes from the keyboard or
from the brain, and that is what makes *Drive yourself* possible: you drive, and the network panel shows what the AI
would press in your place.

![Drive yourself mode: the player's car closes in on a car in its lane, the sensor rays light up, and the network panel suggests accelerating and steering left](docs/media/drive-yourself.png)

The cost of on/off outputs is a jerky driving style; rewarding smooth driving is a backlog idea ([#12](https://github.com/Yoyito3D1/self-driving-car/issues/12)).

**Seeded tracks.** Traffic comes from a seeded PRNG, and every random choice in the simulation goes through an injectable `rng`. Three
things depend on it: every car in a generation faces exactly the same road, so fitness compares brains rather than luck;
any training run can be replayed exactly (`--rng`); and the tests can check exact outcomes instead of "usually works".

**Elitism, enforced by tests.** Each generation keeps one unchanged copy of the best brain, which is never dropped for
falling behind the leader, and the parent is only replaced by a brain that matches or beats the record. Without this, a good brain can be
lost to its own mutations and the record goes backwards. A test runs several generations and fails if it ever does.

**The stall rule.** Early versions of headless training sometimes never finished: a car crawling barely faster than the
traffic never crashed and never fell behind. Now a car must gain 60 px on the traffic every 300 frames or it is taken
out, and a run stops after 20,000 frames at most. Generations stay short, and timid cars can't win by just surviving.

**The plateau problem.** The weakest part of training is the start: in many runs the record stops improving after a
couple of generations, with the best car stuck behind the first rows of traffic. I measured two fixes over 8 training
runs each ([#3](https://github.com/Yoyito3D1/self-driving-car/issues/3)):

| Setting | Runs that cleared their track | Unseen tracks cleared (average) |
| --- | --- | --- |
| Neither | 2/8 | 15% |
| 5% brand-new random brains every generation | 3/8 | 21% |
| Mutation rate that rises while the record is stuck | 1/8 | 9% |

Random newcomers help a little and cost nothing, so they are on by default. A rising mutation rate gets stuck runs
further on their own track but produces brains that generalise worse, so it is opt-in. Getting stuck early is still
common: 5 of the 6 fresh runs trained for the demo brain never got going.

**Breeding from more than one parent.** Copying only the single best car throws away everything the runners-up found.
Now children come from the best 5 cars, and crossover mixes two of them weight by weight. Measured over 32 runs on two
training tracks ([#9](https://github.com/Yoyito3D1/self-driving-car/issues/9)):

| Parents | Runs that cleared their track | Unseen tracks cleared (average) |
| --- | --- | --- |
| Best car only | 7/32 | 13% |
| Best 5, with crossover | 16/32 | 22% |

More parents *without* crossover did not help, and 10 parents with crossover was worse than 1: the extra parents are
mostly cars that crashed early. So the default is 5 with crossover; both can be changed in the page and the trainer.

**Zig-zagging.** Fitness is distance, so nothing stops a brain from twitching its steering: the demo brain switches
steering about 460 times per km, every 2 metres. *Reward smooth driving* (`--fitness smooth`) subtracts 0.2 m for every
steering change and 0.1 m for every frame of braking, never more than half the distance
([#12](https://github.com/Yoyito3D1/self-driving-car/issues/12)). Trained from random brains, 32 runs each:

| Fitness | Runs that cleared their track | Steering changes per km | Unseen tracks cleared, brains that drive* |
| --- | --- | --- | --- |
| Distance | 16/32 | 401 | 43% |
| Smooth | 11/32 | 242 | 42% |

* runs whose brain clears at least 20% of the unseen tracks (13 and 9 of them).

Smooth fitness cuts the zig-zag by 40% and the brains that learn to drive generalise just as well, but fewer runs get
going: penalising every early twitch makes the first steps harder. Fine-tuning the demo brain with it didn't make that
brain smoother. So it stays an option, off by default. Two traps it fell into on the way: a smoother car that hadn't
cleared the track could outscore the one that had (now the clearer always wins), and with penalties alone the first random
generations all scored 0 (now penalties take at most half the distance).

**Choosing the sensors and network.** The 5 rays and 6 hidden neurons came from the tutorial; nobody had tried others.
Now they can be changed ([#13](https://github.com/Yoyito3D1/self-driving-car/issues/13)). 16 training runs each, 100
generations from random brains on two tracks:

| Network | Runs that cleared their track | Unseen tracks cleared (average) | Best brain | Time per generation |
| --- | --- | --- | --- | --- |
| 3 rays, 4 hidden | 4/16 | 13% | 100% | 0.29 s |
| 5 rays, 6 hidden (default) | 9/16 | 24% | 76% | 0.42 s |
| 9 rays over 120°, 8 hidden | 15/16 | 28% | 58% | 0.54 s |
| 15 rays over 150°, 8 + 6 hidden | 10/16 | 22% | 84% | 0.58 s |

More rays make training much more reliable (9 rays got going in 15 of 16 runs), while 15 rays and two hidden layers add
cost without helping on average. The surprise is the other end: one 3-ray brain with 4 hidden neurons, after only 18
generations, clears all 50 unseen tracks and steers 5 times per km instead of 460. Small networks rarely get going, but
when they do they generalise well: fewer weights leave less to overfit.

**Moving traffic.** In calm traffic every car drives at one speed and never changes lanes: the road is a fixed maze
sliding down. *Normal* and *chaotic* traffic ([#14](https://github.com/Yoyito3D1/self-driving-car/issues/14)) give each
car its own speed (2 ± 0.3 or ± 0.6 px/frame) and make it change lanes now and then. Three rules keep it sane: a car
slows to the speed of the one ahead, changes lanes only into a clear lane, and never pulls up alongside cars that fill
the other lanes, so the road is never walled off. A test drives 16 tracks for 8,000 frames and checks no two traffic
cars ever touch. Speeds and lane changes come from a second random stream of the track seed, so every mode starts from
the same layout, and calm traffic never changes lanes. One trap: cars held up behind slower ones make moving traffic
about 5–12% slower than its nominal speed, so the stall rule now measures cars against how far traffic has really gone
on average, not against the nominal speed.

Moving traffic is much harder to learn:

| Trained in | Runs that cleared their track (100 generations) | Unseen tracks cleared, in the same traffic |
| --- | --- | --- |
| Calm | 4/12 | 8% (best 36%) |
| Normal | 0/12 | 0.2% (best 2%) |
| Chaotic | 0/12 | 0% |

A bigger network (9 rays), gentler traffic, only speeds or only lane changes each cleared 1 to 3 training tracks of 8,
and ranking brains over 5 tracks per generation (what made calm brains generalise) cleared none. On average they handled
at most 1% of unseen tracks (the best single brain: 8%). The 3-ray demo brain of the time cleared 50 of 50 in calm traffic and 1 of 50 in normal or chaotic.
My first guess was that the network sees one frame of distances, so it can't tell how fast anything is moving. So
*Sense motion* adds a second input per ray: how fast its reading is closing in
([#18](https://github.com/Yoyito3D1/self-driving-car/issues/18)). It didn't help: with it, 5 of 12 calm runs cleared
(6.5% of unseen tracks, against 4 of 12 and 8.2% without) and 0 of 12 in normal or chaotic traffic, with 0% of unseen
tracks. 300 generations instead of 100 didn't either: 1 run of 6 cleared its normal-traffic track with motion and 1 of 6
without, none of them cleared an unseen one, and records mostly stalled after the first 50 to 150 generations. So seeing motion wasn't the bottleneck; my guess
now is the search itself, which keeps finding a brain that knows one track's traffic by heart and then stops improving.
Calm stays the default, the demo brain stays a calm-traffic brain, and *Sense motion* stays an option, off by default.

**Curvy roads.** A curvy road ([#15](https://github.com/Yoyito3D1/self-driving-car/issues/15)) adds two sine waves to
the centre line, with their own random stream of the track seed, so the traffic layout stays the same on both roads. The curves
ease in after the start line and are scaled so they are never steeper than 0.35 px sideways per px forward. A
car that only drives straight ahead leaves the road, and a test checks that. The road never turns back on itself, so distance can still
be measured as height up the screen and none of the fitness, stall or benchmark code changed. Each car gets only the border
segments near it, so a frame costs about 0.22 ms instead of 0.14 ms for 150 cars. Curves turned out to be about as
learnable as a straight road, and they teach more:

| Trained on (calm, 100 generations, 12 runs) | Runs that cleared their track | Unseen curvy tracks cleared | Unseen straight tracks cleared |
| --- | --- | --- | --- |
| Straight road | 4 of 12 | not measured | 8.2% |
| Curvy road | 6 of 12 | 8.0% | 8.3% |

Brains trained on curves do as well on straight roads as brains trained there. The 3-ray demo brain of the time went the other way:
it cleared 50 of 50 straight tracks and 0 of 50 curvy ones, because it had learned to steer only around traffic and never along
the road. So the demo brain was retrained on curves (see *Pre-trained brain* below). Straight stays the default.

**Parking on a lane line.** Brains trained from scratch on a straight road kept finding the same trick:
- They sit on the line between two lanes and never steer.
- Two traffic cars side by side left exactly 42 px between them, and the 30 px car fits through.
- A car with no brain at all, driving dead straight on either lane line, cleared 20 of 20 tracks.
- So the genetic algorithm had found a hole in the environment, not a way to drive: specification gaming
  ([#19](https://github.com/Yoyito3D1/self-driving-car/issues/19)).

I fixed the environment, not the fitness. A penalty for driving on a line would be a rule I tell the network, not
something it learns. Now:
- Two cars side by side lean towards each other by up to 14 px, which usually closes the gap.
- A car on its own drifts up to 8 px either way.
- The offsets have their own random stream, so lanes and spacing along the road are unchanged.
- Traffic never leaves its lane, and a test checks every row still has a gap at least 90 px wide.

The brainless car now gets through 1 of 40 times (20 tracks, on each lane line). About a third of side-by-side pairs
still leave room, so squeezing through is still possible, but no trained brain took it. Training from scratch
(12 runs, straight road, calm traffic, 100 generations):

| | Pairs of side-by-side cars passed by squeezing between them | Runs that cleared their track | Unseen tracks cleared (mean, best) |
| --- | --- | --- | --- |
| Before | 218 of 726 (30%) | 3 of 12 | 8.2%, 36% |
| Before, scored on the new tracks | | | 1.5%, 8% |
| After | 0 of 466 | 4 of 12 | 5.3%, 52% |

Straight roads got harder: brains pass fewer pairs because they get less far. Most of the old unseen score was the trick:
- On the new held-out tracks, the "before" brains clear 1.5%.
- The five that squeezed in at least a fifth of their pairs fall from 15% to 1%; the others go from 3% to 2%.
- Brains trained on the new tracks do better there (5.3%), but the typical run is still weak: 7 of 12 clear none,
  and one brain at 52% carries the mean.
- The demo brain squeezed through 0% of pairs before the change, and still clears 50 of 50 straight and 49 of 50 curvy.

**500 cars at 10× speed.** The heaviest moment is the start of a generation, when every car is alive and bunched up.
I measured it in the browser as 10 simulation steps plus one drawing, over the first 100 steps of 4 tracks ([#16](https://github.com/Yoyito3D1/self-driving-car/issues/16)):

| Per frame, first 100 steps of a run | Before | After |
| --- | --- | --- |
| 150 cars, 5 rays | 6.7 ms | 4.6 ms |
| 500 cars, 5 rays | 20.7 ms | 13.0 ms |
| 500 cars, 9 rays | 23.4 ms | 15.5 ms |

Now even that frame fits in 60 fps (16.7 ms). Two changes did it. First, every car keeps a bounding box, and collisions and rays test
boxes before running the exact segment test, which most border pieces and traffic cars never reach. Second, the faint cars
behind the leader are drawn as one path with one fill instead of one rounded rectangle each. Neither changes behaviour,
and a test proves it: three whole training runs, recorded before the change, must give exactly the same fitness for every car
(re-recorded once since, when #19 changed the tracks on purpose).

**Clearing a track is not the same as learning to drive.** A brain that clears its training track can still fail most
new ones, so 50 tracks are held out: their seeds are reserved, the trainer refuses to use them, and the benchmark scores
brains only there ([#11](https://github.com/Yoyito3D1/self-driving-car/issues/11)). Two findings:

- Ranking brains by their average over 5 tracks per generation generalised better than using 1 track: 78% of unseen
  tracks cleared against 48%, in the runs that got going.
- More training is not always better. The 78% brain, trained for 150 more generations, still scored 78% with one random
  seed but only 50% with another ([#4](https://github.com/Yoyito3D1/self-driving-car/issues/4)). Demo brains are chosen by the benchmark, not by their training record.

**Fresh tracks every generation didn't help.** If one fixed track is a training set of one, the obvious fix is a new
track every generation, so no layout can be learned by heart
([#21](https://github.com/Yoyito3D1/self-driving-car/issues/21)). I wrote the bar down before measuring: adopt it only if
at least 6 of 12 runs clear 10% of unseen tracks, and at least 3 more than the better of 1 and 3 fixed tracks per
generation. Every variant got the same budget, 300 track-runs: 12 runs on a straight road in calm traffic, and fixed tracks move on to the next one after each clear.

| Training tracks | Runs clearing ≥ 10% of unseen tracks | Unseen tracks cleared (mean, best) | Generations with a new best* |
| --- | --- | --- | --- |
| 1 fixed track | 0 of 12 | 1.8%, 6% | 5% |
| 3 fixed tracks | 4 of 12 | 5.8%, 18% | 8% |
| 1 fresh track | 0 of 12 | 0%, 0% | 74% |
| 3 fresh tracks | 1 of 12 | 2.2%, 24% | 62% |

* on fixed tracks, a new record; on fresh tracks, another car beating the unchanged parent on that generation's tracks.

The last column suggests why:
- On fixed tracks a new best is rare. On fresh ones another car beats the parent in most generations, yet the final
  brains clear almost no unseen tracks, so those wins look like luck rather than skill: the winner's curse. Picking the
  best of 150 cars on one noisy test rewards the luckiest.
- The search turns into a random walk. Generations were also about half as long, as expected when every track is new
  to every brain, so the fresh variants used about half the simulation time.
- Fixed tracks let a good brain prove itself again and again. Three of them looked best here (4 of 12 runs against 0,
  p ≈ 0.07), so I ran the test again on fresh seeds, 24 runs each, with the bar written down first
  ([#22](https://github.com/Yoyito3D1/self-driving-car/issues/22)). It didn't hold up: 7 against 5 runs, mean 8.8% against
  7.1%, p ≈ 0.75. The same 1-track setting averaged 1.8% on one set of seeds and 7.1% on the other (one 84% brain), so
  a 4-point gap from 12 runs, like #21's, can be chance. The trainer still defaults to one track; `--tracks-per-gen` tries more.

So the option was not added. Making fresh tracks work would need each brain scored on many more tracks per
generation, to average out the luck. I didn't test that.

**What I'd take to other projects.**

- Measure before believing: the fix I expected to work best (the rising mutation rate) made results worse.
- Keep the core free of the browser. The simulation runs in Node, so the same code powers the page, the headless
  trainer, the benchmark and the tests. A test fails if a core module touches `document` or `window`.
- Turn rules into tests. Elitism, determinism, relative URLs, held-out seeds and "the demo brain still clears 70% of
  the benchmark" each have one, so a change that breaks them fails CI.

## Run it locally

ES modules don't load from `file://`, so serve the folder:

```bash
npm start          # zero-dependency Node server at http://localhost:8080
# or
python -m http.server 8080
```

Run the tests (Node 22+):

```bash
npm test
```

### Train from the command line

Training in the browser is capped by the screen's frame rate. In Node it runs as fast as the CPU allows:

```bash
npm run train -- --generations 50                     # random start, writes brains/best.json
npm run train -- --generations 50 --resume brains/best.json   # keep going
npm run train -- --tracks 5 --generations 500         # clear 5 different tracks in a row
npm run train -- --tracks-per-gen 5                   # rank brains by their average over 5 tracks
npm run train -- --fitness smooth                     # penalise zig-zagging and braking
npm run train -- --rays 9 --spread 120 --hidden 8     # another sensor fan and network
npm run train -- --traffic chaotic                    # varied speeds and lane changes
npm run train -- --traffic normal --motion            # also feed each ray's closing speed
npm run train -- --road curvy                         # curves generated from the track seed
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
npm run benchmark -- --brain brains/best.json --road curvy  # on the curvy version of the same tracks
```

First results (100 generations × 150 cars each, scored on the 50 unseen tracks):

| Training | Run 1 | Run 2 |
| --- | --- | --- |
| 1 track per generation | 0% cleared (stuck early) | 48% cleared |
| 5 tracks per generation | 6% cleared (stuck early) | 78% cleared |

When training gets going, ranking brains on several tracks generalises better. But half the runs got stuck early
whichever way they trained (see *The plateau problem* above).

### Pre-trained brain

The live demo starts from `brains/pretrained.json`: a brain with 7 sensor rays over 120° and 8 hidden neurons,
trained on curvy roads. It clears **50 of 50 unseen straight tracks and 49 of 50 unseen curvy ones**. Three commands
reproduce it exactly, in about 30 minutes:

```bash
npm run train -- --road curvy --tracks-per-gen 3 --tracks 9 --generations 300 --rays 7 --spread 120 --hidden 8 --seed 2300 --rng 3 --out brains/step1.json
npm run train -- --road curvy --tracks-per-gen 5 --tracks 15 --generations 200 --resume brains/step1.json --seed 5300 --rng 33 --out brains/step2.json
npm run train -- --road curvy --fitness smooth --mutation 0.05 --tracks-per-gen 5 --tracks 15 --generations 150 --resume brains/step2.json --seed 6100 --rng 41 --out brains/pretrained.json
```

The first step clears 9 curvy tracks in 70 generations (76% straight, 54% curvy). The second, on 5 tracks per generation,
gets it to 90% on both roads. The third, with smooth-driving fitness and a low mutation rate, gets it to 100% and 98%.
These three runs were picked by the benchmark out of 40 tries. The 3-ray network that drove the demo before
([#13](https://github.com/Yoyito3D1/self-driving-car/issues/13)) cleared all 50 straight tracks with only 5 steering changes per km, but it
never learned curves, from scratch or fine-tuned. Brains that follow curves steer much more: this one makes about 460 steering changes per km, about 9 a second.
A test re-runs the benchmark on both roads, so any change to the physics, sensors, traffic or roads that breaks the demo brain fails CI. "Load pre-trained" in the page brings it back, with its 7 rays; "Reset brain" starts
from random brains with the default 5 rays.

### Controls

| Key | Action |
| --- | --- |
| Arrows / WASD | Drive (in *Drive yourself* mode) |
| On-screen ← → ↓ ↑ | Drive on a touch screen (hold two at once to steer while accelerating) |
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
  evolution.js        The genetic algorithm: elitism, parents (top K), next generation, adaptive mutation
  trainer.js          Generations back to back, for headless training (one or several tracks per generation)
  benchmark.js        Scores a brain on 50 held-out tracks (clears, distance, steering and braking per km)
  config.js           All tunables
  main.js             Page: rendering, camera, UI, generations, saving
  car.js              Car physics, collisions, fitness, drawing; connects sensor → brain → controls
  sensor.js           Ray casting and readings (count, length and spread from the architecture)
  network.js          Neural network: feed-forward, mutation, crossover, clone, (de)serialisation
  road.js             Lanes and borders, straight or curvy (curves from the track seed)
  traffic.js          Seeded PRNG, traffic layout (lanes, positions, offsets), how traffic drives (speeds, lane changes)
  controls.js         Keyboard / dummy / AI controls
  visualizer.js       Draws the network on a canvas, whatever its size
  history.js          Best and average distance per generation, for the chart
  chart.js            Draws the progress chart on a canvas
  storage.js          Saves and loads the best brain and the chart history
  utils.js            lerp, clamp, segment and polygon intersection
tests/                Unit tests (node:test)
scripts/serve.js      Tiny static server for local development
scripts/train.js      Command-line trainer (npm run train)
scripts/benchmark.js  Generalisation benchmark (npm run benchmark)
```

## Roadmap

What's planned next (curved roads, more cars and more) is tracked in the
[roadmap issue](https://github.com/Yoyito3D1/self-driving-car/issues/17).

## Credits

The idea of a ray-sensor car learning to drive through traffic is inspired by
Radu Mariescu-Istodor's free "Self-driving car with JavaScript" course.
This implementation is my own and adds seeded tracks, elitism, early stopping, curriculum tracks, headless training,
a held-out generalisation benchmark, the pre-trained demo brain, the progress chart, the drive-yourself mode and unit
tests.

## License

[MIT](LICENSE)
