// npm run train -- [options]
// Trains in Node, without a browser, and writes the best brain to a JSON file
// in the same format the page saves in localStorage.
import { parseArgs } from 'node:util';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { train } from '../src/trainer.js';
import { parseState, recordFor, serializeState } from '../src/storage.js';
import { DEFAULT_ARCHITECTURE, brainFits, brainShape, parseArchitecture, parseHiddenLayers } from '../src/car.js';
import { mulberry32 } from '../src/traffic.js';
import { CROSSOVER, FITNESS, HELD_OUT_SEED_START, PARENTS, PX_PER_METRE, RANDOM_SHARE, ROAD, ROADS, TRAFFIC, TRAFFIC_MODES } from '../src/config.js';

const HELP = `Train the self-driving car without a browser.

Usage: npm run train -- [options]

  --generations <n>   generations to run (default 100)
  --population <n>    cars per generation (default 150)
  --mutation <x>      base mutation rate, 0 to 1 (default 0.15)
  --adaptive          raise the mutation rate while training is stuck, and reset
                      it on the next record (off by default)
  --random-share <x>  share of each generation that is new random brains,
                      0 to 0.5 (default ${RANDOM_SHARE})
  --parents <n>       children come from the record holder plus the generation's
                      best other brains, n in all (default ${PARENTS})
  --crossover, --no-crossover
                      each child mixes the weights of two parents, or not
                      (default ${CROSSOVER ? 'on' : 'off'}; no effect with --parents 1)
  --fitness <mode>    distance: how far a car gets; smooth: distance minus a
                      penalty for every steering change and braking frame,
                      so cars learn to drive without zig-zagging
                      (default: from --resume, else ${FITNESS}). Smooth scores
                      are shown in points: metres minus penalties
  --traffic <mode>    calm: traffic at one speed, never changing lanes; normal or
                      chaotic: varied speeds and lane changes, more of both in
                      chaotic (default: from --resume, else ${TRAFFIC})
  --road <shape>      straight, or curvy: curves generated from the track seed
                      (default: from --resume, else ${ROAD})
  --rays <n>          sensor rays, 3 to 15 (default ${DEFAULT_ARCHITECTURE.rays})
  --ray-length <px>   how far the rays reach, 60 to 400 (default ${DEFAULT_ARCHITECTURE.rayLength})
  --spread <degrees>  angle the rays fan out over, 10 to 270 (default ${DEFAULT_ARCHITECTURE.raySpread})
  --hidden <sizes>    hidden layers, e.g. 6 or 8,6: 1 to 3 layers of 1 to 16
                      neurons (default ${DEFAULT_ARCHITECTURE.hidden.join(',')}). A resumed brain keeps
                      its own sensors and layers
  --motion            also feed the network how fast each ray's reading is
                      closing in (a second input per ray; off by default)
  --seed <n>          first track seed (default: from --resume, else random)
  --tracks <n>        stop after clearing this many tracks in total (default 1)
  --tracks-per-gen <n>  drive every generation on n tracks (seed, seed + 1, …)
                      and rank brains by average distance; slower, but brains
                      learn to drive instead of memorising one track (default 1)
  --out <file>        where to write the best brain (default brains/best.json)
  --resume <file>     continue from a brain file written by this command
  --rng <n>           seed for mutations, to make the whole run reproducible
  -h, --help          show this help

The brain file is written after every generation, so Ctrl+C keeps progress.
Seeds from ${HELD_OUT_SEED_START} up are kept for npm run benchmark and can't be used here.`;

function fail(message) {
  console.error(`Error: ${message}\n\nRun "npm run train -- --help" for usage.`);
  process.exit(1);
}

function readArgs() {
  let values;
  try {
    ({ values } = parseArgs({
      options: {
        generations: { type: 'string', default: '100' },
        population: { type: 'string', default: '150' },
        mutation: { type: 'string', default: '0.15' },
        adaptive: { type: 'boolean', default: false },
        'random-share': { type: 'string', default: String(RANDOM_SHARE) },
        parents: { type: 'string', default: String(PARENTS) },
        crossover: { type: 'boolean', default: false },
        'no-crossover': { type: 'boolean', default: false },
        fitness: { type: 'string' },
        traffic: { type: 'string' },
        road: { type: 'string' },
        rays: { type: 'string' },
        'ray-length': { type: 'string' },
        spread: { type: 'string' },
        hidden: { type: 'string' },
        motion: { type: 'boolean' },
        seed: { type: 'string' },
        tracks: { type: 'string', default: '1' },
        'tracks-per-gen': { type: 'string', default: '1' },
        out: { type: 'string', default: 'brains/best.json' },
        resume: { type: 'string' },
        rng: { type: 'string' },
        help: { type: 'boolean', short: 'h', default: false },
      },
    }));
  } catch (error) {
    fail(error.message);
  }
  if (values.help) {
    console.log(HELP);
    process.exit(0);
  }

  const int = (name, min, max) => {
    const n = Number(values[name]);
    if (!Number.isInteger(n) || n < min || n > max) fail(`--${name} must be a whole number from ${min} to ${max}`);
    return n;
  };
  const mutation = Number(values.mutation);
  if (!(mutation >= 0 && mutation <= 1)) fail('--mutation must be a number from 0 to 1');
  if (values.fitness !== undefined && !['distance', 'smooth'].includes(values.fitness)) {
    fail('--fitness must be distance or smooth');
  }
  if (values.traffic !== undefined && !Object.hasOwn(TRAFFIC_MODES, values.traffic)) {
    fail(`--traffic must be ${Object.keys(TRAFFIC_MODES).join(', ')}`);
  }
  if (values.road !== undefined && !ROADS.includes(values.road)) fail(`--road must be ${ROADS.join(' or ')}`);
  const randomShare = Number(values['random-share']);
  if (!(randomShare >= 0 && randomShare <= 0.5)) fail('--random-share must be a number from 0 to 0.5');

  const custom = ['rays', 'ray-length', 'spread', 'hidden', 'motion'].filter((name) => values[name] !== undefined);
  if (custom.length && values.resume) fail(`--${custom[0]} can't be used with --resume: a resumed brain keeps its own network`);
  let architecture = DEFAULT_ARCHITECTURE;
  if (custom.length) {
    const hidden = values.hidden === undefined ? DEFAULT_ARCHITECTURE.hidden : parseHiddenLayers(values.hidden);
    if (!hidden) fail('--hidden must be 1 to 3 layer sizes from 1 to 16, like 6 or 8,6');
    const number = (name, fallback) => (values[name] === undefined ? fallback : Number(values[name]));
    architecture = parseArchitecture({
      rays: number('rays', DEFAULT_ARCHITECTURE.rays),
      rayLength: number('ray-length', DEFAULT_ARCHITECTURE.rayLength),
      raySpread: number('spread', DEFAULT_ARCHITECTURE.raySpread),
      hidden,
      motion: Boolean(values.motion),
    });
    if (!architecture) fail('--rays must be 3 to 15, --ray-length 60 to 400 and --spread 10 to 270');
  }

  return {
    architecture,
    generations: int('generations', 1, 100000),
    population: int('population', 1, 5000),
    mutation,
    adaptive: values.adaptive,
    randomShare,
    parents: int('parents', 1, 50),
    crossover: values['no-crossover'] ? false : values.crossover || CROSSOVER,
    fitness: values.fitness,
    traffic: values.traffic,
    road: values.road,
    seed: values.seed === undefined ? undefined : int('seed', 0, HELD_OUT_SEED_START - 1),
    tracks: int('tracks', 1, 1000),
    tracksPerGeneration: int('tracks-per-gen', 1, 100),
    out: values.out,
    resume: values.resume,
    rngSeed: values.rng === undefined ? undefined : int('rng', 0, 2 ** 32 - 1),
  };
}

function readResume(file) {
  let state;
  try {
    state = parseState(JSON.parse(readFileSync(file, 'utf8')));
  } catch (error) {
    fail(`could not read ${file}: ${error.message}`);
  }
  if (!state?.brain) fail(`${file} does not contain a valid brain`);
  if (!brainFits(state.brain, state.architecture)) fail(`${file}: the brain does not fit the network saved with it`);
  return state;
}

const args = readArgs();
const resumed = args.resume ? readResume(args.resume) : null;
const seed = args.seed ?? resumed?.trackSeed ?? Math.floor(Math.random() * 1e9);
args.fitness ??= resumed?.fitnessMode ?? FITNESS; // keep scoring a resumed brain the way it was trained
args.traffic ??= resumed?.traffic ?? TRAFFIC; // and in the same traffic
args.road ??= resumed?.road ?? ROAD; // on the same road
if (resumed) args.architecture = resumed.architecture;
const metres = (px) => `${Math.round(px / PX_PER_METRE)} ${args.fitness === 'smooth' ? 'pts' : 'm'}`;
mkdirSync(dirname(args.out), { recursive: true });

console.log(
  `Training: ${args.generations} generations × ${args.population} cars, mutation ${args.mutation}` +
    `${args.adaptive ? ' (adaptive)' : ' (fixed)'}, ${Math.round(args.randomShare * 100)}% random newcomers, ` +
    `${args.parents} parent(s)${args.crossover && args.parents > 1 ? ' with crossover' : ''}, ` +
    `${args.fitness} fitness, ${args.traffic} traffic, ${args.road} road, network ${brainShape(args.architecture).join('→')}, ${args.architecture.rays} rays ` +
    `${args.architecture.rayLength} px over ${args.architecture.raySpread}°${args.architecture.motion ? ' with motion' : ''}, track seed ${seed}, ${args.tracksPerGeneration} track(s) per generation, stop after ${args.tracks} cleared` +
    (resumed ? `, resuming from ${args.resume} (generation ${resumed.generation})` : '') +
    ` → ${args.out}`,
);

const started = Date.now();
let lap = started;
let result;
try {
  result = train({
  generations: args.generations,
  population: args.population,
  mutation: args.mutation,
  adaptive: args.adaptive,
  randomShare: args.randomShare,
  parents: args.parents,
  crossover: args.crossover,
  fitness: args.fitness,
  architecture: args.architecture,
  traffic: args.traffic,
  road: args.road,
  seed,
  tracks: args.tracks,
  tracksPerGeneration: args.tracksPerGeneration,
  brain: resumed?.brain ?? null,
  record: recordFor(resumed, { trackSeed: seed, fitnessMode: args.fitness, traffic: args.traffic, road: args.road }),
  startGeneration: resumed ? resumed.generation : 1,
  rng: args.rngSeed === undefined ? Math.random : mulberry32(args.rngSeed),
  onGeneration(report, parent) {
    const now = Date.now();
    console.log(
      [
        `gen ${String(report.generation).padStart(4)}`,
        report.seeds.length > 1 ? `tracks ${report.seeds[0]}–${report.seeds.at(-1)}` : `track ${report.trackSeed}`,
        `best ${metres(report.best).padStart(7)}`,
        `average ${metres(report.average).padStart(7)}`,
        `record ${metres(report.record).padStart(7)}`,
        `overtaken ${String(report.overtaken).padStart(2)}/${report.traffic}`,
        `mutation ${report.mutation.toFixed(2)}`,
        `${((now - lap) / 1000).toFixed(1)}s`,
        report.cleared ? 'CLEARED' : '',
      ]
        .filter(Boolean)
        .join('  '),
    );
    lap = now;
    writeFileSync(
      args.out,
      serializeState({
        brain: parent.brain,
        fitness: parent.record,
        fitnessMode: args.fitness,
        traffic: args.traffic,
        road: args.road,
        architecture: args.architecture,
        generation: report.generation + 1,
        trackSeed: report.trackSeed,
      }),
    );
  },
  });
} catch (error) {
  fail(error.message);
}

const total = ((Date.now() - started) / 1000).toFixed(1);
console.log(
  `Done in ${total}s: ${result.tracksCleared}/${args.tracks} track(s) cleared, ` +
    `record ${metres(result.record)} on track ${result.trackSeed}. Brain saved to ${args.out}`,
);
