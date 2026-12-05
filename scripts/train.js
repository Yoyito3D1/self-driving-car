// npm run train -- [options]
// Trains in Node, without a browser, and writes the best brain to a JSON file
// in the same format the page saves in localStorage.
import { parseArgs } from 'node:util';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { train } from '../src/trainer.js';
import { parseState, recordFor, serializeState } from '../src/storage.js';
import { mulberry32 } from '../src/traffic.js';
import { CROSSOVER, FITNESS, HELD_OUT_SEED_START, PARENTS, PX_PER_METRE, RANDOM_SHARE } from '../src/config.js';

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
  const randomShare = Number(values['random-share']);
  if (!(randomShare >= 0 && randomShare <= 0.5)) fail('--random-share must be a number from 0 to 0.5');

  return {
    generations: int('generations', 1, 100000),
    population: int('population', 1, 5000),
    mutation,
    adaptive: values.adaptive,
    randomShare,
    parents: int('parents', 1, 50),
    crossover: values['no-crossover'] ? false : values.crossover || CROSSOVER,
    fitness: values.fitness,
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
  return state;
}

const args = readArgs();
const resumed = args.resume ? readResume(args.resume) : null;
const seed = args.seed ?? resumed?.trackSeed ?? Math.floor(Math.random() * 1e9);
args.fitness ??= resumed?.fitnessMode ?? FITNESS; // keep scoring a resumed brain the way it was trained
const metres = (px) => `${Math.round(px / PX_PER_METRE)} ${args.fitness === 'smooth' ? 'pts' : 'm'}`;
mkdirSync(dirname(args.out), { recursive: true });

console.log(
  `Training: ${args.generations} generations × ${args.population} cars, mutation ${args.mutation}` +
    `${args.adaptive ? ' (adaptive)' : ' (fixed)'}, ${Math.round(args.randomShare * 100)}% random newcomers, ` +
    `${args.parents} parent(s)${args.crossover && args.parents > 1 ? ' with crossover' : ''}, ` +
    `${args.fitness} fitness, track seed ${seed}, ${args.tracksPerGeneration} track(s) per generation, stop after ${args.tracks} cleared` +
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
  seed,
  tracks: args.tracks,
  tracksPerGeneration: args.tracksPerGeneration,
  brain: resumed?.brain ?? null,
  record: recordFor(resumed, { trackSeed: seed, fitnessMode: args.fitness }),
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
