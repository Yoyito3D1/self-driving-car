// npm run benchmark -- [options]
// Scores a brain on fixed tracks it was never trained on.
import { parseArgs } from 'node:util';
import { readFileSync } from 'node:fs';
import { benchmark } from '../src/benchmark.js';
import { parseState } from '../src/storage.js';
import { brainFits } from '../src/car.js';
import { BENCHMARK_TRACKS, PX_PER_METRE, ROADS, TRAFFIC_MODES } from '../src/config.js';

const HELP = `Score a trained brain on ${BENCHMARK_TRACKS} fixed tracks that training never uses.

Usage: npm run benchmark -- [options]

  --brain <file>   brain file written by npm run train (default brains/best.json)
  --tracks <n>     number of benchmark tracks (default ${BENCHMARK_TRACKS})
  --traffic <mode> calm, normal or chaotic (default: the traffic the brain was
                   trained in, from its file)
  --road <shape>   straight or curvy (default: the road the brain was trained on)
  --verbose        one line per track
  -h, --help       show this help

The same brain always gets the same score.`;

function fail(message) {
  console.error(`Error: ${message}\n\nRun "npm run benchmark -- --help" for usage.`);
  process.exit(1);
}

let values;
try {
  ({ values } = parseArgs({
    options: {
      brain: { type: 'string', default: 'brains/best.json' },
      tracks: { type: 'string', default: String(BENCHMARK_TRACKS) },
      traffic: { type: 'string' },
      road: { type: 'string' },
      verbose: { type: 'boolean', default: false },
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

const tracks = Number(values.tracks);
if (!Number.isInteger(tracks) || tracks < 1 || tracks > 1000) fail('--tracks must be a whole number from 1 to 1000');
if (values.traffic !== undefined && !Object.hasOwn(TRAFFIC_MODES, values.traffic)) {
  fail(`--traffic must be ${Object.keys(TRAFFIC_MODES).join(', ')}`);
}
if (values.road !== undefined && !ROADS.includes(values.road)) fail(`--road must be ${ROADS.join(' or ')}`);

let state;
try {
  state = parseState(JSON.parse(readFileSync(values.brain, 'utf8')));
} catch (error) {
  fail(`could not read ${values.brain}: ${error.message}`);
}
if (!state?.brain) fail(`${values.brain} does not contain a valid brain`);
if (!brainFits(state.brain, state.architecture)) fail(`${values.brain}: the brain does not fit the network saved with it`);

const metres = (px) => `${Math.round(px / PX_PER_METRE)} m`;
const percent = (x) => `${Math.round(x * 100)}%`;
const started = Date.now();
const traffic = values.traffic ?? state.traffic;
const road = values.road ?? state.road;
const score = benchmark(state.brain, { tracks, architecture: state.architecture, traffic, road });

if (values.verbose) {
  for (const r of score.results) {
    console.log(
      `track ${r.seed}  ${metres(r.distance).padStart(7)}  overtaken ${String(r.overtaken).padStart(2)}/${r.traffic}` +
        `  steering changes ${String(r.steeringChanges).padStart(4)}  braking ${String(r.brakingFrames).padStart(4)}` +
        (r.cleared ? '  CLEARED' : ''),
    );
  }
}
console.log(
  `${values.brain} (generation ${state.generation - 1}) on ${tracks} unseen ${road} tracks in ${traffic} traffic: ` +
    `cleared ${score.cleared}/${tracks} (${percent(score.clearedRate)}), ` +
    `traffic overtaken ${percent(score.averageOvertaken)} on average, ` +
    `average distance ${metres(score.averageDistance)}, ` +
    `${Math.round(score.steeringPerKm)} steering changes and ${Math.round(score.brakingPerKm)} braking frames per km ` +
    `[${((Date.now() - started) / 1000).toFixed(1)}s]`,
);
