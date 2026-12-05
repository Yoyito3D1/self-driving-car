// The page: canvas rendering, camera, UI controls, timers and saving.
// The rules of the world live in simulation.js.
import { SENSOR_RAYS } from './car.js';
import { Simulation } from './simulation.js';
import { adaptiveMutation, chooseParent } from './evolution.js';
import { drawNetwork } from './visualizer.js';
import { brainFitsCurrentNetwork, loadState, needsPretrained, parseState, saveState } from './storage.js';
import { PX_PER_METRE, RANDOM_SHARE, ROAD_WIDTH } from './config.js';
import { clamp, lerp } from './utils.js';

const INPUT_LABELS = [...Array.from({ length: SENSOR_RAYS }, (_, i) => `s${i + 1}`), 'v'];
const OUTPUT_LABELS = ['↑', '←', '→', '↓'];
const PRETRAINED_URL = new URL('../brains/pretrained.json', import.meta.url); // relative: works under any subpath
const HINTS = {
  train: 'Each generation drives mutated copies of the best brain so far. The best car is saved automatically.',
  demo: 'The best brain so far drives alone (on a first visit: a brain pre-trained on many tracks). Nothing is learned here.',
  drive: 'Drive with the arrow keys or WASD. The network shows what the AI would do in your place.',
};

// ---------------------------------------------------------------- state
const $ = (id) => document.getElementById(id);
const roadCanvas = $('roadCanvas');
const netCanvas = $('networkCanvas');
const roadCtx = roadCanvas.getContext('2d');
const netCtx = netCanvas.getContext('2d');

const settings = {
  population: 150,
  mutation: 0.15,
  adaptive: false,
  newcomers: true,
  speed: 1,
  autoEvolve: true,
  newTrackOnClear: true,
};

const stored = loadState();
const app = {
  mode: 'train',
  generation: stored?.generation ?? 1,
  trackSeed: stored?.trackSeed ?? randomSeed(), // the training track
  runSeed: null, // the track of the current run
  record: stored?.fitness ?? 0,
  stagnation: 0, // generations in a row without a new record
  run: null, // the current Simulation
  camY: 0,
  paused: false,
  timer: null,
};

function randomSeed() {
  return Math.floor(Math.random() * 1e9);
}

const metres = (px) => `${Math.round(px / PX_PER_METRE)} m`;
const trackName = () => `#${String((app.runSeed ?? app.trackSeed) % 10000).padStart(4, '0')}`;

/** The stored brain, if it exists and matches the current network shape. */
function savedBrain() {
  const brain = loadState()?.brain;
  return brain && brainFitsCurrentNetwork(brain) ? brain : null;
}

/** The brain shipped with the site, or null if it can't be loaded (the page then starts from random brains). */
async function fetchPretrained() {
  try {
    const response = await fetch(PRETRAINED_URL);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const state = parseState(await response.json());
    if (!state?.brain || !brainFitsCurrentNetwork(state.brain)) throw new Error('not a valid brain for this network');
    return state;
  } catch (error) {
    console.warn('Could not load the pre-trained brain:', error);
    return null;
  }
}

function usePretrained(state) {
  app.generation = state.generation;
  app.record = 0; // its record was on other tracks
  app.stagnation = 0;
  persist(state.brain, 0);
}

function persist(brain, fitness) {
  saveState({ brain, fitness, generation: app.generation, trackSeed: app.trackSeed });
}

// ---------------------------------------------------------------- runs
function startRun() {
  clearTimeout(app.timer);
  hideBanner();
  app.run?.dispose();
  // Demo shows a different track every run, so one hard track doesn't repeat; Train and Drive keep theirs.
  app.runSeed = app.mode === 'demo' ? randomSeed() : app.trackSeed;
  app.run = new Simulation({
    mode: app.mode,
    population: settings.population,
    mutation: currentMutation(),
    randomShare: settings.newcomers ? RANDOM_SHARE : 0,
    trackSeed: app.runSeed,
    brain: savedBrain(),
  });
  app.camY = app.run.leader.y - roadHeight() * 0.7;
  updateStats();
}

function endRun() {
  const { cleared } = app.run;

  if (app.mode !== 'train') {
    const reason = app.run.cars[0].deathReason;
    showBanner(cleared ? 'Track cleared! 🎉' : reason === 'stalled' ? 'Stuck behind traffic' : 'Crashed!');
    schedule(startRun, 1500);
    return;
  }

  const message = evolve(cleared);
  if (cleared) showBanner(message);
  else if (!settings.autoEvolve) showBanner(`${message}. Press “Next generation”.`);
  if (settings.autoEvolve) schedule(startRun, cleared ? 1800 : 300);
}

/** Saves the generation's best brain (only if it matches or beats the record) and moves on. */
function evolve(cleared) {
  const best = app.run.bestCar();
  const generation = app.generation;
  const track = trackName();
  app.generation += 1;

  const parent = chooseParent({ brain: savedBrain(), record: app.record, stagnation: app.stagnation }, best);
  app.record = parent.record;
  app.stagnation = parent.stagnation;
  persist(parent.brain, parent.record);

  if (cleared && settings.newTrackOnClear) {
    app.trackSeed = randomSeed();
    app.record = 0;
    app.stagnation = 0;
    persist(parent.brain, 0);
    return `Generation ${generation} cleared track ${track}! Next: a new track.`;
  }
  return cleared ? `Generation ${generation} cleared track ${track}!` : `Generation ${generation}: best ${metres(best.fitness)}`;
}

/** The mutation rate the next generation will use (grows while training is stuck, if adaptive). */
function currentMutation() {
  return settings.adaptive ? adaptiveMutation(settings.mutation, app.stagnation) : settings.mutation;
}

function nextGeneration() {
  if (app.mode === 'train' && !app.run.finished) evolve(false);
  startRun();
}

function schedule(fn, ms) {
  clearTimeout(app.timer);
  app.timer = setTimeout(fn, ms);
}

// ---------------------------------------------------------------- rendering
const dpr = () => window.devicePixelRatio || 1;
const roadHeight = () => roadCanvas.height / dpr();

function draw() {
  const { road, traffic, cars, leader } = app.run;
  const ratio = dpr();
  const height = roadHeight();

  roadCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  roadCtx.fillStyle = '#0b1220';
  roadCtx.fillRect(0, 0, ROAD_WIDTH, height);

  app.camY = lerp(app.camY, leader.y - height * 0.7, 0.18);
  const top = app.camY;
  const bottom = top + height;
  roadCtx.translate(0, -top);
  road.draw(roadCtx, top, bottom);

  const visible = (c) => c.y > top - c.height && c.y < bottom + c.height;
  for (const t of traffic) if (visible(t)) t.draw(roadCtx);
  for (const car of cars) {
    if (car !== leader && visible(car)) car.draw(roadCtx, { alpha: car.damaged ? 0.1 : 0.25 });
  }
  leader.draw(roadCtx, { drawSensor: true, highlight: !leader.damaged });

  netCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawNetwork(netCtx, leader.brain, netCanvas.width / ratio, netCanvas.height / ratio, {
    inputLabels: INPUT_LABELS,
    outputLabels: OUTPUT_LABELS,
  });
}

function resize() {
  const ratio = dpr();
  roadCanvas.width = Math.round(ROAD_WIDTH * ratio);
  roadCanvas.height = Math.round(roadCanvas.clientHeight * ratio);
  netCanvas.width = Math.round(netCanvas.clientWidth * ratio);
  netCanvas.height = Math.round(netCanvas.clientHeight * ratio);
}

// ---------------------------------------------------------------- UI
const shown = {};
function setText(id, value) {
  if (shown[id] === value) return;
  shown[id] = value;
  $(id).textContent = value;
}

function updateStats() {
  const run = app.run;
  setText('statGen', app.mode === 'train' ? String(app.generation) : '—');
  setText('statAlive', `${run.aliveCount()} / ${run.cars.length}`);
  setText('statDist', metres(run.leader.fitness));
  setText('statPassed', `${run.overtakenCount()} / ${run.traffic.length}`);
  setText('statRecord', metres(app.record));
  setText('statStuck', app.stagnation === 1 ? '1 gen' : `${app.stagnation} gens`);
  setText('statMutation', currentMutation().toFixed(2));
  setText('statTrack', trackName());
}

function showBanner(text) {
  const banner = $('banner');
  banner.textContent = text;
  banner.hidden = false;
}

function hideBanner() {
  $('banner').hidden = true;
}

function setMode(mode) {
  app.mode = mode;
  document.body.dataset.mode = mode;
  document.querySelectorAll('[data-mode-button]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.modeButton === mode));
  });
  $('hint').textContent = HINTS[mode];
  startRun();
}

function setPaused(paused) {
  app.paused = paused;
  $('pauseBtn').textContent = paused ? 'Resume' : 'Pause';
}

function bindUI() {
  document.querySelectorAll('[data-mode-button]').forEach((b) => {
    b.addEventListener('click', () => setMode(b.dataset.modeButton));
  });

  const population = $('population');
  population.value = settings.population;
  population.addEventListener('change', () => {
    settings.population = clamp(Math.round(Number(population.value) || 1), 1, 500);
    population.value = settings.population;
  });

  const mutation = $('mutation');
  mutation.value = settings.mutation;
  $('mutationValue').textContent = settings.mutation.toFixed(2);
  mutation.addEventListener('input', () => {
    settings.mutation = Number(mutation.value);
    $('mutationValue').textContent = settings.mutation.toFixed(2);
  });

  const speed = $('speed');
  speed.value = settings.speed;
  $('speedValue').textContent = `${settings.speed}×`;
  speed.addEventListener('input', () => {
    settings.speed = Number(speed.value);
    $('speedValue').textContent = `${settings.speed}×`;
  });

  const autoEvolve = $('autoEvolve');
  autoEvolve.checked = settings.autoEvolve;
  autoEvolve.addEventListener('change', () => {
    settings.autoEvolve = autoEvolve.checked;
    if (settings.autoEvolve && app.run.finished && app.mode === 'train') schedule(startRun, 300);
  });

  const adaptive = $('adaptive');
  adaptive.checked = settings.adaptive;
  adaptive.addEventListener('change', () => (settings.adaptive = adaptive.checked));

  const newcomers = $('newcomers');
  newcomers.checked = settings.newcomers;
  newcomers.addEventListener('change', () => (settings.newcomers = newcomers.checked));

  const newTrack = $('newTrackOnClear');
  newTrack.checked = settings.newTrackOnClear;
  newTrack.addEventListener('change', () => (settings.newTrackOnClear = newTrack.checked));

  $('nextBtn').addEventListener('click', nextGeneration);
  $('pauseBtn').addEventListener('click', () => setPaused(!app.paused));
  $('trackBtn').addEventListener('click', () => {
    app.trackSeed = randomSeed();
    app.record = 0;
    app.stagnation = 0;
    persist(savedBrain(), 0);
    startRun();
  });
  $('resetBtn').addEventListener('click', () => {
    if (!confirm('Forget the trained brain and start again from random networks?')) return;
    app.generation = 1;
    app.record = 0;
    app.stagnation = 0;
    persist(null, 0); // saved with no brain, so the next visit keeps random brains too
    startRun();
  });
  $('pretrainedBtn').addEventListener('click', async () => {
    if (savedBrain() && !confirm('Replace your trained brain with the pre-trained one?')) return;
    const pretrained = await fetchPretrained();
    if (!pretrained) {
      showBanner('Could not load the pre-trained brain');
      return;
    }
    usePretrained(pretrained);
    setMode('demo');
  });

  document.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement) return;
    if (e.code === 'KeyP') setPaused(!app.paused);
    if (e.code === 'KeyR') startRun();
  });

  window.addEventListener('resize', resize);
}

function loop() {
  const run = app.run;
  if (!app.paused && !run.finished) {
    const steps = app.mode === 'drive' ? 1 : settings.speed;
    for (let i = 0; i < steps; i++) {
      if (run.step()) {
        endRun();
        break;
      }
    }
  }
  draw();
  if (run.frame % 6 === 0 || run.finished) updateStats();
  requestAnimationFrame(loop);
}

async function start() {
  bindUI();
  resize();
  // First visit (or unreadable / outdated saved brain): show the pre-trained brain driving right away.
  let mode = 'train';
  if (needsPretrained(stored)) {
    const pretrained = await fetchPretrained();
    if (pretrained) {
      usePretrained(pretrained);
      mode = 'demo';
    }
  }
  setMode(mode);
  requestAnimationFrame(loop);
}

start();
