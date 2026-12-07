// The page: canvas rendering, camera, UI controls, timers and saving.
// The rules of the world live in simulation.js.
import { DEFAULT_ARCHITECTURE, brainFits, brainShape, drawGhosts, parseArchitecture, parseHiddenLayers } from './car.js';
import { Simulation } from './simulation.js';
import { adaptiveMutation, chooseParent, parentPool } from './evolution.js';
import { drawNetwork } from './visualizer.js';
import { CHART_COLORS, drawProgressChart, entryIndexAt } from './chart.js';
import { addEntry, generationStats } from './history.js';
import {
  brainFileName,
  loadState,
  needsPretrained,
  parseState,
  readBrainFile,
  saveState,
  serializeState,
} from './storage.js';
import { CROSSOVER, FITNESS, PARENTS, PX_PER_METRE, RANDOM_SHARE, ROAD, TRAFFIC } from './config.js';
import { clamp, lerp } from './utils.js';

/** s1 … sN for the rays, Δ1 … ΔN for how fast they close in (with motion), then v for speed. */
const inputLabels = ({ rays, motion }) => {
  const rayLabels = (prefix) => Array.from({ length: rays }, (_, i) => `${prefix}${i + 1}`);
  return [...rayLabels('s'), ...(motion ? rayLabels('Δ') : []), 'v'];
};
const OUTPUT_LABELS = ['↑', '←', '→', '↓'];
const PRETRAINED_URL = new URL('../brains/pretrained.json', import.meta.url); // relative: works under any subpath
const HINTS = {
  train: 'Each generation is bred from the best cars so far. The best car is saved automatically.',
  demo: 'The best brain so far drives alone (on a first visit: a pre-trained brain with 7 sensors). Nothing is learned here.',
  drive: 'Drive with the arrow keys or WASD (on a touch screen, the buttons on the road). The network shows what the AI would do in your place.',
};

// ---------------------------------------------------------------- state
const $ = (id) => document.getElementById(id);
const roadCanvas = $('roadCanvas');
const netCanvas = $('networkCanvas');
const roadCtx = roadCanvas.getContext('2d');
const netCtx = netCanvas.getContext('2d');
const chartCanvas = $('chartCanvas');
const chartCtx = chartCanvas.getContext('2d');

const settings = {
  population: 150,
  mutation: 0.15,
  adaptive: false,
  newcomers: true,
  parents: PARENTS,
  crossover: CROSSOVER,
  fitness: FITNESS, // set from the saved brain below, so its record keeps its meaning
  traffic: TRAFFIC, // likewise
  road: ROAD, // likewise
  speed: 1,
  autoEvolve: true,
  newTrackOnClear: true,
};

const stored = loadState();
if (stored) Object.assign(settings, { fitness: stored.fitnessMode, traffic: stored.traffic, road: stored.road });
const app = {
  mode: 'train',
  generation: stored?.generation ?? 1,
  trackSeed: stored?.trackSeed ?? randomSeed(), // the training track
  runSeed: null, // the track of the current run
  record: stored?.fitness ?? 0,
  architecture: stored?.architecture ?? parseArchitecture(DEFAULT_ARCHITECTURE), // the cars' sensors and network
  stagnation: 0, // generations in a row without a new record
  parents: null, // the next generation's parents (top K), in memory only; null = just the saved brain
  history: stored?.history ?? [], // one entry per training generation, for the chart
  chartHover: -1, // history index under the mouse
  run: null, // the current Simulation
  camY: 0,
  camX: 0, // follows the road sideways round the curves
  paused: false,
  timer: null,
};

function randomSeed() {
  return Math.floor(Math.random() * 1e9);
}

const metres = (px) => `${Math.round(px / PX_PER_METRE)} m`;
// Fitness in the unit of the current mode: metres, or points (metres minus penalties) for smooth driving.
const scoreUnit = () => (settings.fitness === 'smooth' ? 'pts' : 'm');
const score = (px) => `${Math.round(px / PX_PER_METRE)} ${scoreUnit()}`;
// Demo drives a random track every run; Train and Drive drive the training track, which already shows the next one
// once a generation has cleared (like the generation number and record do), not the one just finished.
const trackName = () => `#${String((app.mode === 'demo' ? app.runSeed ?? app.trackSeed : app.trackSeed) % 10000).padStart(4, '0')}`;

/** The stored brain, if it exists and fits the current network. */
function savedBrain() {
  const brain = loadState()?.brain;
  return brain && brainFits(brain, app.architecture) ? brain : null;
}

/** The brain shipped with the site, or null if it can't be loaded (the page then starts from random brains). */
async function fetchPretrained() {
  try {
    const response = await fetch(PRETRAINED_URL);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const state = parseState(await response.json());
    if (!state?.brain || !brainFits(state.brain, state.architecture)) throw new Error('not a valid brain file');
    return state;
  } catch (error) {
    console.warn('Could not load the pre-trained brain:', error);
    return null;
  }
}

/**
 * Takes over a brain from a file (pre-trained or imported), with the sensors and network it was made for.
 * Training continues on the current track.
 */
function useBrain(state) {
  // Its record was set on other tracks (or averaged over several), so it doesn't apply here: start from 0.
  const { brain, architecture, generation, history } = state;
  const saved = saveState({
    brain,
    architecture,
    fitness: 0,
    fitnessMode: settings.fitness,
    traffic: settings.traffic,
    road: settings.road,
    generation,
    trackSeed: app.trackSeed,
    history,
  });
  if (!saved) return false;
  Object.assign(app, { architecture, generation, history, record: 0, stagnation: 0, parents: null });
  showArchitecture();
  return true;
}

const STORAGE_ERROR = "Couldn't save the brain: this browser's storage is full or turned off";
const MAX_FILE_BYTES = 5_000_000; // a brain file is a few KB; this only guards against picking the wrong file

/** Downloads the saved brain in the same format `npm run train` writes. */
function exportBrain() {
  const saved = loadState();
  if (!saved?.brain) {
    showBanner('No trained brain to export yet');
    return;
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([serializeState(saved)], { type: 'application/json' }));
  link.download = brainFileName(saved);
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

async function importBrain(file) {
  if (file.size > MAX_FILE_BYTES) {
    showBanner('This file is too big to be a brain file.');
    return;
  }
  let text;
  try {
    text = await file.text();
  } catch {
    showBanner('Could not read this file.');
    return;
  }
  const { state, error } = readBrainFile(text);
  if (error) {
    showBanner(error);
    return;
  }
  if (!useBrain(state)) {
    showBanner(STORAGE_ERROR);
    return;
  }
  setMode('demo');
  showBanner(`Loaded ${file.name}`);
}

/** Saves the brain and progress; false if the browser refused. */
function persist(brain, fitness) {
  return saveState({
    brain,
    architecture: app.architecture,
    fitness,
    fitnessMode: settings.fitness,
    traffic: settings.traffic,
    road: settings.road,
    generation: app.generation,
    trackSeed: app.trackSeed,
    history: app.history,
  });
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
    parents: app.parents?.slice(0, settings.parents), // K may have been lowered since the pool was made
    crossover: settings.crossover,
    fitness: settings.fitness,
    traffic: settings.traffic,
    road: settings.road,
    architecture: app.architecture,
    trackSeed: app.runSeed,
    brain: savedBrain(),
  });
  app.camY = app.run.leader.y - roadHeight() * 0.7;
  app.camX = cameraX();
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
  const { average } = generationStats(app.run.cars.map((car) => car.fitness));
  app.history = addEntry(app.history, {
    generation,
    best: Math.round(best.fitness), // whole pixels (0.1 m) keep the saved history small
    average: Math.round(average),
    cleared,
    trackSeed: app.trackSeed,
  });
  drawChart();

  const parent = chooseParent(
    { brain: savedBrain(), record: app.record, stagnation: app.stagnation },
    { brain: best.brain, fitness: best.fitness, cleared },
  );
  app.record = parent.record;
  app.stagnation = parent.stagnation;
  persist(parent.brain, parent.record);
  const { cars } = app.run;
  app.parents = parentPool({
    elite: parent.brain,
    brains: cars.map((car) => car.brain),
    fitness: cars.map((car) => car.fitness),
    k: settings.parents,
  });

  if (cleared && settings.newTrackOnClear) {
    app.trackSeed = randomSeed();
    app.record = 0;
    app.stagnation = 0;
    app.parents = null;
    persist(parent.brain, 0);
    return `Generation ${generation} cleared track ${track}! Next: a new track.`;
  }
  return cleared ? `Generation ${generation} cleared track ${track}!` : `Generation ${generation}: best ${score(best.fitness)}`;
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
const roadViewWidth = () => roadCanvas.width / dpr();
// Keeps the road centred: on a curvy road, the stretch a little ahead of the leader, so the curves come into view.
const cameraX = () => app.run.road.centerAt(app.run.leader.y - roadHeight() * 0.25) - roadViewWidth() / 2;

function draw() {
  const { road, traffic, cars, leader } = app.run;
  const ratio = dpr();
  const height = roadHeight();

  roadCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  roadCtx.fillStyle = '#0b1220';
  roadCtx.fillRect(0, 0, roadViewWidth(), height);

  app.camY = lerp(app.camY, leader.y - height * 0.7, 0.18);
  app.camX = lerp(app.camX, cameraX(), 0.18);
  const top = app.camY;
  const bottom = top + height;
  roadCtx.translate(-app.camX, -top);
  road.draw(roadCtx, top, bottom);

  const visible = (c) => c.y > top - c.height && c.y < bottom + c.height;
  for (const t of traffic) if (visible(t)) t.draw(roadCtx);
  // Hundreds of faint cars behind the leader: two batched paths (crashed, still driving) instead of one per car.
  const ghosts = cars.filter((car) => car !== leader && visible(car));
  drawGhosts(roadCtx, ghosts.filter((car) => car.damaged), { alpha: 0.1 });
  drawGhosts(roadCtx, ghosts.filter((car) => !car.damaged), { alpha: 0.25 });
  leader.draw(roadCtx, { drawSensor: true, highlight: !leader.damaged });

  netCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawNetwork(netCtx, leader.brain, netCanvas.width / ratio, netCanvas.height / ratio, {
    inputLabels: inputLabels(app.run.architecture),
    outputLabels: OUTPUT_LABELS,
  });
}

const toMetres = (px) => px / PX_PER_METRE;

function showChartTitle() {
  $('chartTitle').textContent = settings.fitness === 'smooth' ? 'Score per generation (distance − penalties)' : 'Distance per generation';
}

function drawChart() {
  const ratio = dpr();
  chartCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawProgressChart(chartCtx, app.history, chartCanvas.width / ratio, chartCanvas.height / ratio, {
    toUnits: toMetres,
    unit: scoreUnit(),
    hover: app.chartHover,
  });
  const last = app.history.at(-1);
  chartCanvas.setAttribute(
    'aria-label',
    last
      ? `${$('chartTitle').textContent}, ${app.history.length} generations. Generation ${last.generation}: best car ${score(last.best)}, average ${score(last.average)}.`
      : `${$('chartTitle').textContent}: no generations yet.`,
  );
}

function showChartTip(event) {
  const width = chartCanvas.clientWidth;
  const index = entryIndexAt(app.history, event.offsetX, width);
  app.chartHover = index;
  drawChart();
  const tip = $('chartTip');
  if (index < 0) {
    tip.hidden = true;
    return;
  }
  const e = app.history[index];
  const track = `#${String(e.trackSeed % 10000).padStart(4, '0')}`;
  tip.innerHTML =
    `<b>Generation ${e.generation}</b><br>` +
    `<i style="background:${CHART_COLORS.best}"></i>Best car ${score(e.best)}<br>` +
    `<i style="background:${CHART_COLORS.average}"></i>Average ${score(e.average)}<br>` +
    (e.cleared ? `<i style="background:${CHART_COLORS.cleared}"></i>Cleared track ${track}` : `Track ${track}`);
  tip.hidden = false;
  const x = event.offsetX;
  tip.style.left = x + 12 + tip.offsetWidth <= width ? `${x + 12}px` : `${Math.max(0, x - 12 - tip.offsetWidth)}px`;
}

function hideChartTip() {
  app.chartHover = -1;
  $('chartTip').hidden = true;
  drawChart();
}

function resize() {
  const ratio = dpr();
  roadCanvas.width = Math.round(roadCanvas.clientWidth * ratio);
  roadCanvas.height = Math.round(roadCanvas.clientHeight * ratio);
  netCanvas.width = Math.round(netCanvas.clientWidth * ratio);
  netCanvas.height = Math.round(netCanvas.clientHeight * ratio);
  chartCanvas.width = Math.round(chartCanvas.clientWidth * ratio);
  chartCanvas.height = Math.round(chartCanvas.clientHeight * ratio);
  drawChart();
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
  setText('statDist', metres(run.leader.progress));
  setText('statPassed', `${run.overtakenCount()} / ${run.traffic.length}`);
  setText('statRecord', score(app.record));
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
  resize(); // the chart is only visible in Train, so its size is known only now
  startRun();
}

function setPaused(paused) {
  app.paused = paused;
  $('pauseBtn').textContent = paused ? 'Resume' : 'Pause';
}

// ---------------------------------------------------------------- sensors and network
const archInputs = () => ({ rays: $('archRays'), length: $('archLength'), spread: $('archSpread'), hidden: $('archHidden') });
const motionBox = () => $('archMotion');

/** Fills the "Sensors and network" form and the network caption from the current architecture. */
function showArchitecture() {
  const a = app.architecture;
  const f = archInputs();
  f.rays.value = a.rays;
  f.length.value = a.rayLength;
  f.spread.value = a.raySpread;
  f.hidden.value = a.hidden.join(', ');
  motionBox().checked = Boolean(a.motion);
  $('rayCount').textContent = a.rays;
  $('motionCaption').hidden = !a.motion;
  checkArchitectureForm();
}

/** The architecture typed in the form, or null; shows the resulting network, or what is wrong. */
function checkArchitectureForm() {
  const f = archInputs();
  const hidden = parseHiddenLayers(f.hidden.value);
  const typed = {
    rays: Number(f.rays.value),
    rayLength: Number(f.length.value),
    raySpread: Number(f.spread.value),
    hidden: hidden ?? [],
    motion: motionBox().checked,
  };
  const architecture = hidden && parseArchitecture(typed);
  const fieldOk = {
    rays: parseArchitecture({ ...DEFAULT_ARCHITECTURE, rays: typed.rays }) !== null,
    length: parseArchitecture({ ...DEFAULT_ARCHITECTURE, rayLength: typed.rayLength }) !== null,
    spread: parseArchitecture({ ...DEFAULT_ARCHITECTURE, raySpread: typed.raySpread }) !== null,
    hidden: hidden !== null,
  };
  for (const [name, ok] of Object.entries(fieldOk)) f[name].setAttribute('aria-invalid', String(!ok));
  const note = $('archShape');
  note.classList.toggle('error', !architecture);
  note.textContent = architecture
    ? `Network: ${brainShape(architecture).join(' → ')}`
    : 'Check the values in red: rays 3–15, ray length 60–400, spread 10–270, 1–3 hidden layers of 1–16.';
  $('archApply').disabled = !architecture || sameArchitecture(architecture, app.architecture);
  return architecture;
}

const sameArchitecture = (a, b) => JSON.stringify(a) === JSON.stringify(b);

function bindArchitectureForm() {
  showArchitecture();
  for (const input of [...Object.values(archInputs()), motionBox()]) input.addEventListener('input', checkArchitectureForm);
  $('archDefault').addEventListener('click', () => {
    const f = archInputs();
    const d = DEFAULT_ARCHITECTURE;
    f.rays.value = d.rays;
    f.length.value = d.rayLength;
    f.spread.value = d.raySpread;
    f.hidden.value = d.hidden.join(', ');
    motionBox().checked = false;
    checkArchitectureForm();
  });
  $('archForm').addEventListener('submit', (event) => {
    event.preventDefault();
    const architecture = checkArchitectureForm();
    if (!architecture || sameArchitecture(architecture, app.architecture)) return;
    // A brain only fits the network it was made for, so a new network starts again from random brains.
    if (savedBrain() && !confirm("Your trained brain can't drive with a different network. Start again from random brains?")) return;
    Object.assign(app, { architecture, generation: 1, record: 0, stagnation: 0, parents: null, history: [] });
    persist(null, 0); // no brain = random networks, also on the next visit
    showArchitecture();
    drawChart();
    startRun();
  });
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

  const parents = $('parents');
  const crossover = $('crossover');
  const showParents = () => {
    parents.value = settings.parents;
    crossover.disabled = settings.parents === 1; // crossover needs two parents
  };
  showParents();
  parents.addEventListener('change', () => {
    settings.parents = clamp(Math.round(Number(parents.value) || 1), 1, 20);
    showParents();
  });
  crossover.checked = settings.crossover;
  crossover.addEventListener('change', () => (settings.crossover = crossover.checked));

  const smooth = $('smooth');
  smooth.checked = settings.fitness === 'smooth';
  showChartTitle();
  smooth.addEventListener('change', () => {
    // Scores from the other fitness don't compare: start the record and the chart again, and rerun this generation.
    settings.fitness = smooth.checked ? 'smooth' : 'distance';
    app.record = 0;
    app.stagnation = 0;
    app.parents = null;
    app.history = [];
    persist(savedBrain(), 0);
    showChartTitle();
    drawChart();
    startRun();
  });

  const traffic = $('traffic');
  traffic.value = settings.traffic;
  traffic.addEventListener('change', () => {
    // A record set in other traffic doesn't apply: start it again (the chart carries on) and rerun.
    settings.traffic = traffic.value;
    app.record = 0;
    app.stagnation = 0;
    app.parents = null;
    persist(savedBrain(), 0);
    traffic.blur(); // so the arrow keys drive the car instead of changing the traffic
    startRun();
  });

  const road = $('road');
  road.value = settings.road;
  road.addEventListener('change', () => {
    // Likewise, a record set on the other road doesn't apply.
    settings.road = road.value;
    app.record = 0;
    app.stagnation = 0;
    app.parents = null;
    persist(savedBrain(), 0);
    road.blur();
    startRun();
  });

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
    app.parents = null;
    app.history = [];
    persist(savedBrain(), 0);
    drawChart();
    startRun();
  });
  bindArchitectureForm();

  $('resetBtn').addEventListener('click', () => {
    if (!confirm('Forget the trained brain and start again from random brains, with the default sensors and network?')) return;
    // The default network, not the current one: it gets going from random brains more often than the demo brain's.
    app.architecture = parseArchitecture(DEFAULT_ARCHITECTURE);
    showArchitecture();
    app.generation = 1;
    app.record = 0;
    app.stagnation = 0;
    app.parents = null;
    app.history = [];
    persist(null, 0); // saved with no brain, so the next visit keeps random brains too
    drawChart();
    startRun();
  });
  $('pretrainedBtn').addEventListener('click', async () => {
    if (savedBrain() && !confirm('Replace your trained brain with the pre-trained one?')) return;
    const pretrained = await fetchPretrained();
    if (!pretrained) {
      showBanner('Could not load the pre-trained brain');
      return;
    }
    if (!useBrain(pretrained)) {
      showBanner(STORAGE_ERROR);
      return;
    }
    setMode('demo');
  });
  $('exportBtn').addEventListener('click', exportBrain);
  $('importBtn').addEventListener('click', () => {
    if (savedBrain() && !confirm('Replace your trained brain with the one from a file?')) return;
    $('importFile').click();
  });
  $('importFile').addEventListener('change', (event) => {
    const [file] = event.target.files;
    event.target.value = ''; // so the same file can be chosen again
    if (file) importBrain(file);
  });

  document.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement) return;
    if (e.code === 'KeyP') setPaused(!app.paused);
    if (e.code === 'KeyR') startRun();
  });

  chartCanvas.addEventListener('mousemove', showChartTip);
  chartCanvas.addEventListener('mouseleave', hideChartTip);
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
    // If it can't be saved (storage off), start from random brains rather than show one that isn't there.
    if (pretrained && useBrain(pretrained)) mode = 'demo';
  }
  setMode(mode);
  requestAnimationFrame(loop);
}

start();
