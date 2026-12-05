import { Road } from './road.js';
import { Car, BRAIN_SHAPE, SENSOR_RAYS } from './car.js';
import { NeuralNetwork } from './network.js';
import { drawNetwork } from './visualizer.js';
import { generateTrafficLayout } from './traffic.js';
import { loadState, saveState, clearState } from './storage.js';
import { clamp, lerp } from './utils.js';

// ---------------------------------------------------------------- tunables
const ROAD_WIDTH = 240;
const LANES = 3;
const CAR_W = 30;
const CAR_H = 50;
const START_Y = 100;
const AI_SPEED = 3.5;
const TRAFFIC_SPEED = 2;
const TRAFFIC_ROWS = 40;
const STALL_FRAMES = 300; // a car must gain STALL_GAIN px on the traffic within this many frames...
const STALL_GAIN = 60; // ...or it is taken out (stops parked, tailgating and crawling cars)
const MAX_FRAMES = 20000; // safety net: no run lasts longer than this
const BEHIND_LIMIT = 500; // px behind the leader before a car is dropped (training only)
const CLEAR_MARGIN = 200; // px ahead of the last traffic car to clear the track
const PX_PER_METRE = 10;
const TRAFFIC_COLORS = ['#a78bfa', '#f472b6', '#fb923c', '#4ade80', '#facc15'];
const INPUT_LABELS = [...Array.from({ length: SENSOR_RAYS }, (_, i) => `s${i + 1}`), 'v'];
const OUTPUT_LABELS = ['↑', '←', '→', '↓'];
const HINTS = {
  train: 'Each generation drives mutated copies of the best brain so far. The best car is saved automatically.',
  demo: 'The saved best brain drives alone. Nothing is learned in this mode.',
  drive: 'Drive with the arrow keys or WASD. The network shows what the AI would do in your place.',
};

// ---------------------------------------------------------------- setup
const $ = (id) => document.getElementById(id);
const roadCanvas = $('roadCanvas');
const netCanvas = $('networkCanvas');
const roadCtx = roadCanvas.getContext('2d');
const netCtx = netCanvas.getContext('2d');
const road = new Road(ROAD_WIDTH / 2, ROAD_WIDTH * 0.9, LANES);

const settings = { population: 150, mutation: 0.15, speed: 1, autoEvolve: true, newTrackOnClear: true };

const stored = loadState();
const sim = {
  mode: 'train',
  generation: stored?.generation ?? 1,
  trackSeed: stored?.trackSeed ?? randomSeed(),
  record: stored?.fitness ?? 0,
  cars: [],
  traffic: [],
  lastTraffic: null,
  leader: null,
  frame: 0,
  trafficTravel: 0,
  camY: 0,
  finished: false,
  paused: false,
  timer: null,
};

function randomSeed() {
  return Math.floor(Math.random() * 1e9);
}

const metres = (px) => `${Math.round(px / PX_PER_METRE)} m`;
const trackName = () => `#${String(sim.trackSeed % 10000).padStart(4, '0')}`;

/** The stored brain, if it exists and matches the current network shape. */
function savedBrain() {
  const brain = loadState()?.brain;
  if (!brain) return null;
  const shape = NeuralNetwork.shape(brain);
  const matches = shape.length === BRAIN_SHAPE.length && shape.every((n, i) => n === BRAIN_SHAPE[i]);
  return matches ? brain : null;
}

function persist(brain, fitness) {
  saveState({ brain, fitness, generation: sim.generation, trackSeed: sim.trackSeed });
}

// ---------------------------------------------------------------- runs
function startRun() {
  clearTimeout(sim.timer);
  hideBanner();
  sim.cars.forEach((car) => car.dispose());

  const layout = generateTrafficLayout({ seed: sim.trackSeed, laneCount: LANES, rows: TRAFFIC_ROWS });
  sim.traffic = layout.map(
    ({ lane, y }, i) =>
      new Car(road.getLaneCenter(lane), y, CAR_W, CAR_H, {
        type: 'dummy',
        maxSpeed: TRAFFIC_SPEED,
        color: TRAFFIC_COLORS[i % TRAFFIC_COLORS.length],
      }),
  );
  sim.lastTraffic = sim.traffic.reduce((a, b) => (b.y < a.y ? b : a));

  const brain = savedBrain();
  const x = road.getLaneCenter(Math.floor(LANES / 2));
  const make = (type, b, color) => new Car(x, START_Y, CAR_W, CAR_H, { type, maxSpeed: AI_SPEED, brain: b, color });

  if (sim.mode === 'drive') {
    sim.cars = [make('keys', brain && NeuralNetwork.clone(brain), '#f472b6')];
  } else if (sim.mode === 'demo') {
    sim.cars = [make('ai', brain && NeuralNetwork.clone(brain), '#22d3ee')];
  } else {
    sim.cars = Array.from({ length: settings.population }, (_, i) => {
      if (!brain) return make('ai');
      const copy = NeuralNetwork.clone(brain);
      // Car 0 keeps the best brain unchanged (elitism), so a generation can never do worse.
      if (i > 0) NeuralNetwork.mutate(copy, settings.mutation);
      return make('ai', copy);
    });
    sim.cars[0].isElite = Boolean(brain);
  }

  for (const car of sim.cars) {
    car.bestGain = 0;
    car.stall = 0;
  }
  sim.frame = 0;
  sim.trafficTravel = 0;
  sim.finished = false;
  sim.leader = sim.cars[0];
  sim.camY = sim.leader.y - roadHeight() * 0.7;
  updateStats();
}

function step() {
  sim.frame++;
  for (const t of sim.traffic) t.update(road.borders, []);
  sim.trafficTravel = sim.lastTraffic.startY - sim.lastTraffic.y;

  for (const car of sim.cars) car.update(road.borders, sim.traffic);
  sim.leader = pickLeader();

  if (sim.mode !== 'drive') dropStalledCars();
  if (sim.mode === 'train') dropStragglers();

  const cleared = sim.cars.some((c) => !c.damaged && c.y < sim.lastTraffic.y - CLEAR_MARGIN);
  if (cleared || sim.frame >= MAX_FRAMES || sim.cars.every((c) => c.damaged)) endRun(cleared);
}

/** Front-most living car, or the furthest car if all of them are out. */
function pickLeader() {
  let leader = null;
  for (const car of sim.cars) {
    if (!car.damaged && (!leader || car.y < leader.y)) leader = car;
  }
  return leader ?? bestCar();
}

function bestCar() {
  return sim.cars.reduce((a, b) => (b.fitness > a.fitness ? b : a));
}

/** A car that stops gaining ground on the traffic (parked, tailgating, crawling, reversing) is taken out. */
function dropStalledCars() {
  for (const car of sim.cars) {
    if (car.damaged) continue;
    const gain = car.progress - sim.trafficTravel;
    if (gain >= car.bestGain + STALL_GAIN) {
      car.bestGain = gain;
      car.stall = 0;
    } else if (++car.stall > STALL_FRAMES) {
      car.kill('stalled');
    }
  }
}

/** Cars far behind the leader can't win this generation; dropping them keeps runs short. */
function dropStragglers() {
  const leader = sim.leader;
  if (leader.damaged) return;
  for (const car of sim.cars) {
    if (!car.damaged && !car.isElite && car.y - leader.y > BEHIND_LIMIT) car.kill('behind');
  }
}

function endRun(cleared) {
  sim.finished = true;

  if (sim.mode !== 'train') {
    const reason = sim.cars[0].deathReason;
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
  const best = bestCar();
  const generation = sim.generation;
  const track = trackName();
  sim.generation += 1;

  if (!savedBrain() || best.fitness >= sim.record) {
    sim.record = best.fitness;
    persist(best.brain, sim.record);
  } else {
    persist(savedBrain(), sim.record);
  }

  if (cleared && settings.newTrackOnClear) {
    sim.trackSeed = randomSeed();
    sim.record = 0;
    persist(savedBrain(), 0);
    return `Generation ${generation} cleared track ${track}! Next: a new track.`;
  }
  return cleared ? `Generation ${generation} cleared track ${track}!` : `Generation ${generation}: best ${metres(best.fitness)}`;
}

function nextGeneration() {
  if (sim.mode === 'train' && !sim.finished) {
    sim.finished = true;
    evolve(false);
  }
  startRun();
}

function schedule(fn, ms) {
  clearTimeout(sim.timer);
  sim.timer = setTimeout(fn, ms);
}

// ---------------------------------------------------------------- rendering
const dpr = () => window.devicePixelRatio || 1;
const roadHeight = () => roadCanvas.height / dpr();

function draw() {
  const ratio = dpr();
  const height = roadHeight();

  roadCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  roadCtx.fillStyle = '#0b1220';
  roadCtx.fillRect(0, 0, ROAD_WIDTH, height);

  sim.camY = lerp(sim.camY, sim.leader.y - height * 0.7, 0.18);
  const top = sim.camY;
  const bottom = top + height;
  roadCtx.translate(0, -top);
  road.draw(roadCtx, top, bottom);

  const visible = (c) => c.y > top - c.height && c.y < bottom + c.height;
  for (const t of sim.traffic) if (visible(t)) t.draw(roadCtx);
  for (const car of sim.cars) {
    if (car !== sim.leader && visible(car)) car.draw(roadCtx, { alpha: car.damaged ? 0.1 : 0.25 });
  }
  sim.leader.draw(roadCtx, { drawSensor: true, highlight: !sim.leader.damaged });

  netCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawNetwork(netCtx, sim.leader.brain, netCanvas.width / ratio, netCanvas.height / ratio, {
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
  const leader = sim.leader;
  const alive = sim.cars.filter((c) => !c.damaged).length;
  const passed = sim.traffic.filter((t) => t.y > leader.y + CAR_H).length;
  setText('statGen', sim.mode === 'train' ? String(sim.generation) : '—');
  setText('statAlive', `${alive} / ${sim.cars.length}`);
  setText('statDist', metres(leader.fitness));
  setText('statPassed', `${passed} / ${sim.traffic.length}`);
  setText('statRecord', metres(sim.record));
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
  sim.mode = mode;
  document.body.dataset.mode = mode;
  document.querySelectorAll('[data-mode-button]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.modeButton === mode));
  });
  $('hint').textContent = HINTS[mode];
  startRun();
}

function setPaused(paused) {
  sim.paused = paused;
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
    if (settings.autoEvolve && sim.finished && sim.mode === 'train') schedule(startRun, 300);
  });

  const newTrack = $('newTrackOnClear');
  newTrack.checked = settings.newTrackOnClear;
  newTrack.addEventListener('change', () => (settings.newTrackOnClear = newTrack.checked));

  $('nextBtn').addEventListener('click', nextGeneration);
  $('pauseBtn').addEventListener('click', () => setPaused(!sim.paused));
  $('trackBtn').addEventListener('click', () => {
    sim.trackSeed = randomSeed();
    sim.record = 0;
    persist(savedBrain(), 0);
    startRun();
  });
  $('resetBtn').addEventListener('click', () => {
    if (!confirm('Forget the trained brain and start again from random networks?')) return;
    clearState();
    sim.generation = 1;
    sim.record = 0;
    startRun();
  });

  document.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement) return;
    if (e.code === 'KeyP') setPaused(!sim.paused);
    if (e.code === 'KeyR') startRun();
  });

  window.addEventListener('resize', resize);
}

function loop() {
  if (!sim.paused) {
    const steps = sim.mode === 'drive' ? 1 : settings.speed;
    for (let i = 0; i < steps && !sim.finished; i++) step();
  }
  draw();
  if (sim.frame % 6 === 0 || sim.finished) updateStats();
  requestAnimationFrame(loop);
}

bindUI();
resize();
if (!stored) persist(null, 0);
setMode('train');
requestAnimationFrame(loop);
