import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Controls } from '../src/controls.js';

// Stand-ins for the browser: EventTarget is built into Node.
const keyEvent = (type, code) => Object.assign(new Event(type, { cancelable: true }), { code });
const pointer = (type, pointerId = 1) => Object.assign(new Event(type, { cancelable: true }), { pointerId });
function touchButton(control) {
  const button = new EventTarget();
  button.dataset = { control };
  const classes = new Set();
  button.classList = {
    toggle: (name, on) => (on ? classes.add(name) : classes.delete(name)),
    contains: (name) => classes.has(name),
  };
  return button;
}

test('keyboard controls follow the arrow keys and WASD', () => {
  const keys = new EventTarget();
  const controls = new Controls('keys', { keys, buttons: [] });
  const down = keyEvent('keydown', 'ArrowUp');
  keys.dispatchEvent(down);
  keys.dispatchEvent(keyEvent('keydown', 'KeyA'));
  assert.equal(controls.forward, true);
  assert.equal(controls.left, true);
  assert.equal(down.defaultPrevented, true, 'arrow keys do not scroll the page');
  keys.dispatchEvent(keyEvent('keyup', 'ArrowUp'));
  assert.equal(controls.forward, false);
  controls.dispose();
});

test('touch buttons can be held together, like two fingers', () => {
  const up = touchButton('forward');
  const left = touchButton('left');
  const controls = new Controls('keys', { keys: new EventTarget(), buttons: [up, left] });
  const press = pointer('pointerdown', 1);
  up.dispatchEvent(press);
  left.dispatchEvent(pointer('pointerdown', 2));
  assert.equal(controls.forward, true);
  assert.equal(controls.left, true);
  assert.equal(up.classList.contains('pressed'), true, 'a held button lights up');
  assert.equal(press.defaultPrevented, true, 'no text selection or double-tap zoom');
  left.dispatchEvent(pointer('pointerup', 2));
  assert.equal(controls.left, false);
  assert.equal(controls.forward, true, 'lifting one finger keeps the other control held');
  up.dispatchEvent(pointer('pointercancel', 1));
  assert.equal(controls.forward, false);
  assert.equal(up.classList.contains('pressed'), false);
  controls.dispose();
});

test('two fingers on one button: it stays held until both lift', () => {
  const up = touchButton('forward');
  const controls = new Controls('keys', { keys: new EventTarget(), buttons: [up] });
  up.dispatchEvent(pointer('pointerdown', 1));
  up.dispatchEvent(pointer('pointerdown', 2));
  up.dispatchEvent(pointer('pointerup', 1));
  assert.equal(controls.forward, true);
  up.dispatchEvent(pointer('pointerup', 2));
  assert.equal(controls.forward, false);
  controls.dispose();
});

test('a button still held when the next car starts keeps driving it', () => {
  const up = touchButton('forward');
  const keys = new EventTarget();
  const first = new Controls('keys', { keys, buttons: [up] });
  up.dispatchEvent(pointer('pointerdown', 1));
  first.dispose(); // the run ends and restarts while the thumb is still down
  const next = new Controls('keys', { keys, buttons: [up] });
  assert.equal(next.forward, true);
  up.dispatchEvent(pointer('pointerup', 1));
  assert.equal(next.forward, false);
  next.dispose();
});

test('with a mouse, moving off a button releases it', () => {
  const right = touchButton('right');
  const controls = new Controls('keys', { keys: new EventTarget(), buttons: [right] });
  right.dispatchEvent(pointer('pointerdown'));
  right.dispatchEvent(pointer('pointerleave'));
  assert.equal(controls.right, false);
  controls.dispose();
});

test('long press does not open the context menu', () => {
  const up = touchButton('forward');
  const controls = new Controls('keys', { keys: new EventTarget(), buttons: [up] });
  const menu = pointer('contextmenu');
  up.dispatchEvent(menu);
  assert.equal(menu.defaultPrevented, true);
  controls.dispose();
});

test('hiding the page releases everything, so nothing stays held after switching apps', () => {
  const keys = new EventTarget();
  const up = touchButton('forward');
  const controls = new Controls('keys', { keys, buttons: [up] });
  keys.dispatchEvent(keyEvent('keydown', 'ArrowLeft'));
  up.dispatchEvent(pointer('pointerdown'));
  keys.visibilityState = 'hidden';
  keys.dispatchEvent(new Event('visibilitychange'));
  assert.equal(controls.left, false);
  assert.equal(controls.forward, false);
  assert.equal(up.classList.contains('pressed'), false);
  assert.equal(new Controls('keys', { keys, buttons: [up] }).forward, false, 'and the next car starts released');
  controls.dispose();
});

test('dispose stops listening to keys and buttons', () => {
  const keys = new EventTarget();
  const up = touchButton('forward');
  const controls = new Controls('keys', { keys, buttons: [up] });
  controls.dispose();
  keys.dispatchEvent(keyEvent('keydown', 'ArrowUp'));
  assert.equal(controls.forward, false);
});

test('AI and traffic controls ignore the keyboard', () => {
  assert.equal(new Controls('dummy').forward, true);
  assert.equal(new Controls('ai').forward, false);
});

test('every on-screen button in the page drives a real control', () => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  const controls = [...html.matchAll(/data-control="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(controls.sort(), ['forward', 'left', 'reverse', 'right']);
});
