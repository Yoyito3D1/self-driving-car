const KEY_MAP = {
  ArrowUp: 'forward',
  KeyW: 'forward',
  ArrowLeft: 'left',
  KeyA: 'left',
  ArrowRight: 'right',
  KeyD: 'right',
  ArrowDown: 'reverse',
  KeyS: 'reverse',
};

// Fingers currently on each on-screen button (button → set of pointer ids). Kept outside any one
// Controls, because a run can restart while a thumb is still down: the next car must see it held.
const fingersOn = new WeakMap();
const fingers = (button) => {
  if (!fingersOn.has(button)) fingersOn.set(button, new Set());
  return fingersOn.get(button);
};

/**
 * Four on/off controls.
 *  - 'keys'  : driven by a person: keyboard (arrows or WASD) or the on-screen touch buttons
 *  - 'dummy' : always drives forward (traffic)
 *  - 'ai'    : set every frame by the car's neural network
 *
 * `keys` and `buttons` default to the page (document and its [data-control] buttons); tests pass stand-ins.
 */
export class Controls {
  #abort = null;

  constructor(type, options = {}) {
    this.forward = type === 'dummy';
    this.left = false;
    this.right = false;
    this.reverse = false;
    if (type === 'keys') {
      const keys = options.keys ?? globalThis.document;
      this.#listen(keys, [...(options.buttons ?? keys.querySelectorAll('[data-control]'))]);
    }
  }

  #listen(keys, buttons) {
    this.#abort = new AbortController();
    const { signal } = this.#abort;
    const setKey = (value) => (event) => {
      const control = KEY_MAP[event.code];
      if (!control) return;
      event.preventDefault();
      this[control] = value;
    };
    keys.addEventListener('keydown', setKey(true), { signal });
    keys.addEventListener('keyup', setKey(false), { signal });

    // Each finger is its own pointer, so several buttons can be held at once (accelerate + steer).
    // On touch, a finger stays with the button it pressed until it lifts (implicit pointer capture);
    // pointerleave only matters for a mouse moving off the button.
    const update = (button) => {
      const held = fingers(button).size > 0;
      this[button.dataset.control] = held;
      button.classList?.toggle('pressed', held);
    };
    for (const button of buttons) {
      update(button); // a button still held from the previous run keeps working
      button.addEventListener('pointerdown', (event) => {
        event.preventDefault(); // no text selection or double-tap zoom
        fingers(button).add(event.pointerId);
        update(button);
      }, { signal });
      for (const type of ['pointerup', 'pointercancel', 'pointerleave']) {
        button.addEventListener(type, (event) => {
          fingers(button).delete(event.pointerId);
          update(button);
        }, { signal });
      }
      button.addEventListener('contextmenu', (event) => event.preventDefault(), { signal }); // long press
    }

    // Switching apps or tabs can swallow the "released" events: let go of everything.
    keys.addEventListener('visibilitychange', () => {
      if (keys.visibilityState !== 'hidden') return;
      this.forward = this.left = this.right = this.reverse = false;
      for (const button of buttons) {
        fingers(button).clear();
        update(button);
      }
    }, { signal });
  }

  dispose() {
    this.#abort?.abort();
  }
}
