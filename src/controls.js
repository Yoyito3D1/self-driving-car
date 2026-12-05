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

/**
 * Four on/off controls.
 *  - 'keys'  : driven by the keyboard (arrows or WASD)
 *  - 'dummy' : always drives forward (traffic)
 *  - 'ai'    : set every frame by the car's neural network
 */
export class Controls {
  #abort = null;

  constructor(type) {
    this.forward = type === 'dummy';
    this.left = false;
    this.right = false;
    this.reverse = false;
    if (type === 'keys') this.#listen();
  }

  #listen() {
    this.#abort = new AbortController();
    const { signal } = this.#abort;
    const set = (value) => (event) => {
      const control = KEY_MAP[event.code];
      if (!control) return;
      event.preventDefault();
      this[control] = value;
    };
    document.addEventListener('keydown', set(true), { signal });
    document.addEventListener('keyup', set(false), { signal });
  }

  dispose() {
    this.#abort?.abort();
  }
}
