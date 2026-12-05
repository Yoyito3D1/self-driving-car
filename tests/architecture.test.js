// Rules from CLAUDE.md, enforced by tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const CORE = ['simulation', 'evolution', 'trainer', 'benchmark', 'config', 'car', 'sensor', 'network', 'road', 'traffic', 'utils'];
const BROWSER_ONLY = /\b(document|window|localStorage|sessionStorage|requestAnimationFrame|navigator)\b/;

const stripComments = (code) => code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');

for (const name of CORE) {
  test(`core module src/${name}.js does not use browser globals`, () => {
    const code = stripComments(readFileSync(new URL(`../src/${name}.js`, import.meta.url), 'utf8'));
    const match = code.match(BROWSER_ONLY);
    assert.equal(match, null, `src/${name}.js uses "${match?.[0]}"; keep it in main.js, storage.js or controls.js`);
  });
}

test('package.json has no runtime dependencies', () => {
  const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.deepEqual(Object.keys(pkg.dependencies ?? {}), []);
});
