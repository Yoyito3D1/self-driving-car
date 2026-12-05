// Rules from CLAUDE.md, enforced by tests.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const CORE = ['simulation', 'evolution', 'trainer', 'benchmark', 'config', 'car', 'sensor', 'network', 'road', 'traffic', 'utils', 'history'];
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

test('URLs are relative, so the site works under the /self-driving-car/ subpath', () => {
  const files = ['index.html', ...CORE.map((n) => `src/${n}.js`), 'src/main.js', 'src/storage.js', 'src/visualizer.js'];
  for (const name of files) {
    const code = readFileSync(new URL(`../${name}`, import.meta.url), 'utf8');
    const absolute = code.match(/(?:fetch\(\s*|new URL\(\s*|(?:src|href)=)['"`]\/(?!\/)/);
    assert.equal(absolute, null, `${name} uses an absolute path: ${absolute?.[0]}`);
  }
});
