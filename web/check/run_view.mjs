// The view's own check (the parity gate is run_browser.mjs): open the page in headless Chrome, watch one episode, and fail
// unless the episode's outcome equals Python's for that seed and the canvas shows more than a blank background and a cube.
// Usage: node check/run_view.mjs [FIXTURES] [--seed 20000] [--screenshot FILE]   (CHROME=/path to override)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { startServer } from './serve.mjs';
import { latestFixtureFolder } from './folder.mjs';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
const opt = (name) => { const i = args.indexOf(name); if (i < 0) return null; const [, v] = args.splice(i, 2); return v; };
const seed = Number(opt('--seed') ?? 20000);
const shot = opt('--screenshot');
const fixtures = path.resolve(args[0] ?? latestFixtureFolder(path.join(repo, 'runs')));
const chrome = process.env.CHROME ?? '/usr/bin/google-chrome';

const python = JSON.parse(fs.readFileSync(path.join(fixtures, 'python_policy.json'), 'utf8')).episodes.find((e) => e.seed === seed);
if (!python) { console.error(`FAIL: python_policy.json has no seed ${seed}`); process.exit(1); }
const { server, port } = await startServer(fixtures);
const browser = await puppeteer.launch({ executablePath: chrome, headless: true, protocolTimeout: 300_000,
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
let failure = null;
try {
  const page = await browser.newPage();
  const problems = [];
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error: ${m.text()}`); });
  page.on('response', (r) => { if (r.status() >= 400) problems.push(`${r.status()} for ${r.url()}`); });
  await page.goto(`http://127.0.0.1:${port}/page/index.html`, { waitUntil: 'load' });
  await page.waitForFunction('window.rllReady === true', { timeout: 60_000 });
  const result = await page.evaluate((s) => window.rllWatch(s, { pace: false }), seed);
  const stats = await page.evaluate(() => window.rllCanvasStats());
  if (shot) await (await page.$('#view')).screenshot({ path: shot });
  if (problems.length) throw new Error(problems.join('; '));
  if (result.success !== python.success || result.steps !== python.steps) {
    throw new Error(`seed ${seed}: browser success ${result.success} steps ${result.steps}, python success ${python.success} steps ${python.steps}`);
  }
  if (stats.colours < 8 || stats.cubePixels < 30) throw new Error(`canvas looks empty: ${JSON.stringify(stats)}`);
  console.log(`view ok: seed ${seed} success ${result.success} steps ${result.steps}; canvas colours ${stats.colours}, cube pixels ${stats.cubePixels}`);
} catch (e) {
  failure = e;
} finally {
  await browser.close();
  server.close();
}
if (failure) { console.error(`FAIL: ${failure.message}`); process.exit(1); }
