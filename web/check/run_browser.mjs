// The gate's driver: serve the page locally, open it in headless Chrome, run the suite there, and write the results the page
// returned into a new runs/ folder. The verdict is `python -m rll.browser_parity compare FIXTURES RESULT`, a separate program.
// Usage: node check/run_browser.mjs [FIXTURES] [--fault stale-command|flip-flag] [--onnx FILE] [--runs DIR]   (CHROME=/path to override)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { startServer } from './serve.mjs';
import { newRunFolder, latestFixtureFolder } from './folder.mjs';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
const opt = (name) => { const i = args.indexOf(name); if (i < 0) return null; const [, v] = args.splice(i, 2); return v; };
const fault = opt('--fault');
const onnxOverride = opt('--onnx');
const runsDir = path.resolve(opt('--runs') ?? path.join(repo, 'runs'));
const fixtures = path.resolve(args[0] ?? latestFixtureFolder(runsDir));
const chrome = process.env.CHROME ?? '/usr/bin/google-chrome';

// --onnx serves a different policy file in place of the fixture's (to show the check refuses it).
const staged = onnxOverride ? fs.mkdtempSync(path.join(fs.realpathSync(process.env.TMPDIR ?? '/tmp'), 'rll-fixtures-')) : null;
let served = fixtures;
if (staged) {
  fs.cpSync(fixtures, staged, { recursive: true });
  fs.copyFileSync(onnxOverride, path.join(staged, 'policy/policy.onnx'));
  served = staged;
}
const { server, port } = await startServer(served);
const browser = await puppeteer.launch({ executablePath: chrome, headless: true, protocolTimeout: 900_000 });
let failure = null;
try {
  const page = await browser.newPage();
  const problems = [];
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error: ${m.text()}`); });
  page.on('response', (r) => { if (r.status() >= 400) problems.push(`${r.status()} for ${r.url()}`); });
  await page.goto(`http://127.0.0.1:${port}/page/index.html`, { waitUntil: 'load' });
  await page.waitForFunction('window.rllReady === true', { timeout: 60_000 });
  const results = await page.evaluate((f) => window.rllRun(f), fault);
  if (problems.length) throw new Error(problems.join('; '));
  const folder = newRunFolder(runsDir, 'browser-parity');
  fs.writeFileSync(path.join(folder, 'results.json'), JSON.stringify({
    driver: 'web/check/run_browser.mjs', browser: await browser.version(), fixtures, ...results }));
  console.log(`results written: ${folder}`);
} catch (e) {
  failure = e;
} finally {
  await browser.close();
  server.close();
  if (staged) fs.rmSync(staged, { recursive: true, force: true });
}
if (failure) { console.error(`FAIL: ${failure.message}`); process.exit(1); }
