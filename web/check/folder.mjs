// A new folder under runs/ for each stage (never overwritten): <UTC stamp>-<suffix>, as rll.run_folder does.
import fs from 'node:fs';
import path from 'node:path';

export function newRunFolder(runsDir, suffix) {
  fs.mkdirSync(runsDir, { recursive: true });
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
  for (let n = 1; n < 1000; n++) {
    const folder = path.join(runsDir, n === 1 ? `${stamp}-${suffix}` : `${stamp}-${n}-${suffix}`);
    try { fs.mkdirSync(folder); return folder; } catch (e) { if (e.code !== 'EEXIST') throw e; }
  }
  throw new Error('could not make a new run folder');
}

export function latestFixtureFolder(runsDir) {
  const found = fs.existsSync(runsDir) ? fs.readdirSync(runsDir).filter((n) => n.endsWith('-browser-fixtures')).sort() : [];
  if (!found.length) throw new Error('no fixtures: run `env -u PYTHONPATH uv run python -m rll.browser_parity fixtures`');
  return path.join(runsDir, found.at(-1));
}
