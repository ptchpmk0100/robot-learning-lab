// Finds the fixture folder written by `python -m rll.browser_parity fixtures` (RLL_FIXTURES, else the newest one in runs/).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export function fixtureFolder() {
  if (process.env.RLL_FIXTURES) return process.env.RLL_FIXTURES;
  const runs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../runs');
  const found = fs.existsSync(runs) ? fs.readdirSync(runs).filter((n) => n.endsWith('-browser-fixtures')).sort() : [];
  if (!found.length) throw new Error('no fixtures: run `env -u PYTHONPATH uv run python -m rll.browser_parity fixtures`');
  return path.join(runs, found.at(-1));
}

export const readJson = (folder, name) => JSON.parse(fs.readFileSync(path.join(folder, name), 'utf8'));
