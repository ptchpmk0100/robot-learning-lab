// The suite under Node (the WASM build of MuJoCo, onnxruntime-web's wasm backend): a faster stand-in for the browser run that
// writes the same results.json. Usage: node check/run_node.mjs [FIXTURES] [--fault stale-command|flip-flag] [--onnx FILE] [--runs DIR]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';
import load_mujoco from '@mujoco/mujoco';
import { runSuite } from '../src/suite.mjs';
import { newRunFolder, latestFixtureFolder } from './folder.mjs';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
const opt = (name) => { const i = args.indexOf(name); if (i < 0) return null; const [, v] = args.splice(i, 2); return v; };
const fault = opt('--fault');
const onnxOverride = opt('--onnx');
const runsDir = path.resolve(opt('--runs') ?? path.join(repo, 'runs'));
const fixtures = path.resolve(args[0] ?? latestFixtureFolder(runsDir));
const read = (p) => fs.readFileSync(path.join(fixtures, p));
const json = (p) => JSON.parse(read(p).toString());
const eps = json('episodes.json');
const inputs = {
  constants: eps.constants, episodes: eps.episodes, nullEpisodes: eps.null_episodes, randomActions: json('random_actions.json').actions,
  sceneBytes: read('scene/scene.mjb'), ikBytes: read('scene/ik.mjb'),
  onnxBytes: onnxOverride ? fs.readFileSync(onnxOverride) : read('policy/policy.onnx'),
};
const mj = await load_mujoco();
const results = await runSuite(mj, ort, inputs, { fault });
const folder = newRunFolder(runsDir, 'browser-parity-node');
fs.writeFileSync(path.join(folder, 'results.json'), JSON.stringify({
  driver: 'web/check/run_node.mjs', browser: `node ${process.version}`, fixtures, ...results }));
console.log(`results written: ${folder}`);
