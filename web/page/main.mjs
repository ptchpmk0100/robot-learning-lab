// The page: loads the WASM simulator and the network, runs src/suite.mjs and hands the results to whoever called
// window.rllRun (the headless-Chrome driver, or the button). The status line is for people; the check never reads it.
import load_mujoco from '/node_modules/@mujoco/mujoco/mujoco.js';
import * as ort from '/node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs';
import { runSuite } from '/src/suite.mjs';

ort.env.wasm.wasmPaths = '/node_modules/onnxruntime-web/dist/';
ort.env.wasm.numThreads = 1;
const status = document.getElementById('status');

async function get(name, kind) {
  const r = await fetch(`/fixtures/${name}`);
  if (!r.ok) throw new Error(`cannot fetch ${name}: ${r.status}`);
  return kind === 'json' ? r.json() : new Uint8Array(await r.arrayBuffer());
}

async function loadInputs() {
  const eps = await get('episodes.json', 'json');
  return {
    constants: eps.constants, episodes: eps.episodes, nullEpisodes: eps.null_episodes,
    randomActions: (await get('random_actions.json', 'json')).actions,
    sceneBytes: await get('scene/scene.mjb'), ikBytes: await get('scene/ik.mjb'), onnxBytes: await get('policy/policy.onnx'),
  };
}

window.rllRun = async (fault = null) => {
  status.textContent = 'loading';
  const mj = await load_mujoco();
  const results = await runSuite(mj, ort, await loadInputs(), {
    fault, onProgress: (name, done, total) => { status.textContent = `${name}: ${done}/${total}`; } });
  status.textContent = 'finished; the check reads the returned results';
  return results;
};
document.getElementById('run').addEventListener('click', () => { window.rllRun().catch((e) => { status.textContent = `error: ${e.message}`; }); });
window.rllReady = true;
