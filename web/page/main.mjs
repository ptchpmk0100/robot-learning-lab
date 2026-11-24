// The page: loads the WASM simulator and the network, runs src/suite.mjs and hands the results to whoever called
// window.rllRun (the headless-Chrome driver, or the button). The status line is for people; the check never reads it.
import load_mujoco from '/node_modules/@mujoco/mujoco/mujoco.js';
import * as ort from '/node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs';
import * as THREE from '/node_modules/three/build/three.module.js';
import { runSuite } from '/src/suite.mjs';
import { Env, loadBinaryModel, runEpisode } from '/src/sim.mjs';
import { GripperController } from '/src/controller.mjs';
import { PolicyV2 } from '/src/policy.mjs';
import { loadNetwork } from '/src/onnx_net.mjs';
import { createView } from '/src/view.mjs';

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
// The view: one episode of the policy, drawn after every control step. It uses the same Env, controller and network as the
// suite; the result it returns is only for the check of the view (check/run_view.mjs), not for the parity gate.
const canvas = document.getElementById('view');
const seedSelect = document.getElementById('seed');
let watching = false;
window.rllWatch = async (seed, { pace = true } = {}) => {
  if (watching) throw new Error('an episode is already running');
  watching = true;
  try {
    status.textContent = 'loading';
    const mj = await load_mujoco();
    const inputs = await loadInputs();
    const episode = inputs.episodes.find((e) => e.seed === Number(seed));
    if (!episode) throw new Error(`no episode for seed ${seed}`);
    const env = new Env(mj, loadBinaryModel(mj, inputs.sceneBytes, 'scene.mjb'), inputs.constants);
    const ik = loadBinaryModel(mj, inputs.ikBytes, 'ik.mjb');
    const policy = new PolicyV2(await loadNetwork(ort, inputs.onnxBytes), new GripperController(mj, ik, inputs.constants.home));
    const view = createView(THREE, canvas, inputs.constants.cube_half);
    view.resize(canvas.width, canvas.height);
    const result = await runEpisode(env, episode, policy, async (e, n) => {
      view.draw(e);
      status.textContent = `seed ${seed}, step ${n}`;
      if (pace) await new Promise((r) => requestAnimationFrame(r));
    });
    status.textContent = `seed ${seed}: ${result.success ? 'lifted' : 'did not lift'} after ${result.steps} steps (read from the simulator)`;
    return result;
  } finally { watching = false; }
};
// For the view's own check: how many distinct colours the canvas shows and how many pixels are cube-coloured.
window.rllCanvasStats = () => {
  const c = document.createElement('canvas'); c.width = canvas.width; c.height = canvas.height;
  const g = c.getContext('2d'); g.drawImage(canvas, 0, 0);
  const px = g.getImageData(0, 0, c.width, c.height).data;
  const seen = new Set(); let cube = 0;
  for (let i = 0; i < px.length; i += 4) {
    seen.add((px[i] >> 4) << 8 | (px[i + 1] >> 4) << 4 | px[i + 2] >> 4);
    if (px[i] > 150 && px[i + 1] < 130 && px[i + 2] < 90) cube++;
  }
  return { colours: seen.size, cubePixels: cube };
};
fetch('/fixtures/episodes.json').then((r) => r.json()).then((e) => {
  e.episodes.forEach((ep) => seedSelect.add(new Option(String(ep.seed), String(ep.seed))));
}).catch((err) => { status.textContent = `error: ${err.message}`; });
document.getElementById('watch').addEventListener('click', () => {
  window.rllWatch(seedSelect.value).catch((e) => { status.textContent = `error: ${e.message}`; });
});
document.getElementById('run').addEventListener('click', () => { window.rllRun().catch((e) => { status.textContent = `error: ${e.message}`; }); });
window.rllReady = true;
