// One run of everything the check needs, shared by Node (check/run_node.mjs) and the page (check/run_browser.mjs drives it):
// the policy on the browser seeds, then the do-nothing and random null policies on all development seeds. It returns plain
// data (what was read from the simulator state); the verdict is made elsewhere, by `python -m rll.browser_parity compare`.
import { Env, loadBinaryModel, runEpisode, HoldPolicy, ReplayPolicy } from './sim.mjs';
import { GripperController } from './controller.mjs';
import { PolicyV2 } from './policy.mjs';
import { loadNetwork } from './onnx_net.mjs';

export const FAULTS = ['stale-command', 'flip-flag'];

export async function sha256Hex(bytes) {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

// Test faults, to show the check can fail: the policy acts on the previous step's command, or one success flag is flipped.
class StaleCommand {
  constructor(inner, home) { this.inner = inner; this.home = home; this.prev = home; }
  reset() { this.inner.reset(); this.prev = this.home; }
  async act(obs, t) { const now = await this.inner.act(obs, t); const out = this.prev; this.prev = now; return out; }
}

export async function runSuite(mj, ort, inputs, { fault = null, onProgress = () => {} } = {}) {
  if (fault !== null && !FAULTS.includes(fault)) throw new Error(`unknown fault ${fault}`);
  const { constants, episodes, nullEpisodes, randomActions, sceneBytes, ikBytes, onnxBytes } = inputs;
  const env = new Env(mj, loadBinaryModel(mj, sceneBytes, 'scene.mjb'), constants);
  const ik = loadBinaryModel(mj, ikBytes, 'ik.mjb');
  const network = await loadNetwork(ort, onnxBytes);
  const row = (ep, r) => ({ seed: ep.seed, x: ep.x, y: ep.y, success: r.success, steps: r.steps, cube_z: r.cube_z,
                            lift_height: r.lift_height, cube_pose: r.cube_pose, joint_pos: r.joint_pos });
  const runs = { policy: [], hold: [], random: [] };
  const plan = [['policy', episodes, () => {
    const policy = new PolicyV2(network, new GripperController(mj, ik, constants.home));
    return fault === 'stale-command' ? new StaleCommand(policy, constants.home.slice()) : policy;
  }], ['hold', nullEpisodes, () => new HoldPolicy()], ['random', nullEpisodes, () => new ReplayPolicy(randomActions)]];
  for (const [name, list, make] of plan) {
    for (const ep of list) {
      runs[name].push(row(ep, await runEpisode(env, ep, make())));
      onProgress(name, runs[name].length, list.length);
    }
  }
  if (fault === 'flip-flag') runs.policy[0].success = !runs.policy[0].success;
  return { engine_version: mj.mj_versionString(), policy_sha256: await sha256Hex(onnxBytes), fault, runs };
}
