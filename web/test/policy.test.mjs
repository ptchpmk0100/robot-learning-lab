// T3a: the network under onnxruntime-web equals ONNX Runtime in Python (bar 1e-4, as in the C++ parity) on every recorded
// input; T3b: features, ensemble and hysteresis equal Python's when fed Python's own network outputs (so only this file's
// logic is tested); T3c: the whole rollout in Node, seed by seed, against Python's rollout.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import * as ort from 'onnxruntime-web';
import load_mujoco from '@mujoco/mujoco';
import { Env, loadBinaryModel, runEpisode } from '../src/sim.mjs';
import { GripperController } from '../src/controller.mjs';
import { PolicyV2, features } from '../src/policy.mjs';
import { loadNetwork } from '../src/onnx_net.mjs';
import { fixtureFolder, readJson } from './fixtures.mjs';

const ONNX_TOLERANCE = 1e-4;
const FEATURE_TOLERANCE = 1e-6;
const TARGET_TOLERANCE = 1e-6;
const HEIGHT_TOLERANCE_M = 0.005;
const folder = fixtureFolder();
const { constants, episodes } = readJson(folder, 'episodes.json');
const trace = readJson(folder, 'policy_trace.json');
const mj = await load_mujoco();
const network = await loadNetwork(ort, fs.readFileSync(path.join(folder, 'policy/policy.onnx')));
const ik = loadBinaryModel(mj, fs.readFileSync(path.join(folder, 'scene/ik.mjb')), 'ik.mjb');
const makeController = () => new GripperController(mj, ik, constants.home);
const maxGap = (a, b) => Math.max(...Array.from(a, (v, i) => Math.abs(v - b[i])));

test('features equal Python on every recorded step', () => {
  let worst = 0;
  for (const ep of trace.episodes) for (const row of ep.steps) worst = Math.max(worst, maxGap(features(row.joints, row.cube_pose, row.ee), row.features));
  console.log(`features: max gap ${worst.toExponential(2)} (Python's are float32, so are these)`);
  assert.ok(worst <= FEATURE_TOLERANCE, `feature gap ${worst}`);
});

test('onnxruntime-web equals ONNX Runtime in Python on every recorded input', async () => {
  let worst = 0, rows = 0;
  for (const ep of trace.episodes) {
    for (const row of ep.steps) {
      const out = await network(Float32Array.from(row.features));
      assert.equal(out.length, 80);
      worst = Math.max(worst, maxGap(out, row.chunk.flat()));
      rows++;
    }
  }
  console.log(`network: ${rows} inputs, max output gap ${worst.toExponential(2)}`);
  assert.ok(worst <= ONNX_TOLERANCE, `network gap ${worst}`);
});

test('ensemble, hysteresis and controller equal Python when fed Python\'s network outputs', async () => {
  let worstTarget = 0, worstCommand = 0, closedDiffs = 0, rows = 0;
  for (const ep of trace.episodes) {
    let i = 0;
    const policy = new PolicyV2(async () => Float32Array.from(ep.steps[i].chunk.flat()), makeController());
    for (i = 0; i < ep.steps.length; i++) {
      const row = ep.steps[i];
      const cmd = await policy.act({ joint_pos: row.joints, cube_pose: row.cube_pose });
      worstTarget = Math.max(worstTarget, maxGap(policy.last.target, row.target));
      worstCommand = Math.max(worstCommand, maxGap(cmd, row.command));
      if (policy.last.closed !== row.closed) closedDiffs++;
      rows++;
    }
  }
  console.log(`ensemble: ${rows} steps, max target gap ${worstTarget.toExponential(2)}, max command gap ${worstCommand.toExponential(2)}, closed flag differs on ${closedDiffs}`);
  assert.equal(closedDiffs, 0);
  assert.ok(worstTarget <= TARGET_TOLERANCE, `target gap ${worstTarget}`);
  assert.ok(worstCommand <= TARGET_TOLERANCE, `command gap ${worstCommand}`);
});

test('full rollout in Node equals Python on every browser seed', async () => {
  const python = new Map(readJson(folder, 'python_policy.json').episodes.map((e) => [e.seed, e]));
  const env = new Env(mj, loadBinaryModel(mj, fs.readFileSync(path.join(folder, 'scene/scene.mjb')), 'scene.mjb'), constants);
  let flags = 0, worstHeight = 0, stepDiffs = 0;
  for (const ep of episodes) {
    const want = python.get(ep.seed);
    assert.ok(want, `python has no policy outcome for seed ${ep.seed}`);
    const got = await runEpisode(env, ep, new PolicyV2(network, makeController()));
    assert.equal(got.success, want.success, `seed ${ep.seed}: success flag`);
    flags += got.success ? 1 : 0;
    stepDiffs += got.steps === want.steps ? 0 : 1;
    worstHeight = Math.max(worstHeight, Math.abs(got.cube_z - want.cube_z), Math.abs(got.lift_height - want.lift_height));
  }
  console.log(`rollout: ${episodes.length} seeds, success flag equal on all (${flags} lifted), step count differs on ${stepDiffs}, max height gap ${worstHeight.toExponential(2)}`);
  assert.ok(worstHeight <= HEIGHT_TOLERANCE_M, `height gap ${worstHeight}`);
});
