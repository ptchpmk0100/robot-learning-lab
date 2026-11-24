// T2: the JS controller and the gripper-position forward kinematics equal Python's on every recorded step of the policy
// rollouts (joints, target and closed flag in; six joint targets out). Bar 1e-6 (fixed before any run; about 1 micrometre
// or microradian, far below what the 5 mm outcome gate needs). The largest gaps are printed.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import load_mujoco from '@mujoco/mujoco';
import { loadBinaryModel } from '../src/sim.mjs';
import { GripperController } from '../src/controller.mjs';
import { fixtureFolder, readJson } from './fixtures.mjs';

const TOLERANCE = 1e-6;
const folder = fixtureFolder();
const { constants } = readJson(folder, 'episodes.json');
const trace = readJson(folder, 'policy_trace.json');
const mj = await load_mujoco();
const controller = new GripperController(mj, loadBinaryModel(mj, fs.readFileSync(path.join(folder, 'scene/ik.mjb')), 'ik.mjb'), constants.home);

test('controller output equals Python on every recorded step', () => {
  let worst = 0, worstEe = 0, rows = 0;
  for (const ep of trace.episodes) {
    for (const row of ep.steps) {
      const ee = controller.gripperPosition(row.joints);
      worstEe = Math.max(worstEe, ...ee.map((v, i) => Math.abs(v - row.ee[i])));
      const out = controller.command(row.joints, row.target, row.closed);
      assert.equal(out.length, 6);
      worst = Math.max(worst, ...out.map((v, i) => Math.abs(v - row.command[i])));
      rows++;
    }
  }
  console.log(`controller: ${rows} steps, max joint-target gap ${worst.toExponential(2)}, max gripper-position gap ${worstEe.toExponential(2)}`);
  assert.ok(rows > 100, 'too few recorded steps to mean anything');
  assert.ok(worst <= TOLERANCE, `controller gap ${worst}`);
  assert.ok(worstEe <= TOLERANCE, `forward kinematics gap ${worstEe}`);
});

test('controller catches a wrong weight (the test can fail)', () => {
  const wrong = new GripperController(mj, controller.model, constants.home, { orientationWeight: 0.05 });
  let worst = 0;
  for (const row of trace.episodes[0].steps.slice(0, 60)) {
    const out = wrong.command(row.joints, row.target, row.closed);
    worst = Math.max(worst, ...out.map((v, i) => Math.abs(v - row.command[i])));
  }
  assert.ok(worst > TOLERANCE, `a wrong orientation weight gave the same output (gap ${worst})`);
});
