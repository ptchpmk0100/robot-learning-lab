// T6: the view is a window onto the simulator, not part of the check. These tests say so: watching an episode (an onStep
// callback on every control step) leaves the result exactly as it was, and what the view draws is read from simulator state.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import load_mujoco from '@mujoco/mujoco';
import { Env, loadBinaryModel, runEpisode, ReplayPolicy } from '../src/sim.mjs';
import { LINKS, armPoints, cubeState } from '../src/view.mjs';
import { fixtureFolder, readJson } from './fixtures.mjs';

const folder = fixtureFolder();
const { constants, episodes } = readJson(folder, 'episodes.json');
const actions = readJson(folder, 'random_actions.json').actions;
const mj = await load_mujoco();
const env = new Env(mj, loadBinaryModel(mj, fs.readFileSync(path.join(folder, 'scene/scene.mjb')), 'scene.mjb'), constants);

test('watching an episode does not change its result', async () => {
  for (const ep of episodes.slice(0, 3)) {
    const plain = await runEpisode(env, ep, new ReplayPolicy(actions));
    let calls = 0;
    const watched = await runEpisode(env, ep, new ReplayPolicy(actions), (e, n) => { calls++; assert.equal(n, calls); armPoints(e); cubeState(e); });
    assert.deepEqual(watched, plain, `seed ${ep.seed}: result differs when watched`);
    assert.equal(calls, plain.steps, `seed ${ep.seed}: one call per control step`);
  }
});

test('the view reads arm and cube from simulator state', async () => {
  const ep = episodes[0];
  let last = null;
  await runEpisode(env, ep, new ReplayPolicy(actions), (e) => { last = { arm: armPoints(e), cube: cubeState(e) }; });
  assert.equal(last.arm.length, LINKS.length);
  assert.ok(last.arm.every((p) => p.length === 3 && p.every(Number.isFinite)));
  const q = env.obs().cube_pose;
  assert.deepEqual(last.cube.position, q.slice(0, 3));
  // MuJoCo's (w, x, y, z) becomes three.js's (x, y, z, w).
  assert.deepEqual(last.cube.quaternion, [q[4], q[5], q[6], q[3]]);
});

test('the arm base sits at the origin of the chain and links have length', () => {
  env.reset(episodes[0].x, episodes[0].y);
  const pts = armPoints(env);
  for (let i = 1; i < pts.length; i++) {
    const d = Math.hypot(...pts[i].map((v, k) => v - pts[i - 1][k]));
    assert.ok(d > 0, `link ${LINKS[i - 1]} to ${LINKS[i]} has zero length`);
  }
});
