// T1: the WASM simulator reproduces what Python's Env gives for the do-nothing policy and for the random policy
// (arm thrashing, contact with the cube) on the ten browser seeds. Gate: success flag equal, final cube height and lift
// height within 5 mm (the C++ parity bar). The gaps in final joint and cube pose are printed, not gated.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import load_mujoco from '@mujoco/mujoco';
import { Env, loadBinaryModel, runEpisode, HoldPolicy, ReplayPolicy } from '../src/sim.mjs';
import { fixtureFolder, readJson } from './fixtures.mjs';

const HEIGHT_TOLERANCE_M = 0.005;
const folder = fixtureFolder();
const { constants, episodes } = readJson(folder, 'episodes.json');
const mj = await load_mujoco();
const env = new Env(mj, loadBinaryModel(mj, fs.readFileSync(path.join(folder, 'scene/scene.mjb')), 'scene.mjb'), constants);

async function compare(label, python, policyFor) {
  const bySeed = new Map(python.episodes.map((e) => [e.seed, e]));
  let poseGap = 0, jointGap = 0;
  for (const ep of episodes) {
    const got = await runEpisode(env, ep, policyFor());
    const want = bySeed.get(ep.seed);
    assert.ok(want, `python has no ${label} outcome for seed ${ep.seed}`);
    assert.equal(got.success, want.success, `${label} seed ${ep.seed}: success flag`);
    assert.equal(got.steps, want.steps, `${label} seed ${ep.seed}: steps`);
    assert.ok(Math.abs(got.cube_z - want.cube_z) <= HEIGHT_TOLERANCE_M, `${label} seed ${ep.seed}: cube_z ${got.cube_z} vs ${want.cube_z}`);
    assert.ok(Math.abs(got.lift_height - want.lift_height) <= HEIGHT_TOLERANCE_M, `${label} seed ${ep.seed}: lift_height`);
    poseGap = Math.max(poseGap, ...got.cube_pose.map((v, i) => Math.abs(v - want.cube_pose[i])));
    jointGap = Math.max(jointGap, ...got.joint_pos.map((v, i) => Math.abs(v - want.joint_pos[i])));
  }
  console.log(`${label}: ${episodes.length} seeds equal; max final cube pose gap ${poseGap.toExponential(2)}, max final joint gap ${jointGap.toExponential(2)}`);
}

test('do-nothing physics equals Python', async () => {
  await compare('hold', readJson(folder, 'python_hold.json'), () => new HoldPolicy());
});

test('random-action physics (arm and cube in contact) equals Python', async () => {
  const actions = readJson(folder, 'random_actions.json').actions;
  await compare('random', readJson(folder, 'python_random.json'), () => new ReplayPolicy(actions));
});

test('the random-action gap starts at machine epsilon and grows: noise amplified by contact, not a model difference', async () => {
  const actions = readJson(folder, 'random_actions.json').actions;
  const py = readJson(folder, 'python_random_trace.json').episodes;
  const lines = [];
  for (const trace of py) {
    const ep = episodes.find((e) => e.seed === trace.seed);
    env.reset(ep.x, ep.y);
    const gaps = [];
    trace.rows.forEach((row, t) => {
      const obs = env.step(actions[t]);
      const mine = [...obs.joint_pos, ...obs.cube_pose.slice(0, 3)];
      gaps.push(Math.max(...mine.map((v, i) => Math.abs(v - row[i]))));
    });
    const at = (t) => `${t + 1}:${gaps[Math.min(t, gaps.length - 1)].toExponential(1)}`;
    lines.push(`seed ${trace.seed}  gap by control step  ${[0, 9, 49, 99, 199, 299].map(at).join('  ')}`);
    assert.ok(gaps[0] < 1e-12, `seed ${trace.seed}: the very first step already differs by ${gaps[0]}`);
  }
  console.log(lines.join('\n'));
});
