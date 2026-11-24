// The simulator side of the browser policy: a port of teleop_il.env.Env on the MuJoCo WASM build (same engine
// version as the Python wheel, 4.0.1). `mj` is the module returned by load_mujoco(), so Node and the page share this file.
// Success is read from simulator state only: the cube's lowest point must stay above the lift threshold for hold_steps
// control steps in a row.

export const ARM_JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];

export function loadBinaryModel(mj, bytes, name) {
  mj.FS.writeFile(`/${name}`, bytes);
  return mj.MjModel.from_binary_path(`/${name}`, new mj.MjVFS());
}

export class Env {
  constructor(mj, model, constants) {
    this.mj = mj;
    this.model = model;
    this.data = new mj.MjData(model);
    this.c = constants;
    const id = (type, name) => {
      const i = mj.mj_name2id(model, type.value, name);
      if (i < 0) throw new Error(`model has no ${name}`);
      return i;
    };
    this.armQadr = ARM_JOINTS.map((n) => model.jnt_qposadr[id(mj.mjtObj.mjOBJ_JOINT, n)]);
    const cubeBody = id(mj.mjtObj.mjOBJ_BODY, 'cube');
    this.cubeQadr = model.jnt_qposadr[model.body_jntadr[cubeBody]];
    this.holdSteps = 0;
    this.subCount = 0;
    this.succeeded = false;
  }

  reset(x, y) {
    const { mj, model, data, c } = this;
    mj.mj_resetData(model, data);
    this.armQadr.forEach((a, i) => { data.qpos[a] = c.home[i]; });
    c.home.forEach((v, i) => { data.ctrl[i] = v; });
    [x, y, c.cube_half, 1, 0, 0, 0].forEach((v, i) => { data.qpos[this.cubeQadr + i] = v; });
    mj.mj_forward(model, data);
    this.holdSteps = 0; this.subCount = 0; this.succeeded = false;
    return this.obs();
  }

  obs() {
    const q = this.data.qpos;
    return { joint_pos: this.armQadr.map((a) => q[a]), cube_pose: Array.from({ length: 7 }, (_, i) => q[this.cubeQadr + i]) };
  }

  liftHeight() {
    // Third row of the rotation matrix of the cube's quaternion (the formula of mju_quat2Mat, no normalisation). The
    // binding's out-parameters need a DoubleBuffer; a plain typed array stayed zero here, which the first run showed.
    const q = this.data.qpos, a = this.cubeQadr;
    const w = q[a + 3], x = q[a + 4], y = q[a + 5], z = q[a + 6];
    const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
    return q[a + 2] - this.c.cube_half * (Math.abs(r20) + Math.abs(r21) + Math.abs(r22));
  }

  step(action) {
    const { c, data } = this;
    if (action.length !== 6) throw new Error('action is 5 arm joint targets plus the gripper target');
    action.forEach((v, i) => { data.ctrl[i] = Math.min(Math.max(v, c.ctrl_lo[i]), c.ctrl_hi[i]); });
    for (let s = 0; s < c.substeps; s++) {
      this.mj.mj_step(this.model, data);
      this.subCount++;
      if (this.subCount === c.substeps) {
        this.subCount = 0;
        this.holdSteps = this.liftHeight() > c.lift_threshold ? this.holdSteps + 1 : 0;
        if (this.holdSteps >= c.hold_steps) this.succeeded = true;
      }
    }
    return this.obs();
  }

  success() { return this.succeeded; }
  cubeZ() { return this.data.qpos[this.cubeQadr + 2]; }
}

// One episode as the harness runs it: reset, then up to max_steps control steps, stopping at success.
// `policy.act(obs, t)` (sync or async) returns six joint targets. The result carries only what was read from simulator state.
// `onStep(env)` is for a view: it is called after each control step and must not touch the simulator (a test compares the result with and without it).
export async function runEpisode(env, episode, policy, onStep = null) {
  let obs = env.reset(episode.x, episode.y);
  policy.reset?.();
  let steps = 0;
  for (let t = 0; t < env.c.max_steps; t++) {
    obs = env.step(await policy.act(obs, t));
    steps++;
    if (onStep) await onStep(env, steps);
    if (env.success()) break;
  }
  return { seed: episode.seed, success: env.success(), steps, cube_z: env.cubeZ(), lift_height: env.liftHeight(),
           cube_pose: obs.cube_pose, joint_pos: obs.joint_pos };
}

export class HoldPolicy {
  reset() { this.start = null; }
  act(obs) { if (!this.start) this.start = obs.joint_pos.slice(); return this.start; }
}

export class ReplayPolicy {
  constructor(actions) { this.actions = actions; }
  act(_obs, t) { return this.actions[t]; }
}
