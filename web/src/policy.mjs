// Port of teleop_il.policy_v2: features, the chunk ensemble with hysteresis, and the rollout around the network.
// The network (an ONNX file, normalisation inside) is injected as `runNetwork(Float32Array(6)) -> Promise<Float32Array(80)>`
// (20 steps of [dx, dy, dz, closed logit]), so Node and the page share this file and tests can feed recorded outputs.

export const CHUNK = 20;
export const OBS_SIZE = 6;
export const ENSEMBLE_M = 0.01;
export const CLOSE_ABOVE = 0.6;
export const OPEN_BELOW = 0.4;
const GRASP_Z = 0.025;
const JAW_OFFSET = 0.010;
const CUBE_HALF = 0.02;

// Where the gripper frame goes to grasp a cube at (cx, cy): offset against the fixed jaw along the closing axis.
export function graspPoint(cx, cy, z) {
  const yaw = Math.atan2(cy, cx);
  return [cx + JAW_OFFSET * Math.sin(yaw), cy - JAW_OFFSET * Math.cos(yaw), z];
}

// Six network inputs: gripper minus grasp point (3), gripper height, cube bottom height, gripper joint. float32 like Python.
export function features(jointPos, cubePose, ee) {
  const goal = graspPoint(cubePose[0], cubePose[1], cubePose[2] + GRASP_Z - CUBE_HALF);
  return Float32Array.from([ee[0] - goal[0], ee[1] - goal[1], ee[2] - goal[2], ee[2], cubePose[2] - CUBE_HALF, jointPos[5]]);
}

export class PolicyV2 {
  constructor(runNetwork, controller, { m = ENSEMBLE_M } = {}) {
    this.runNetwork = runNetwork; this.controller = controller; this.m = m;
    this.reset();
  }

  reset() { this.t = 0; this.chunks = []; this.closed = false; }

  // obs {joint_pos (6), cube_pose (7)} -> six joint targets. Re-plans every step, blends all recent chunks (weights
  // exp(-m i), i = 0 the oldest), passes the blended closed probability through hysteresis, then the IK controller.
  async act(obs) {
    const joints = obs.joint_pos;
    const ee = this.controller.gripperPosition(joints);
    const t = this.t;
    const out = await this.runNetwork(features(joints, obs.cube_pose, ee));
    const targets = [], probs = [];
    for (let i = 0; i < CHUNK; i++) {
      targets.push([ee[0] + out[4 * i], ee[1] + out[4 * i + 1], ee[2] + out[4 * i + 2]]);
      probs.push(1 / (1 + Math.exp(-out[4 * i + 3])));
    }
    this.chunks.push({ start: t, targets, probs });
    this.chunks = this.chunks.filter((c) => t - c.start < CHUNK);
    const w = this.chunks.map((_, i) => Math.exp(-this.m * i));
    const wsum = w.reduce((a, b) => a + b, 0);
    const target = [0, 0, 0];
    let p = 0;
    this.chunks.forEach((c, i) => {
      const k = t - c.start;
      for (let a = 0; a < 3; a++) target[a] += w[i] * c.targets[k][a];
      p += w[i] * c.probs[k];
    });
    for (let a = 0; a < 3; a++) target[a] /= wsum;
    p /= wsum;
    if (this.closed && p < OPEN_BELOW) this.closed = false;
    else if (!this.closed && p > CLOSE_ABOVE) this.closed = true;
    this.t += 1;
    this.last = { target, closed: this.closed, ee };
    return this.controller.command(joints, target, this.closed);
  }
}
