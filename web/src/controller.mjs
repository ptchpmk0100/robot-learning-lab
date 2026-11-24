// Port of teleop_il.controller.GripperController (and ik._align_axis_down, _rot_z): a gripper-frame target position in, six
// joint targets out, by damped least squares on the gripper site's Jacobian from the MEASURED joints, with a soft
// orientation term. Same MuJoCo calls as the Python and C++ versions, on the cube-less model (ik.mjb).
// The binding writes out-parameters into DoubleBuffers (a typed array is silently left unchanged), sized with a number, read with GetView(), freed with delete(); the package README still shows an older API.

export const ITERATIONS = 8;
export const ORIENTATION_WEIGHT = 0.005;
export const DAMPING = 1e-4;
export const GRIPPER_OPEN = 1.2;
export const GRIPPER_CLOSED = -0.175;
const ARM = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll'];

const rotZ = (a) => { const c = Math.cos(a), s = Math.sin(a); return [c, -s, 0, s, c, 0, 0, 0, 1]; };
const matmul3 = (a, b) => {
  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) out[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
  return out;
};

// Smallest rotation that turns the gripper approach axis (frame x, column 0) to straight down; other axes follow.
function alignAxisDown(R) {
  const axis = [R[0], R[3], R[6]], down = [0, 0, -1];
  const v = [axis[1] * down[2] - axis[2] * down[1], axis[2] * down[0] - axis[0] * down[2], axis[0] * down[1] - axis[1] * down[0]];
  const s = Math.hypot(...v), c = axis[0] * down[0] + axis[1] * down[1] + axis[2] * down[2];
  if (s < 1e-12) return R.slice();
  const k = [0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0].map((x) => x / s);
  const kk = matmul3(k, k);
  const m = [1, 0, 0, 0, 1, 0, 0, 0, 1].map((e, i) => e + s * k[i] + (1 - c) * kk[i]);
  return matmul3(m, R);
}

// Solve A x = b for a small dense system (Gaussian elimination, partial pivoting).
function solve(A, b, n) {
  const a = A.map((row) => row.slice()), x = b.slice();
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
    [a[col], a[piv]] = [a[piv], a[col]]; [x[col], x[piv]] = [x[piv], x[col]];
    for (let r = col + 1; r < n; r++) {
      const f = a[r][col] / a[col][col];
      for (let c = col; c < n; c++) a[r][c] -= f * a[col][c];
      x[r] -= f * x[col];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    for (let c = r + 1; c < n; c++) x[r] -= a[r][c] * x[c];
    x[r] /= a[r][r];
  }
  return x;
}

export class GripperController {
  constructor(mj, model, home, { iterations = ITERATIONS, orientationWeight = ORIENTATION_WEIGHT, damping = DAMPING } = {}) {
    this.mj = mj; this.model = model; this.data = new mj.MjData(model);
    this.iterations = iterations; this.w = orientationWeight; this.damping = damping;
    const id = (type, name) => {
      const i = mj.mj_name2id(model, type.value, name);
      if (i < 0) throw new Error(`controller model has no ${name}`);
      return i;
    };
    const joints = ARM.map((n) => id(mj.mjtObj.mjOBJ_JOINT, n));
    this.qadr = joints.map((j) => model.jnt_qposadr[j]);
    this.dofadr = joints.map((j) => model.jnt_dofadr[j]);
    this.site = id(mj.mjtObj.mjOBJ_SITE, 'gripperframe');
    this.lo = ARM.map((_, i) => model.actuator_ctrlrange[2 * i]);
    this.hi = ARM.map((_, i) => model.actuator_ctrlrange[2 * i + 1]);
    this.nv = model.nv;
    const homePos = this.kinematics(home.slice(0, 5));
    this.homeRotation = alignAxisDown(this.siteRotation());
    this.homeYaw = Math.atan2(homePos[1], homePos[0]);
  }

  siteRotation() { return Array.from(this.data.site_xmat.subarray(9 * this.site, 9 * this.site + 9)); }

  kinematics(arm) {
    arm.forEach((v, i) => { this.data.qpos[this.qadr[i]] = v; });
    this.mj.mj_kinematics(this.model, this.data);
    this.mj.mj_comPos(this.model, this.data);
    const p = this.data.site_xpos;
    return [p[3 * this.site], p[3 * this.site + 1], p[3 * this.site + 2]];
  }

  gripperPosition(joints) { return this.kinematics(Array.from(joints).slice(0, 5)); }

  targetRotation(target) {
    return matmul3(rotZ(Math.atan2(target[1], target[0]) - this.homeYaw), this.homeRotation);
  }

  // One damped least-squares step. A joint the step would push past its limit is put on the limit and left out of a
  // re-solve, so the others take over its share (plain clipping lost that share).
  limitedStep(q, jac, err) {
    const free = [true, true, true, true, true];
    const base = q.slice();
    let next = q.slice();
    const clip = (v, i) => Math.min(Math.max(v, this.lo[i]), this.hi[i]);
    for (let round = 0; round < 5; round++) {
      const remaining = err.map((e, r) => e - jac[r].reduce((s, jv, c) => s + jv * (base[c] - q[c]), 0));
      const idx = [0, 1, 2, 3, 4].filter((c) => free[c]);
      const n = idx.length;
      const A = idx.map((ci) => idx.map((ck) => jac.reduce((s, row) => s + row[ci] * row[ck], 0) + (ci === ck ? this.damping : 0)));
      const b = idx.map((ci) => jac.reduce((s, row, r) => s + row[ci] * remaining[r], 0));
      const dq = solve(A, b, n);
      next = base.slice();
      idx.forEach((c, i) => { next[c] += dq[i]; });
      const over = [0, 1, 2, 3, 4].filter((c) => free[c] && (next[c] < this.lo[c] || next[c] > this.hi[c]));
      if (!over.length) return next;
      over.forEach((c) => { base[c] = clip(next[c], c); free[c] = false; });
      if (!free.some(Boolean)) return base;
    }
    return next.map(clip);
  }

  // Six joint targets that put the gripper frame at `target` (world metres), from the measured `joints` (first 5 used).
  command(joints, target, closed) {
    const { mj } = this;
    let q = ARM.map((_, i) => Math.min(Math.max(joints[i], this.lo[i]), this.hi[i]));
    const goal = new mj.DoubleBuffer(4);
    const quat = new mj.DoubleBuffer(4);
    const conj = new mj.DoubleBuffer(4);
    const errQuat = new mj.DoubleBuffer(4);
    const errRot = new mj.DoubleBuffer(3);
    const jacP = new mj.DoubleBuffer(3 * this.nv);
    const jacR = new mj.DoubleBuffer(3 * this.nv);
    try {
      mj.mju_mat2Quat(goal, this.targetRotation(target));
      const goalQuat = Array.from(goal.GetView());
      for (let it = 0; it < this.iterations; it++) {
        const x = this.kinematics(q);
        mj.mju_mat2Quat(quat, this.siteRotation());
        mj.mju_negQuat(conj, Array.from(quat.GetView()));
        mj.mju_mulQuat(errQuat, goalQuat, Array.from(conj.GetView()));
        mj.mju_quat2Vel(errRot, Array.from(errQuat.GetView()), 1.0);
        mj.mj_jacSite(this.model, this.data, jacP, jacR, this.site);
        const jp = jacP.GetView(), jr = jacR.GetView(), er = errRot.GetView();
        const jac = [];
        for (let r = 0; r < 3; r++) jac.push(this.dofadr.map((d) => jp[r * this.nv + d]));
        for (let r = 0; r < 3; r++) jac.push(this.dofadr.map((d) => this.w * jr[r * this.nv + d]));
        const err = [target[0] - x[0], target[1] - x[1], target[2] - x[2], this.w * er[0], this.w * er[1], this.w * er[2]];
        q = this.limitedStep(q, jac, err);
      }
    } finally {
      [goal, quat, conj, errQuat, errRot, jacP, jacR].forEach((b) => b.delete());
    }
    return [...q, closed ? GRIPPER_CLOSED : GRIPPER_OPEN];
  }
}
