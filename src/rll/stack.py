"""G2a: stack the green cube on a second, red cube (the base). The frozen simulator plus one free red cube, the base pose in
the observation, and a success rule read from MuJoCo state only.

Stacked means, for one second in a row (20 control steps, as the lift rule of the foundation): the green cube's centre is
within `TOLERANCE` (half an edge) of the base's centre in x and y; the green cube's lowest point is within `SEAT_TOLERANCE`
of the base's top; the base rests on the table (bottom under `MAX_BOTTOM`); both cubes are still (linear speed under
`MAX_REST_SPEED`, angular speed under `MAX_REST_SPIN`); and nothing but the base touches the green cube, so a cube still held
in the jaws does not count. The base is drawn from the seed on its own stream, inside the foundation's spawn rectangle and at
least `MIN_SEPARATION` from the green cube, so doing nothing cannot be a success.
"""
from __future__ import annotations

import mujoco
import numpy as np
import teleop_il.env as _foundation
from teleop_il.env import CUBE_HALF, SPAWN_X, SPAWN_Y, Env

TOLERANCE = CUBE_HALF        # metres, green centre to base centre in x and y (half the cube's edge)
SEAT_TOLERANCE = 0.005       # metres, green bottom to base top
MIN_SEPARATION = 0.08        # metres, base centre to green centre at the start
MAX_BOTTOM = 0.005           # metres, the base's lowest point above the table
MAX_REST_SPEED = 0.01        # m/s
MAX_REST_SPIN = 0.1          # rad/s
BASE_RGBA = (0.85, 0.1, 0.1, 1.0)   # red: the green cube stays the only pure-green object (the E1 estimator needs that)
_BASE_STREAM = 0x57AC        # the base has its own stream, apart from the foundation's use of the seed


def _bottom(qpos7) -> float:
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, np.asarray(qpos7[3:7], float))
    return float(qpos7[2] - CUBE_HALF * np.abs(rot.reshape(3, 3)[2]).sum())


def _top(qpos7) -> float:
    return float(qpos7[2]) * 2 - _bottom(qpos7)


def build_stack_model() -> mujoco.MjModel:
    """The foundation's model (`teleop_il.env.build_model`, same lines) plus a free red base cube that collides with the
    green cube, the arm and the floor. The base body comes after the green cube, so the arm's and the green cube's qpos
    addresses are the foundation's."""
    spec = mujoco.MjSpec.from_file(str(_foundation.ASSET_DIR / "so101.xml"))
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.62, 0.6, 0.55, 1])
    spec.worldbody.add_light(pos=[0.2, 0.0, 1.0], dir=[0.0, 0.0, -1.0], diffuse=[0.7, 0.7, 0.7])
    cam = spec.worldbody.add_camera(name=_foundation.POLICY_CAMERA, pos=[0.45, -0.30, 0.35], fovy=55.0)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0.7936, 0.6084, 0.0, -0.3858, 0.5032, 0.7732]
    cube = spec.worldbody.add_body(name="cube", pos=[0.2, 0.0, CUBE_HALF])
    cube.add_freejoint()
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3,
                  friction=[1, 0.03, 0.003], contype=2, conaffinity=1, solref=[0.01, 1], rgba=[0, 1, 0, 1])
    base = spec.worldbody.add_body(name="base_cube", pos=[0.25, 0.1, CUBE_HALF])
    base.add_freejoint()
    base.add_geom(name="base_cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3,
                  friction=[1, 0.03, 0.003], contype=3, conaffinity=3, solref=[0.01, 1], rgba=list(BASE_RGBA))
    return spec.compile()


class StackEnv(Env):
    def __init__(self) -> None:
        original, _foundation.build_model = _foundation.build_model, lambda with_cube=True: build_stack_model()
        try:
            super().__init__()
        finally:
            _foundation.build_model = original
        m = self.model
        self._cube_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube")
        self._base_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "base_cube")
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_cube")
        self._base_qadr = int(m.jnt_qposadr[m.body_jntadr[body]])
        self._base_dofadr = int(m.body_dofadr[body])

    def base_position(self) -> np.ndarray:
        return self.data.qpos[self._base_qadr:self._base_qadr + 3].copy()

    def _obs(self) -> dict:
        return {**super()._obs(), "base_pose": self.data.qpos[self._base_qadr:self._base_qadr + 7].copy()}

    def reset(self, seed: int) -> dict:
        obs = super().reset(seed)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _BASE_STREAM]))
        cube = obs["cube_pose"][:2]
        while True:
            base = np.array([rng.uniform(*SPAWN_X), rng.uniform(*SPAWN_Y)])
            if np.linalg.norm(base - cube) >= MIN_SEPARATION:
                break
        self.data.qpos[self._base_qadr:self._base_qadr + 7] = [*base, CUBE_HALF, 1, 0, 0, 0]
        self.data.qvel[self._base_dofadr:self._base_dofadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self._obs()

    def _still(self, dofadr: int) -> bool:
        v = self.data.qvel[dofadr:dofadr + 6]
        return np.linalg.norm(v[:3]) <= MAX_REST_SPEED and np.linalg.norm(v[3:]) <= MAX_REST_SPIN

    def is_stacked(self) -> bool:
        """The stacked rule at this instant (success needs it for a second in a row)."""
        top = self.data.qpos[self._cube_qadr:self._cube_qadr + 7]
        base = self.data.qpos[self._base_qadr:self._base_qadr + 7]
        if np.linalg.norm(top[:2] - base[:2]) > TOLERANCE or _bottom(base) > MAX_BOTTOM:
            return False
        if abs(_bottom(top) - _top(base)) > SEAT_TOLERANCE:
            return False
        if not (self._still(self._cube_dofadr) and self._still(self._base_dofadr)):
            return False
        for c in self.data.contact[:self.data.ncon]:
            pair = (int(c.geom1), int(c.geom2))
            if self._cube_geom in pair and self._base_geom not in pair:
                return False
        return True

    def _physics_step(self) -> None:
        """The foundation's step, counting `is_stacked` where it counted the lift."""
        mujoco.mj_step(self.model, self.data)
        self._sub_count += 1
        if self._sub_count == self._substeps:
            self._sub_count = 0
            self._hold_steps = self._hold_steps + 1 if self.is_stacked() else 0
            if self._hold_steps >= self._hold_needed:
                self._succeeded = True
