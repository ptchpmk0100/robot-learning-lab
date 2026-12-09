"""G1: place the cube on a marked target. The frozen simulator with one extra collisionless marker on the table, a target
position in the observation, and a success rule that is read from MuJoCo state only.

Placed means, for one second in a row (20 control steps, as the lift rule of the foundation): the cube's centre is within
`TOLERANCE` of the target centre in x and y; the cube rests on the table (bottom under `MAX_BOTTOM`, linear speed under
`MAX_REST_SPEED`, angular speed under `MAX_REST_SPIN`); and nothing but the floor touches it, so a cube still held in the
jaws does not count. The target is drawn from the seed on its own stream, inside the foundation's spawn rectangle and at
least `MIN_SEPARATION` from the cube, so doing nothing, or only lifting, cannot be a success.
"""
from __future__ import annotations

import mujoco
import numpy as np
import teleop_il.env as _foundation
from teleop_il.env import CUBE_HALF, IMAGE_SIZE, POLICY_CAMERA, SPAWN_X, SPAWN_Y, Env

TOLERANCE = 0.02             # metres, cube centre to target centre in x and y (half the cube's edge)
MIN_SEPARATION = 0.08        # metres, target centre to cube centre at the start
MARKER_RADIUS = 0.03         # metres, the disc drawn on the table (visual only)
MARKER_HEIGHT = 0.0005       # half the disc's thickness
MARKER_RGBA = (0.1, 0.2, 0.9, 1.0)       # blue: the cube stays the only pure-green object (the E1 estimator needs that)
MAX_BOTTOM = 0.005           # metres, the cube's lowest point above the table
MAX_REST_SPEED = 0.01        # m/s
MAX_REST_SPIN = 0.1          # rad/s
_TARGET_STREAM = 0x7A2C      # the target has its own stream, apart from the foundation's use of the seed


def build_place_model() -> mujoco.MjModel:
    """The foundation's model (`teleop_il.env.build_model`, same lines) plus one marker that collides with nothing. A test
    compares the two models, so a change in the foundation cannot slip through unnoticed."""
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
    marker = spec.worldbody.add_body(name="target", mocap=True, pos=[0.2, 0.0, MARKER_HEIGHT])
    marker.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[MARKER_RADIUS, MARKER_HEIGHT, 0],
                    contype=0, conaffinity=0, rgba=list(MARKER_RGBA))
    return spec.compile()


class PlaceEnv(Env):
    def __init__(self) -> None:
        original, _foundation.build_model = _foundation.build_model, lambda with_cube=True: build_place_model()
        try:
            super().__init__()
        finally:
            _foundation.build_model = original
        m = self.model
        self._cube_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube")
        self._floor_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._target = np.zeros(2)

    @property
    def target_xy(self) -> np.ndarray:
        return self._target.copy()

    def _obs(self) -> dict:
        return {**super()._obs(), "target_xy": self._target.copy()}

    def render(self, height: int = IMAGE_SIZE[0], width: int = IMAGE_SIZE[1]) -> np.ndarray:
        """The policy camera's view, with the marker where this episode's target is.

        The foundation's render draws a scratch copy of the state that carries qpos and qvel only. The marker is a mocap body,
        so its position lives in `mocap_pos`, not in qpos: the foundation's copy kept the model's default marker position (and
        so showed no marker where the target is). Same steps as the foundation's render, plus the mocap copy (S1/A2 FIX)."""
        key = (height, width)
        if getattr(self, "_renderer_key", None) != key:
            self._renderer = mujoco.Renderer(self.model, height, width)
            self._renderer_key = key
            self._render_data = mujoco.MjData(self.model)
        d = self._render_data
        d.qpos[:], d.qvel[:] = self.data.qpos, self.data.qvel
        d.mocap_pos[:], d.mocap_quat[:] = self.data.mocap_pos, self.data.mocap_quat
        mujoco.mj_forward(self.model, d)
        self._renderer.update_scene(d, camera=POLICY_CAMERA)
        return self._renderer.render().copy()

    def reset(self, seed: int) -> dict:
        obs = super().reset(seed)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _TARGET_STREAM]))
        cube = obs["cube_pose"][:2]
        while True:
            target = np.array([rng.uniform(*SPAWN_X), rng.uniform(*SPAWN_Y)])
            if np.linalg.norm(target - cube) >= MIN_SEPARATION:
                break
        self._set_target(target)
        return self._obs()

    def _set_target(self, target) -> None:
        self._target = np.asarray(target, float).copy()
        self.data.mocap_pos[0] = [*self._target, MARKER_HEIGHT]
        mujoco.mj_forward(self.model, self.data)

    def is_placed(self) -> bool:
        """The placed rule at this instant (success needs it for a second in a row)."""
        a, v = self._cube_qadr, self._cube_dofadr
        if np.linalg.norm(self.data.qpos[a:a + 2] - self._target) > TOLERANCE or self.lift_height() > MAX_BOTTOM:
            return False
        if np.linalg.norm(self.data.qvel[v:v + 3]) > MAX_REST_SPEED or np.linalg.norm(self.data.qvel[v + 3:v + 6]) > MAX_REST_SPIN:
            return False
        for c in self.data.contact[:self.data.ncon]:
            pair = (int(c.geom1), int(c.geom2))
            if self._cube_geom in pair and self._floor_geom not in pair:
                return False
        return True

    def _physics_step(self) -> None:
        """The foundation's step, counting `is_placed` where it counted the lift."""
        mujoco.mj_step(self.model, self.data)
        self._sub_count += 1
        if self._sub_count == self._substeps:
            self._sub_count = 0
            self._hold_steps = self._hold_steps + 1 if self.is_placed() else 0
            if self._hold_steps >= self._hold_needed:
                self._succeeded = True

    def snapshot(self) -> dict:
        return {**super().snapshot(), "target": self._target.copy()}

    def restore(self, snapshot: dict) -> None:
        self._set_target(snapshot["target"])
        super().restore(snapshot)
