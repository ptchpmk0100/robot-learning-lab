"""H1: reach a 3D point. The frozen simulator with one extra collisionless marker, the cube parked out of the way, a target
in the observation, and a success rule that is read from MuJoCo state only.

Reached means: the gripper frame (`Env.ee_position`) stays within `TOLERANCE` of the target for `HOLD_STEPS` control steps
in a row, and the hold completes inside the first `HORIZON` control steps (a later hold does not count, so the episode
length is part of the rule and the foundation's scorer, which runs 300 steps, cannot be flattered by a longer one). The
target is drawn from the seed on its own stream, inside the foundation's spawn rectangle at a height of `TARGET_Z`, and at
least `MIN_SEPARATION` from the home gripper position, so doing nothing cannot succeed.
"""
from __future__ import annotations

import mujoco
import numpy as np
import teleop_il.env as _foundation
from teleop_il.env import SPAWN_X, SPAWN_Y, Env

TOLERANCE = 0.02             # metres, gripper frame to target
HOLD_STEPS = 10              # control steps in a row (0.5 s)
HORIZON = 100                # control steps (5 s) in which the hold must be completed
MIN_SEPARATION = 0.08        # metres, target to the gripper frame at the start
TARGET_Z = (0.05, 0.15)      # metres above the table
MARKER_RADIUS = 0.01         # a red sphere, visual only
MARKER_RGBA = (0.9, 0.1, 0.1, 1.0)
PARKED_CUBE = (0.60, 0.40, _foundation.CUBE_HALF)    # out of the arm's reach, so the cube never interferes
_TARGET_STREAM = 0x5EAC      # the target has its own stream, apart from the foundation's use of the seed


def build_reach_model() -> mujoco.MjModel:
    """The foundation's model (`teleop_il.env.build_model`, same lines) plus one marker that collides with nothing. A test
    compares the two models, so a change in the foundation cannot slip through unnoticed."""
    spec = mujoco.MjSpec.from_file(str(_foundation.ASSET_DIR / "so101.xml"))
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.62, 0.6, 0.55, 1])
    spec.worldbody.add_light(pos=[0.2, 0.0, 1.0], dir=[0.0, 0.0, -1.0], diffuse=[0.7, 0.7, 0.7])
    cam = spec.worldbody.add_camera(name=_foundation.POLICY_CAMERA, pos=[0.45, -0.30, 0.35], fovy=55.0)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0.7936, 0.6084, 0.0, -0.3858, 0.5032, 0.7732]
    cube = spec.worldbody.add_body(name="cube", pos=[0.2, 0.0, _foundation.CUBE_HALF])
    cube.add_freejoint()
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[_foundation.CUBE_HALF] * 3,
                  friction=[1, 0.03, 0.003], contype=2, conaffinity=1, solref=[0.01, 1], rgba=[0, 1, 0, 1])
    marker = spec.worldbody.add_body(name="target", mocap=True, pos=[0.2, 0.0, 0.1])
    marker.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[MARKER_RADIUS, 0, 0],
                    contype=0, conaffinity=0, rgba=list(MARKER_RGBA))
    return spec.compile()


class ReachEnv(Env):
    def __init__(self) -> None:
        original, _foundation.build_model = _foundation.build_model, lambda with_cube=True: build_reach_model()
        try:
            super().__init__()
        finally:
            _foundation.build_model = original
        self._target = np.zeros(3)
        self._control_steps = 0

    @property
    def target(self) -> np.ndarray:
        return self._target.copy()

    def _obs(self) -> dict:
        mujoco.mj_kinematics(self.model, self.data)          # the current gripper position, not one physics substep old
        return {**super()._obs(), "ee": self.ee_position(), "target": self._target.copy()}

    def reset(self, seed: int) -> dict:
        super().reset(seed)
        self.place_cube(PARKED_CUBE)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _TARGET_STREAM]))
        home = self.ee_position()
        while True:
            target = np.array([rng.uniform(*SPAWN_X), rng.uniform(*SPAWN_Y), rng.uniform(*TARGET_Z)])
            if np.linalg.norm(target - home) >= MIN_SEPARATION:
                break
        self._set_target(target)
        self._control_steps = 0
        return self._obs()

    def _set_target(self, target) -> None:
        self._target = np.asarray(target, float).copy()
        self.data.mocap_pos[0] = self._target
        mujoco.mj_forward(self.model, self.data)

    def is_reached(self) -> bool:
        """The reached rule at this instant (success needs it for `HOLD_STEPS` control steps in a row)."""
        mujoco.mj_kinematics(self.model, self.data)          # site positions of the current joint state, not one substep old
        return bool(np.linalg.norm(self.ee_position() - self._target) <= TOLERANCE)

    def _physics_step(self) -> None:
        """One physics timestep; at each control boundary count `is_reached` where the foundation counted the lift."""
        mujoco.mj_step(self.model, self.data)
        self._sub_count += 1
        if self._sub_count == self._substeps:
            self._sub_count = 0
            self._control_steps += 1
            if self._control_steps <= HORIZON:
                self._hold_steps = self._hold_steps + 1 if self.is_reached() else 0
                if self._hold_steps >= HOLD_STEPS:
                    self._succeeded = True

    def snapshot(self) -> dict:
        return {**super().snapshot(), "target": self._target.copy(), "control_steps": self._control_steps}

    def restore(self, snapshot: dict) -> None:
        self._set_target(snapshot["target"])
        super().restore(snapshot)
        self._control_steps = snapshot["control_steps"]
