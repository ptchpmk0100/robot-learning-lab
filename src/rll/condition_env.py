"""The frozen simulator with one stress condition applied per episode. Success is still read from MuJoCo state."""
from __future__ import annotations

import math

import mujoco
import numpy as np
from teleop_il.env import CUBE_HALF, HOME_ARM, Env

from rll.condition import N_ARM_JOINTS, Condition, Draw


class ConditionEnv(Env):
    def __init__(self, condition: Condition) -> None:
        super().__init__()
        self.condition = condition
        self._half = CUBE_HALF                                       # the cube's true half-edge in this episode
        m = self.model
        self._cube_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self._cube_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube")
        self._density = float(m.body_mass[self._cube_body]) / (2 * CUBE_HALF) ** 3
        # MuJoCo takes contact friction from the higher-priority geom, so the grasp friction lives on the gripper's geoms
        self._grip_geoms = np.flatnonzero(m.geom_priority > m.geom_priority[self._cube_geom])
        self._grip_friction = m.geom_friction[self._grip_geoms, 0].copy()

    def reset(self, seed: int) -> dict:
        draw = self.condition.draw(seed)
        if self.condition.changes_the_model:
            self._apply_model(draw)
        obs = super().reset(seed)
        if self._apply_start_state(draw):
            obs = self._obs()
        return obs

    def lift_height(self) -> float:
        """Height of the lowest point of the cube above the table, with the cube's true size."""
        a = self._cube_qadr
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, self.data.qpos[a + 3:a + 7])
        half_extent_z = self._half * np.abs(rot.reshape(3, 3)[2]).sum()
        return float(self.data.qpos[a + 2] - half_extent_z)

    def _apply_model(self, draw: Draw) -> None:
        m, h = self.model, draw.half_edge
        self._half = h
        m.geom_size[self._cube_geom] = [h, h, h]
        m.geom_rbound[self._cube_geom] = h * math.sqrt(3)
        m.geom_aabb[self._cube_geom] = [0, 0, 0, h, h, h]
        mass = self._density * (2 * h) ** 3 * draw.mass_scale
        m.body_mass[self._cube_body] = mass
        m.body_inertia[self._cube_body] = mass * (2 * h) ** 2 / 6
        m.geom_friction[self._grip_geoms, 0] = self._grip_friction * draw.friction_scale
        mujoco.mj_setConst(m, self.data)

    def _apply_start_state(self, draw: Draw) -> bool:
        """Turn the cube, rest it on the table at its size, offset the arm. True if anything changed."""
        a, changed = self._cube_qadr, False
        if self._half != CUBE_HALF:
            self.data.qpos[a + 2] = self._half
            changed = True
        if draw.yaw_deg != 0.0:
            half = math.radians(draw.yaw_deg) / 2
            self.data.qpos[a + 3:a + 7] = [math.cos(half), 0.0, 0.0, math.sin(half)]
            changed = True
        if any(draw.start_offset):
            low, high = self.action_bounds
            arm = np.clip(np.array(HOME_ARM) + np.array(draw.start_offset), low[:N_ARM_JOINTS], high[:N_ARM_JOINTS])
            self.data.qpos[self._arm_qadr[:N_ARM_JOINTS]] = arm
            self.data.ctrl[:N_ARM_JOINTS] = arm
            changed = True
        if changed:
            mujoco.mj_forward(self.model, self.data)
        return changed
