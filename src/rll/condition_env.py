"""The frozen simulator with one stress condition applied per episode. Success is still read from MuJoCo state."""
from __future__ import annotations

import math

import mujoco
from teleop_il.env import Env

from rll.condition import Condition


class ConditionEnv(Env):
    def __init__(self, condition: Condition) -> None:
        super().__init__()
        self.condition = condition

    def reset(self, seed: int) -> dict:
        obs = super().reset(seed)
        draw = self.condition.draw(seed)
        if draw.yaw_deg != 0.0:
            half = math.radians(draw.yaw_deg) / 2
            a = self._cube_qadr
            self.data.qpos[a + 3:a + 7] = [math.cos(half), 0.0, 0.0, math.sin(half)]
            mujoco.mj_forward(self.model, self.data)
            obs = self._obs()
        return obs
