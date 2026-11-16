"""Scripted experts for the stress suite. They are references (ceilings), not policies: the condition-aware expert
reads the cube's size from the first observation (a resting cube's centre height is its half-edge); the unmodified
expert of the foundation assumes the 4 cm cube. (A controller restart from the observed joints was tried and changed
the first command by nothing measurable, so it is not part of this expert.)"""
from __future__ import annotations

import math

import numpy as np
from teleop_il.env import CUBE_HALF
from teleop_il.expert import (APPROACH_STEPS, CLOSE_STEPS, DESCEND_STEPS, GRASP_Z, HOVER_Z, JAW_OFFSET, LIFT_STEPS,
                              LIFT_Z, ExpertPolicy)
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN


class AwareExpert(ExpertPolicy):
    """The foundation expert's four phases, with the jaw offset scaled by the cube's size (found on development v2
    seeds: scaling the grasp height too did not help)."""

    def reset(self) -> None:
        super().reset()
        self._half = CUBE_HALF

    @property
    def cube_half_edge(self) -> float:
        return self._half

    def _hand_target(self, z: float) -> np.ndarray:
        cx, cy = float(self._cube[0]), float(self._cube[1])
        yaw = math.atan2(cy, cx)
        closing_axis = np.array([-math.sin(yaw), math.cos(yaw)])
        offset = -JAW_OFFSET * (self._half / CUBE_HALF) * closing_axis
        return np.array([cx + offset[0], cy + offset[1], z])

    def _see_size(self, obs) -> None:
        """The cube's size from what is seen: a resting cube's centre height is its half-edge (first observation)."""
        if self._step == 0:
            self._half = float(obs["cube_pose"][2])

    def __call__(self, obs):
        if self._cube is None:
            self._cube = np.array(obs["cube_pose"][:3], float)
        self._see_size(obs)
        t = self._step
        self._step += 1
        if t < APPROACH_STEPS:
            target, grip = self._hand_target(HOVER_Z), GRIPPER_OPEN
        elif t < APPROACH_STEPS + DESCEND_STEPS:
            frac = (t - APPROACH_STEPS + 1) / DESCEND_STEPS
            target, grip = self._hand_target(HOVER_Z + frac * (GRASP_Z - HOVER_Z)), GRIPPER_OPEN
        elif t < APPROACH_STEPS + DESCEND_STEPS + CLOSE_STEPS:
            target, grip = self._hand_target(GRASP_Z), GRIPPER_CLOSED
        else:
            frac = min((t - APPROACH_STEPS - DESCEND_STEPS - CLOSE_STEPS + 1) / LIFT_STEPS, 1.0)
            target, grip = self._hand_target(GRASP_Z + frac * (LIFT_Z - GRASP_Z)), GRIPPER_CLOSED
        q = self._arm.track(target, 8)
        q[5] = grip
        return q


FOLLOW_UNTIL_STEP = APPROACH_STEPS + DESCEND_STEPS      # the step the gripper starts closing: the cube is followed until then


class ReactiveExpert(AwareExpert):
    """The aware expert that re-reads the cube's position from every observation until the gripper starts closing, so
    a cube that is pushed while the gripper is open (hovering or descending) is followed. Afterwards the last position
    read is kept. It reads only the observation, like a policy."""

    def reset(self) -> None:
        super().reset()
        self._heights: list[float] = []

    def _see_size(self, obs) -> None:
        """Under noise one reading of the resting cube's height is off by about the noise itself, so the size is the
        mean height over the hover (the cube cannot rise before the gripper arrives)."""
        if self._step < APPROACH_STEPS:
            self._heights.append(float(obs["cube_pose"][2]))
            self._half = float(np.mean(self._heights))

    def __call__(self, obs):
        if self._cube is not None and self._step < FOLLOW_UNTIL_STEP:
            self._cube = np.array(obs["cube_pose"][:3], float)
        return super().__call__(obs)
