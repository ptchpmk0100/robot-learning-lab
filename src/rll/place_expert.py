"""Scripted pick-and-place expert (G1): the foundation expert's grasp, then carry, lower, release and retreat.

It reads only the observation (joint positions, cube pose, target position), like a policy. The grasp offset along the
closing axis turns with the pan joint (the hand yaw follows the angle of its target), so the point where the gripper must
be to put the held cube's centre on the target is `grasp_point` evaluated at the target, not at the cube.
"""
from __future__ import annotations

import numpy as np
from teleop_il.expert import (
    APPROACH_STEPS,
    CLOSE_STEPS,
    DESCEND_STEPS,
    GRASP_Z,
    HOVER_Z,
    LIFT_Z,
    ExpertPolicy,
    grasp_point,
)
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN

LIFT_STEPS = 20                 # control steps to raise the held cube to the carry height
CARRY_STEPS = 40                # to travel to above the target
LOWER_STEPS = 25                # to bring the cube to the table
RELEASE_STEPS = 12              # jaws opening at the target
RETREAT_STEPS = 25              # raising the open gripper away
PLACE_Z = GRASP_Z               # gripper-frame height when the cube is on the table (as at the grasp)


class PlaceExpert(ExpertPolicy):
    def reset(self) -> None:
        super().reset()
        self._target = None

    def __call__(self, obs):
        if self._cube is None:
            self._cube = np.array(obs["cube_pose"][:3], float)
            self._target = np.array([*obs["target_xy"], float(self._cube[2])])
        t = self._step
        self._step += 1
        grasp_end = APPROACH_STEPS + DESCEND_STEPS + CLOSE_STEPS
        lift_end = grasp_end + LIFT_STEPS
        carry_end = lift_end + CARRY_STEPS
        lower_end = carry_end + LOWER_STEPS
        release_end = lower_end + RELEASE_STEPS
        pick = grasp_point(self._cube, GRASP_Z)
        place = grasp_point(self._target, GRASP_Z)
        if t < APPROACH_STEPS:
            target, grip = grasp_point(self._cube, HOVER_Z), GRIPPER_OPEN
        elif t < APPROACH_STEPS + DESCEND_STEPS:
            frac = (t - APPROACH_STEPS + 1) / DESCEND_STEPS
            target, grip = grasp_point(self._cube, HOVER_Z + frac * (GRASP_Z - HOVER_Z)), GRIPPER_OPEN
        elif t < grasp_end:
            target, grip = pick, GRIPPER_CLOSED
        elif t < lift_end:
            frac = (t - grasp_end + 1) / LIFT_STEPS
            target, grip = pick + frac * (np.array([pick[0], pick[1], LIFT_Z]) - pick), GRIPPER_CLOSED
        elif t < carry_end:
            frac = (t - lift_end + 1) / CARRY_STEPS
            above, start = np.array([place[0], place[1], LIFT_Z]), np.array([pick[0], pick[1], LIFT_Z])
            target, grip = start + frac * (above - start), GRIPPER_CLOSED
        elif t < lower_end:
            frac = (t - carry_end + 1) / LOWER_STEPS
            target, grip = np.array([place[0], place[1], LIFT_Z + frac * (PLACE_Z - LIFT_Z)]), GRIPPER_CLOSED
        elif t < release_end:
            target, grip = place, GRIPPER_OPEN
        else:
            frac = min((t - release_end + 1) / RETREAT_STEPS, 1.0)
            target, grip = np.array([place[0], place[1], PLACE_Z + frac * (LIFT_Z - PLACE_Z)]), GRIPPER_OPEN
        q = self._arm.track(target, 8)
        q[5] = grip
        return q
