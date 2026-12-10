"""Scripted stack expert (G2a): the place expert's grasp and carry, with the cube lowered onto the red base instead of the
table, then release and retreat.

It reads only the observation (joint positions, green cube pose, base pose), like a policy. As in `rll.place_expert`, the
gripper point that puts the held cube's centre over the base is `grasp_point` evaluated at the base, and the gripper height
at release is the grasp height plus one cube edge (the base's height). Settings were chosen on `rll.seeds.STACK_DEMO_SEEDS`
only.
"""
from __future__ import annotations

import numpy as np
from teleop_il.env import CUBE_HALF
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
CARRY_STEPS = 40                # to travel to above the base
LOWER_STEPS = 25                # to bring the cube onto the base
SETTLE_STEPS = 5                # holding still on the base before opening
RELEASE_STEPS = 12              # jaws opening on the base
RETREAT_STEPS = 25              # raising the open gripper away
STACK_Z = GRASP_Z + 2 * CUBE_HALF + 0.002   # gripper-frame height when the held cube sits on the base (small clearance)


class StackExpert(ExpertPolicy):
    closed = GRIPPER_CLOSED
    retreat = True

    def reset(self) -> None:
        super().reset()
        self._base = None

    def __call__(self, obs):
        if self._cube is None:
            self._cube = np.array(obs["cube_pose"][:3], float)
            self._base = np.array(obs["base_pose"][:3], float)
        t = self._step
        self._step += 1
        grasp_end = APPROACH_STEPS + DESCEND_STEPS + CLOSE_STEPS
        lift_end = grasp_end + LIFT_STEPS
        carry_end = lift_end + CARRY_STEPS
        lower_end = carry_end + LOWER_STEPS
        settle_end = lower_end + SETTLE_STEPS
        release_end = settle_end + RELEASE_STEPS
        pick = grasp_point(self._cube, GRASP_Z)
        place = grasp_point(self._base, STACK_Z)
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
            target, grip = np.array([place[0], place[1], LIFT_Z + frac * (STACK_Z - LIFT_Z)]), GRIPPER_CLOSED
        elif t < settle_end:
            target, grip = place, GRIPPER_CLOSED
        elif t < release_end or not self.retreat:
            target, grip = place, GRIPPER_OPEN
        else:
            frac = min((t - release_end + 1) / RETREAT_STEPS, 1.0)
            target, grip = np.array([place[0], place[1], STACK_Z + frac * (LIFT_Z - STACK_Z)]), GRIPPER_OPEN
        q = self._arm.track(target, 8)
        q[5] = grip
        return q
