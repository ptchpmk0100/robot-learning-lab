"""Home-aware controller and scripted expert for the sorting workcell."""
from __future__ import annotations

import argparse
import math
import sys

import mujoco
import numpy as np
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN, ArmController, _align_axis_down

from rll.seeds import SORT_DEV_SEEDS, SORT_TUNE_SEEDS
from rll.sort_scene import EPISODE_STEPS, SORT_HOME, TRAYS, SortEnv

HOVER_Z = 0.12
GRASP_Z = 0.025
JAW_OFFSET = 0.010
EDGE_JAW_OFFSET = 0.006
APPROACH_STEPS = 45
DESCEND_STEPS = 40
CLOSE_STEPS = 30
LIFT_STEPS = 35
CARRY_STEPS = 70
LOWER_STEPS = 45
RELEASE_STEPS = 20
RETREAT_STEPS = 35
CARRY_BEND_X = 0.20                  # a straight carry ran at the edge of reach and the cube slipped out (tune seeds)


class SortArmController(ArmController):
    """Differential IK whose home and orientation reference match the sorting arm."""

    def __init__(self, orientation_cost: float = 0.02) -> None:
        super().__init__(orientation_cost=orientation_cost)
        self._home_q = np.array(SORT_HOME)
        data = mujoco.MjData(self._model)
        data.qpos[:] = self._home_q
        mujoco.mj_forward(self._model, data)
        site = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._home_position = data.site_xpos[site].copy()
        self._home_rotation = _align_axis_down(data.site_xmat[site].reshape(3, 3).copy())
        self._home_yaw = math.atan2(self._home_position[1], self._home_position[0])
        self.reset()


def grasp_point(cube_xyz, z: float = GRASP_Z) -> np.ndarray:
    """Return the flipped-jaw gripper-frame target for a cube centre."""
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    yaw = math.atan2(cy, cx)
    closing_axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    jaw_offset = EDGE_JAW_OFFSET if cx > 0.28 else JAW_OFFSET
    offset = jaw_offset * closing_axis
    return np.array([cx + offset[0], cy + offset[1], z])


class SortExpert:
    """Observation-only scripted sorting policy."""

    def __init__(self) -> None:
        self._arm = SortArmController()
        self.reset()

    def reset(self) -> None:
        self._arm.reset()
        self._step = 0
        self._cube = None
        self._target = None

    def __call__(self, obs):
        if self._cube is None:
            self._cube = np.array(obs["cube_pose"][:3], float)
            self._target = np.array([*TRAYS[obs["target_tray"]].center_xy, self._cube[2]])
        t = self._step
        self._step += 1
        grasp_end = APPROACH_STEPS + DESCEND_STEPS + CLOSE_STEPS
        lift_end = grasp_end + LIFT_STEPS
        carry_end = lift_end + CARRY_STEPS
        lower_end = carry_end + LOWER_STEPS
        release_end = lower_end + RELEASE_STEPS
        pick = grasp_point(self._cube)
        place = grasp_point(self._target)
        if t < APPROACH_STEPS:
            target, grip = grasp_point(self._cube, HOVER_Z), GRIPPER_OPEN
        elif t < APPROACH_STEPS + DESCEND_STEPS:
            fraction = (t - APPROACH_STEPS + 1) / DESCEND_STEPS
            target = grasp_point(self._cube, HOVER_Z + fraction * (GRASP_Z - HOVER_Z))
            grip = GRIPPER_OPEN
        elif t < grasp_end:
            target, grip = pick, GRIPPER_CLOSED
        elif t < lift_end:
            fraction = (t - grasp_end + 1) / LIFT_STEPS
            target = pick + fraction * (np.array([pick[0], pick[1], HOVER_Z]) - pick)
            grip = GRIPPER_CLOSED
        elif t < carry_end:
            fraction = (t - lift_end + 1) / CARRY_STEPS
            start = np.array([pick[0], pick[1], HOVER_Z])
            above = np.array([place[0], place[1], HOVER_Z])
            target, grip = start + fraction * (above - start), GRIPPER_CLOSED
            if CARRY_BEND_X is not None:           # quadratic curve, its control point pulled towards the base
                control = np.array([min(CARRY_BEND_X, start[0], above[0]), (start[1] + above[1]) / 2, HOVER_Z])
                target = (1 - fraction) ** 2 * start + 2 * fraction * (1 - fraction) * control + fraction ** 2 * above
        elif t < lower_end:
            fraction = (t - carry_end + 1) / LOWER_STEPS
            target = np.array([place[0], place[1], HOVER_Z + fraction * (GRASP_Z - HOVER_Z)])
            grip = GRIPPER_CLOSED
        elif t < release_end:
            target, grip = place, GRIPPER_OPEN
        else:
            fraction = min((t - release_end + 1) / RETREAT_STEPS, 1.0)
            target = np.array([place[0], place[1], GRASP_Z + fraction * (HOVER_Z - GRASP_Z)])
            grip = GRIPPER_OPEN
        action = self._arm.track(target, 8)
        action[5] = grip
        return action


def check(seeds, minimum: int = 90) -> int:
    """Score every named tray and return zero only when each clears ``minimum``."""
    env = SortEnv()
    expert = SortExpert()
    counts = {}
    longest = 0
    for tray in TRAYS:
        successes = 0
        for seed in seeds:
            obs = env.reset(seed, tray=tray)
            expert.reset()
            for step in range(1, EPISODE_STEPS + 1):
                obs = env.step(expert(obs))
                if env.success():
                    successes += 1
                    longest = max(longest, step)
                    break
        counts[tray] = successes
        print(f"{tray}: {successes}/{len(seeds)}")
    print(f"longest successful episode: {longest} steps")
    passed = all(successes * 100 >= minimum * len(seeds) for successes in counts.values())
    print(f"minimum {minimum}%: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    checker = subparsers.add_parser("check")
    checker.add_argument("--seeds", choices=("tune", "dev"), default="dev")
    checker.add_argument("--min", type=int, default=90, dest="minimum")
    args = parser.parse_args(argv)
    seeds = SORT_TUNE_SEEDS if args.seeds == "tune" else SORT_DEV_SEEDS
    return check(seeds, args.minimum)


if __name__ == "__main__":
    sys.exit(main())
