"""Home-aware controller and scripted expert for the sorting workcell."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from teleop_il.evaluation import HoldPolicy, RandomPolicy
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN, ArmController, _align_axis_down

from rll.gate import null_verdict
from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEV_SEEDS, SORT_TUNE_SEEDS
from rll.sort_scene import CUBE_HALF, EPISODE_STEPS, SORT_HOME, TRAYS, SortEnv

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

REACTIVE_APPROACH_STEP_M = 0.012
REACTIVE_VERTICAL_STEP_M = 0.005
REACTIVE_LIFT_STEP_M = 0.003
REACTIVE_HOVER_XY_TOLERANCE_M = 0.006
REACTIVE_PICK_TOLERANCE_M = 0.0075
REACTIVE_GRASP_RETRIES = 2


class SortArmController(ArmController):
    """Differential IK whose home and orientation reference match the sorting arm."""

    def __init__(self, orientation_cost: float = 0.02) -> None:
        super().__init__(orientation_cost=orientation_cost)
        self._home_q = np.array(SORT_HOME)
        data = mujoco.MjData(self._model)
        data.qpos[:] = self._home_q
        mujoco.mj_forward(self._model, data)
        self._gripper_site = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._home_position = data.site_xpos[self._gripper_site].copy()
        self._home_rotation = _align_axis_down(data.site_xmat[self._gripper_site].reshape(3, 3).copy())
        self._home_yaw = math.atan2(self._home_position[1], self._home_position[0])
        self.reset()

    def set_joints(self, joints) -> None:
        self._cfg.update(q=np.asarray(joints, dtype=float))

    def measured_position(self, data: mujoco.MjData, joints) -> np.ndarray:
        """Find the measured gripper frame while preserving the IK warm start."""
        data.qpos[:] = joints
        mujoco.mj_kinematics(self._model, data)
        return data.site_xpos[self._gripper_site]


def grasp_point(cube_xyz, z: float = GRASP_Z) -> np.ndarray:
    """Return the flipped-jaw gripper-frame target for a cube centre."""
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    yaw = math.atan2(cy, cx)
    closing_axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    jaw_offset = EDGE_JAW_OFFSET if cx > 0.28 else JAW_OFFSET
    offset = jaw_offset * closing_axis
    return np.array([cx + offset[0], cy + offset[1], z])


def action_noise(seed: int, noise_mm: float):
    """Yield independent Cartesian target offsets in metres, reproducible per episode."""
    rng = np.random.default_rng(seed)
    while True:
        yield rng.normal(0, noise_mm / 1000, size=3)


def _step_towards(position: np.ndarray, goal: np.ndarray, limit: float) -> np.ndarray:
    delta = goal - position
    distance = np.linalg.norm(delta)
    return goal if distance <= limit else position + (limit / distance) * delta


def _carry_point(start: np.ndarray, above: np.ndarray, fraction: float) -> np.ndarray:
    if CARRY_BEND_X is None:
        return start + fraction * (above - start)
    control = np.array([min(CARRY_BEND_X, start[0], above[0]), (start[1] + above[1]) / 2, HOVER_Z])
    return (1 - fraction) ** 2 * start + 2 * fraction * (1 - fraction) * control + fraction ** 2 * above


class SortExpert:
    """Observation-only scripted sorting policy."""

    def __init__(self, *, closed_loop: bool = False, reactive: bool = False) -> None:
        self._arm = SortArmController()
        self._closed_loop = closed_loop
        self._measured = mujoco.MjData(self._arm._model) if reactive else None
        self.reset()

    def reset(self) -> None:
        self._arm.reset()
        self._step = 0
        self._cube = None
        self._target = None
        self._phase = "approach"
        self._phase_steps = 0
        self._last_gripper = GRIPPER_OPEN
        self._grasp_retries = 0

    def _waypoint(self, obs):
        approach, descend, close, lift, carry, lower, release, retreat = (
            (22, 26, 18, 23, 45, 30, 12, 22) if self._closed_loop
            else (APPROACH_STEPS, DESCEND_STEPS, CLOSE_STEPS, LIFT_STEPS,
                  CARRY_STEPS, LOWER_STEPS, RELEASE_STEPS, RETREAT_STEPS)
        )
        descend_end = approach + descend
        grasp_end = descend_end + close
        lift_end = grasp_end + lift
        carry_end = lift_end + carry
        lower_end = carry_end + lower
        release_end = lower_end + release
        if self._closed_loop and lift_end <= self._step < carry_end and obs["cube_pose"][2] < 0.045:
            # The cube failed to lift or slipped during transport. Approach it again from above.
            self._cube = None
            self._step = 0
        if self._cube is None:
            self._cube = np.array(obs["cube_pose"][:3], float)
            self._target = np.array([*TRAYS[obs["target_tray"]].center_xy, self._cube[2]])
        t = self._step
        self._step += 1
        pick = grasp_point(self._cube)
        place = grasp_point(self._target)
        if t < approach:
            target, grip = grasp_point(self._cube, HOVER_Z), GRIPPER_OPEN
        elif t < descend_end:
            fraction = (t - approach + 1) / descend
            target = grasp_point(self._cube, HOVER_Z + fraction * (GRASP_Z - HOVER_Z))
            grip = GRIPPER_OPEN
        elif t < grasp_end:
            target, grip = pick, GRIPPER_CLOSED
        elif t < lift_end:
            fraction = (t - grasp_end + 1) / lift
            target = pick + fraction * (np.array([pick[0], pick[1], HOVER_Z]) - pick)
            grip = GRIPPER_CLOSED
        elif t < carry_end:
            fraction = (t - lift_end + 1) / carry
            start = np.array([pick[0], pick[1], HOVER_Z])
            above = np.array([place[0], place[1], HOVER_Z])
            target, grip = _carry_point(start, above, fraction), GRIPPER_CLOSED
        elif t < lower_end:
            fraction = (t - carry_end + 1) / lower
            target = np.array([place[0], place[1], HOVER_Z + fraction * (GRASP_Z - HOVER_Z)])
            grip = GRIPPER_CLOSED
        elif t < release_end:
            target, grip = place, GRIPPER_OPEN
        else:
            fraction = min((t - release_end + 1) / retreat, 1.0)
            target = np.array([place[0], place[1], GRASP_Z + fraction * (HOVER_Z - GRASP_Z)])
            grip = GRIPPER_OPEN
        return target, grip

    def _reactive_waypoint(self, obs, measured: mujoco.MjData):
        cube = np.asarray(obs["cube_pose"][:3])
        tray = TRAYS[obs["target_tray"]]
        joints = obs["joint_pos"]
        hand = self._arm.measured_position(measured, joints)
        gripper = joints[5]
        phase = self._phase
        steps = self._phase_steps

        at_hover_height = hand[2] >= HOVER_Z - 0.004
        lift_finished = phase == "lift" and (at_hover_height or steps >= LIFT_STEPS)
        lost_cube = cube[2] < 0.045 and (lift_finished or phase == "carry")
        if lost_cube and self._grasp_retries < REACTIVE_GRASP_RETRIES:
            phase, steps = "approach", 0
            self._grasp_retries += 1
            self._cube = None
        if self._cube is None:
            self._cube = cube.copy()
        # A higher retry can clear the lip when picking a cube near the source tray wall.
        pick = grasp_point(self._cube, GRASP_Z + self._grasp_retries * 0.005)
        hover = grasp_point(self._cube, HOVER_Z)
        place = grasp_point(tray.center_xy)
        above = grasp_point(tray.center_xy, HOVER_Z)
        cube_to_tray = np.linalg.norm(cube[:2] - tray.center_xy)

        # A grasped cube can stop the jaws short of the joint limit.
        grasp_closed = gripper < 0.7 and abs(gripper - self._last_gripper) < 0.01
        self._last_gripper = gripper
        if phase == "approach" and (
            (np.linalg.norm(hand[:2] - hover[:2]) <= REACTIVE_HOVER_XY_TOLERANCE_M and gripper >= 1.0)
            or steps >= APPROACH_STEPS
        ):
            phase = "descend"
        elif phase == "descend" and (
            np.linalg.norm(hand - pick) <= REACTIVE_PICK_TOLERANCE_M or steps >= DESCEND_STEPS
        ):
            phase = "close"
        elif phase == "close" and (grasp_closed or steps >= CLOSE_STEPS):
            phase = "lift"
        elif phase == "lift" and ((cube[2] > 0.06 and at_hover_height) or steps >= LIFT_STEPS):
            phase = "carry"
        elif phase == "carry" and (
            (cube_to_tray <= 0.012 and np.linalg.norm(hand - above) <= 0.012) or steps >= CARRY_STEPS
        ):
            phase = "lower"
        elif phase == "lower" and (
            (cube_to_tray <= 0.02 and cube[2] <= tray.floor_top + CUBE_HALF + 0.008) or steps >= LOWER_STEPS
        ):
            phase = "release"
        elif phase == "release" and (gripper >= 1.0 or steps >= RELEASE_STEPS):
            phase = "retreat"
        if phase != self._phase:
            self._phase = phase
            steps = 0
        self._phase_steps = steps + 1

        if phase == "approach":
            return _step_towards(hand, hover, REACTIVE_APPROACH_STEP_M), GRIPPER_OPEN
        if phase == "descend":
            return _step_towards(hand, pick, REACTIVE_VERTICAL_STEP_M), GRIPPER_OPEN
        if phase == "close":
            return pick, GRIPPER_CLOSED
        if phase == "lift":
            return _step_towards(hand, hover, REACTIVE_LIFT_STEP_M), GRIPPER_CLOSED
        if phase == "carry":
            return _carry_point(hover, above, (steps + 1) / CARRY_STEPS), GRIPPER_CLOSED
        if phase == "lower":
            return _step_towards(hand, place, REACTIVE_VERTICAL_STEP_M), GRIPPER_CLOSED
        if phase == "release":
            return place, GRIPPER_OPEN
        return _step_towards(hand, above, REACTIVE_VERTICAL_STEP_M), GRIPPER_OPEN

    def __call__(self, obs):
        clean, _ = self.actions(obs)
        return clean

    def actions(self, obs, offset: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return the clean label and the action to execute for the same observation."""
        target, grip = (self._waypoint(obs) if self._measured is None
                        else self._reactive_waypoint(obs, self._measured))
        if self._closed_loop:
            self._arm.set_joints(obs["joint_pos"])
        start = self._arm._cfg.q.copy() if offset is not None else None
        iterations = 12 if self._closed_loop else 8
        clean = self._arm.track(target, iterations)
        if start is None:
            executed = clean
        else:
            self._arm.set_joints(start)
            executed = self._arm.track(target + offset, iterations)
            if not self._closed_loop:
                self._arm.set_joints(clean)
        clean[5] = grip
        executed[5] = grip
        return clean, executed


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


def _trial(env, seed, policy, noise_mm=0):
    obs = env.reset(seed)
    policy.reset()
    noise = action_noise(seed, noise_mm)
    pick = None
    measure_pick = isinstance(policy, SortExpert) and not noise_mm
    for _ in range(EPISODE_STEPS):
        if noise_mm:
            _, action = policy.actions(obs, next(noise))
        else:
            action = policy(obs)
        if measure_pick and pick is None and action[5] == GRIPPER_CLOSED:
            pick = policy._arm.position()
        obs = env.step(action)
        if env.success():
            break
    return bool(env.success()), pick


def check_closed_loop(runs_dir: Path, count: int) -> int:
    """Compare experts and null controls on tune seeds without rendering."""
    started = time.monotonic()
    folder = new_run_folder(runs_dir, "sort-expert-closed-loop")
    env = SortEnv()
    hold = HoldPolicy()
    random = RandomPolicy(*env.action_bounds)
    hold_count = sum(_trial(env, seed, hold)[0] for seed in SORT_TUNE_SEEDS)
    random_count = sum(_trial(env, seed, random)[0] for seed in SORT_TUNE_SEEDS)
    n_null = len(SORT_TUNE_SEEDS)
    print(f"do-nothing {hold_count}/{n_null}, random {random_count}/{n_null}", flush=True)

    open_loop = SortExpert()
    closed_loop = SortExpert(closed_loop=True)
    cases = []
    for seed in SORT_TUNE_SEEDS[:count]:
        opened, open_pick = _trial(env, seed, open_loop)
        closed, closed_pick = _trial(env, seed, closed_loop)
        noisy, _ = _trial(env, seed, closed_loop, 5)
        cases.append({
            "seed": seed, "tray": env.target_tray, "open_loop": opened,
            "closed_loop": closed, "closed_loop_5mm": noisy,
            "pick_distance_mm": float(np.linalg.norm(closed_pick - open_pick) * 1000),
        })
    n = len(cases)
    opened = sum(case["open_loop"] for case in cases)
    closed = sum(case["closed_loop"] for case in cases)
    noisy = sum(case["closed_loop_5mm"] for case in cases)
    pick_distance = max(case["pick_distance_mm"] for case in cases)
    print(f"open loop at 0 mm noise: {opened}/{n}")
    print(f"closed loop at 0 mm noise: {closed}/{n}")
    print(f"closed loop at 5 mm noise: {noisy}/{n}")
    print(f"maximum commanded pick-point difference at 0 mm noise: {pick_distance:.6f} mm")

    is_trial = n < len(SORT_TUNE_SEEDS)
    failures = null_verdict(n_null, hold_count, random_count)
    if is_trial:
        failures.append(f"trial used {n} of {len(SORT_TUNE_SEEDS)} expert seeds")
    if noisy * 100 < 90 * n:
        failures.append("closed loop at 5 mm noise scored below 90%")
    if closed < opened:
        failures.append("closed loop at 0 mm noise scored below open loop")
    if pick_distance > 1:
        failures.append("commanded pick points differed by more than 1 mm")
    (folder / "run.json").write_text(json.dumps({
        "seed_block": "SORT_TUNE_SEEDS", "noise_mm": 5, "null_seed_count": n_null,
        "do_nothing": hold_count, "random": random_count, "open_loop": opened,
        "closed_loop": closed, "closed_loop_5mm": noisy, "max_pick_distance_mm": pick_distance,
        "episodes": cases, "seconds": time.monotonic() - started, "trial": is_trial, "passed": not failures,
    }, indent=2) + "\n")
    print(f"written to {folder}")
    if failures:
        print(f"FAIL: {', '.join(failures)}")
        return 1
    print("PASS: closed-loop sorting acceptance")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    checker = subparsers.add_parser("check")
    checker.add_argument("--seeds", choices=("tune", "dev"), default="dev")
    checker.add_argument("--min", type=int, default=90, dest="minimum")
    closed = subparsers.add_parser("check-closed-loop")
    closed.add_argument("--runs-dir", type=Path, default=Path("runs"))
    closed.add_argument("--count", type=int, choices=(20, len(SORT_TUNE_SEEDS)), default=len(SORT_TUNE_SEEDS),
                        help="number of expert seeds (a reduced count is a trial and cannot pass)")
    args = parser.parse_args(argv)
    if args.command == "check-closed-loop":
        return check_closed_loop(args.runs_dir, args.count)
    seeds = SORT_TUNE_SEEDS if args.seeds == "tune" else SORT_DEV_SEEDS
    return check(seeds, args.minimum)


if __name__ == "__main__":
    sys.exit(main())
