"""P1 / E level 5: a Kalman filter that keeps track of the cube while the camera cannot see it.

Scenario: a scripted expert lifts the cube (foundation `Env`, dev seeds). The camera gives the cube's position with noise every control
step (20 Hz) except during a 1 s occlusion that starts when the cube first rises. The filter also has the arm's own state: while the
jaws are commanded closed the cube hangs a known offset below the gripper (forward kinematics), which is a second, noisier measurement.
The filter never reads the true cube pose: the truth places the occlusion window and scores the estimate.

Modes: `fused` (camera and gripper), `camera` (camera only, constant velocity), `hold` (last camera measurement). The check: the fused
error stays under BUDGET_M at every step of the occlusion on every seed; the other two are controls that must exceed it on more than half
the seeds (else the scenario would not test fusion), and the PASS line prints on how many each does.

The noise levels, the offset, the process noise and the budget were fixed in the plan before the first scored run and not changed after it.
That does not mean no scored seed informed them: the held offset came from a probe on seed 20000, one of the scored seeds, and was later
checked on training seeds 0-9 (`scripts/held_offset_probe.py`: mean 8.7 mm below the gripper, range 6.7 to 10.9). CAMERA_SIGMA is not E1's measured error.

    env -u PYTHONPATH uv run python -m rll.cube_tracking run          # writes runs/<stamp>-cube-tracking, prints PASS or FAIL, exit 0 or 1
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from teleop_il.controller import GripperController
from teleop_il.env import CONTROL_DT, CUBE_HALF, Env
from teleop_il.evaluation import DEV_SEEDS
from teleop_il.expert import ExpertPolicy
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN

from rll import kalman
from rll.run_folder import new_run_folder

TRACK_SEEDS = tuple(DEV_SEEDS)
CAMERA_SIGMA = 0.003                         # m per axis, assumed
PROPRIO_SIGMA = 0.005                        # m per axis: the held offset varied 7-12 mm in the seed-20000 probe (plan), 6.7-10.9 mm below
                                             # the gripper on training seeds 0-9 (scripts/held_offset_probe.py), plus forward-kinematics error
HELD_OFFSET = np.array([0.0, 0.0, -0.010])   # held cube's centre relative to the gripper frame
PROCESS_Q = 1.0                              # m^2/s^3 white-noise-acceleration density of the constant-velocity model
VELOCITY_SIGMA0 = 0.05                       # m/s: the cube starts at rest
OCCLUSION_STEPS = 20                         # 1 s at 20 Hz
RISE_M = 0.002                               # the occlusion starts when the cube centre is this far above its resting height
BUDGET_M = 0.010
MODES = ("fused", "camera", "hold")
_CLOSED_BELOW = (GRIPPER_OPEN + GRIPPER_CLOSED) / 2


@dataclass(frozen=True)
class Scenario:
    seed: int
    truth: np.ndarray            # (T, 3) cube centre after each control step
    ee: np.ndarray               # (T, 3) gripper frame from the joint readings
    closed: np.ndarray           # (T,) the gripper command is closed
    occlusion: slice
    success: bool


@dataclass(frozen=True)
class Track:
    estimate: np.ndarray         # (T, 3)
    error: np.ndarray            # (T,) Euclidean distance to the truth
    nees: np.ndarray             # (T,) fused only (nan otherwise)


def replace_truth(sc: Scenario, truth: np.ndarray) -> Scenario:
    return replace(sc, truth=truth)


def lift_scenario(seed: int, env: Env | None = None) -> Scenario:
    env = env or Env()
    pol, ctrl = ExpertPolicy(), GripperController()
    obs = env.reset(seed)
    pol.reset()
    truth, ee, closed = [], [], []
    for _ in range(300):
        action = pol(obs)
        obs = env.step(action)
        truth.append(np.array(obs["cube_pose"][:3], float))
        ee.append(np.asarray(ctrl.gripper_position(obs["joint_pos"]), float))
        closed.append(bool(action[5] < _CLOSED_BELOW))
        if env.success():
            break
    truth = np.array(truth)
    risen = np.flatnonzero(truth[:, 2] > CUBE_HALF + RISE_M)
    if not env.success() or risen.size == 0 or risen[0] + OCCLUSION_STEPS > len(truth):
        raise RuntimeError(f"seed {seed}: the expert lift did not leave room for a {OCCLUSION_STEPS}-step occlusion after the rise")
    return Scenario(seed, truth, np.array(ee), np.array(closed), slice(int(risen[0]), int(risen[0]) + OCCLUSION_STEPS), bool(env.success()))


def measurements(seed: int, steps: int) -> np.ndarray:
    """The camera's noise, (steps, 3), the same for every mode of one seed."""
    return np.random.default_rng(seed).normal(0.0, CAMERA_SIGMA, (steps, 3))


def track(sc: Scenario, mode: str, seed: int) -> Track:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    steps = len(sc.truth)
    noise = measurements(seed, steps)
    seen = np.ones(steps, bool)
    seen[sc.occlusion] = False
    camera = np.where(seen[:, None], sc.truth + noise, np.nan)             # nan: no picture of the cube this step
    if mode == "hold":
        last = np.maximum.accumulate(np.where(seen, np.arange(steps), 0))
        estimate = camera[last]
        return Track(estimate, np.linalg.norm(estimate - sc.truth, axis=1), np.full(steps, np.nan))
    f, q = kalman.constant_velocity(CONTROL_DT, PROCESS_Q)
    h, r_cam = kalman.position_measurement(CAMERA_SIGMA)
    _, r_prop = kalman.position_measurement(PROPRIO_SIGMA)
    p0 = np.diag([CAMERA_SIGMA ** 2] * 3 + [VELOCITY_SIGMA0 ** 2] * 3)
    filt = kalman.KalmanFilter(np.concatenate([camera[0], np.zeros(3)]), p0)
    estimate, nees = np.zeros((steps, 3)), np.full(steps, np.nan)
    for t in range(steps):
        if t > 0:
            filt.predict(f, q)
            if seen[t]:
                filt.update(camera[t], h, r_cam)
        if mode == "fused" and sc.closed[t]:
            filt.update(sc.ee[t] + HELD_OFFSET, h, r_prop)
        estimate[t] = filt.x[:3]
        if mode == "fused":
            nees[t] = kalman.nees(sc.truth[t] - filt.x[:3], filt.P[:3, :3])
    return Track(estimate, np.linalg.norm(estimate - sc.truth, axis=1), nees)


def run(seeds, runs_dir: Path, budget_m: float = BUDGET_M) -> tuple[Path, list[str]]:
    env = Env()
    episodes, problems = [], []
    for seed in seeds:
        sc = lift_scenario(seed, env)
        row = {"seed": seed, "occlusion": [sc.occlusion.start, sc.occlusion.stop], "steps": len(sc.truth)}
        for mode in MODES:
            tr = track(sc, mode, seed)
            row[f"{mode}_max_error_m"] = float(tr.error[sc.occlusion].max())
            if mode == "fused":
                row["fused_mean_nees"] = float(np.nanmean(tr.nees))
        episodes.append(row)
        if row["fused_max_error_m"] >= budget_m:
            problems.append(f"seed {seed}: fused error {row['fused_max_error_m']:.4f} m reaches the budget {budget_m} m in the occlusion")
    n = len(episodes)
    for mode in ("camera", "hold"):
        over = sum(e[f"{mode}_max_error_m"] > budget_m for e in episodes)
        if over <= n / 2:
            problems.append(f"control {mode} exceeds the budget on only {over} of {n} seeds: the scenario does not test fusion")
    folder = new_run_folder(runs_dir, "cube-tracking")
    (folder / "results.json").write_text(json.dumps({
        "budget_m": budget_m, "camera_sigma_m": CAMERA_SIGMA, "proprio_sigma_m": PROPRIO_SIGMA, "held_offset_m": HELD_OFFSET.tolist(),
        "process_q": PROCESS_Q, "occlusion_steps": OCCLUSION_STEPS, "episodes": episodes, "problems": problems}, indent=1))
    return folder, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rll.cube_tracking")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--seeds", type=int, default=len(TRACK_SEEDS), help="the first N development seeds")
    p.add_argument("--budget-m", type=float, default=BUDGET_M)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    folder, problems = run(TRACK_SEEDS[:args.seeds], args.runs, args.budget_m)
    res = json.loads((folder / "results.json").read_text())["episodes"]
    for mode in MODES:
        worst = max(e[f"{mode}_max_error_m"] for e in res)
        print(f"{mode}: worst error in the occlusion {worst * 1000:.2f} mm over {len(res)} seeds")
    print(f"results: {folder}")
    if problems:
        print("FAIL: " + "; ".join(problems[:10]))
        return 1
    over = {mode: sum(e[f"{mode}_max_error_m"] > args.budget_m for e in res) for mode in ("camera", "hold")}
    print(f"PASS: the fused estimate stays under {args.budget_m * 1000:.0f} mm through the occlusion on every seed; the controls must exceed it "
          f"on more than half the seeds: camera-only exceeds it on {over['camera']} of {len(res)} seeds, hold on {over['hold']} of {len(res)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
