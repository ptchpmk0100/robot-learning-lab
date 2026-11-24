"""A2 (ROADMAP path A level 2): numbers about HOW a policy lifts, not only whether it does.

From one recorded episode (joint positions, cube pose, gripper position, lift height and commands after every control step):
- `min_grasp_distance_m`: the closest the gripper frame comes to the grasp point of the cube (teleop_il.expert.grasp_point, at the cube's
  position of the same step), over the episode.
- `time_to_lift_s`: seconds until the cube's lowest point is first above the lift threshold (5 cm, the success threshold), None if never.
- `grasp_slips`: how many times the cube was up at least 20 mm and then fell below 10 mm. Only the cube's height is watched, so a cube knocked up and
  back down counts too: the name says more than the metric knows.
- `joint_limit_hits`: control steps in which any of the five arm joints is within 1e-3 rad of its true range (`limit_hit_joints` names them).
- `smoothness_rad_per_step2`: root mean square of the second difference of the five arm joint positions (0 for straight-line motion).
The thresholds are fixed here, not chosen from trials.

    env -u PYTHONPATH uv run python -m rll.progress_metrics run      # expert, state policy v2, do-nothing and random on the 100 development v2 seeds
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from teleop_il.controller import GripperController
from teleop_il.env import CONTROL_DT, Env
from teleop_il.expert import ExpertPolicy, grasp_point
from teleop_il.policy_v2 import OnnxPolicyV2, PolicyV2

from rll import browser_parity as bp
from rll.limits import N_ARM, Limits
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

METRIC_SEEDS = DEV_V2
LIFT_THRESHOLD_M = 0.05             # the environment's success threshold
SLIP_UP_M, SLIP_DOWN_M = 0.020, 0.010
LIMIT_TOLERANCE_RAD = 1e-3
ARM_JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
MAX_STEPS = 300
EXPERT_GATE = 0.9                   # A1's gate: the expert lifts at least 90 of 100
NULL_RANDOM_MAX_PER_100 = 2         # random lifts at most 2 of 100; do-nothing lifts none


@dataclass(frozen=True)
class Trace:
    joints: np.ndarray              # (T, 6) after each control step
    cube_pose: np.ndarray           # (T, 7)
    ee: np.ndarray                  # (T, 3) gripper frame
    lift_height: np.ndarray         # (T,)
    command: np.ndarray             # (T, 6) the action given at that step
    dt: float


def record_episode(env: Env, policy, seed: int, max_steps: int = MAX_STEPS) -> tuple[Trace, bool]:
    """The harness's loop for one seed (stop at success), keeping every step. Success is read from simulator state."""
    ctrl = GripperController()
    obs = env.reset(seed)
    policy.reset()
    joints, cube, ee, lift, command = [], [], [], [], []
    for _ in range(max_steps):
        action = np.asarray(policy(obs), float)
        obs = env.step(action)
        joints.append(np.asarray(obs["joint_pos"], float))
        cube.append(np.asarray(obs["cube_pose"], float))
        ee.append(np.asarray(ctrl.gripper_position(joints[-1]), float))
        lift.append(env.lift_height())
        command.append(action)
        if env.success():
            break
    return Trace(np.array(joints), np.array(cube), np.array(ee), np.array(lift), np.array(command), CONTROL_DT), bool(env.success())


def metrics(trace: Trace, low, high) -> dict:
    steps = len(trace.lift_height)
    distance = [float(np.linalg.norm(trace.ee[t] - grasp_point(trace.cube_pose[t, :3]))) for t in range(steps)]
    above = np.flatnonzero(trace.lift_height > LIFT_THRESHOLD_M)
    slips, up = 0, False
    for h in trace.lift_height:
        if not up and h >= SLIP_UP_M:
            up = True
        elif up and h < SLIP_DOWN_M:
            up, slips = False, slips + 1
    arm = trace.joints[:, :N_ARM]
    lo, hi = np.asarray(low[:N_ARM], float), np.asarray(high[:N_ARM], float)
    joint_at_limit = (arm <= lo + LIMIT_TOLERANCE_RAD) | (arm >= hi - LIMIT_TOLERANCE_RAD)
    at_limit = joint_at_limit.any(axis=1)
    smooth = None
    if steps >= 3:
        second = arm[2:] - 2 * arm[1:-1] + arm[:-2]
        smooth = float(math.sqrt(float((second ** 2).sum()) / second.size))
    return {"steps": steps, "min_grasp_distance_m": min(distance), "time_to_lift_s": None if above.size == 0 else float((above[0] + 1) * trace.dt),
            "grasp_slips": slips, "joint_limit_hits": int(at_limit.sum()),
            "limit_hit_joints": [ARM_JOINT_NAMES[j] for j in range(N_ARM) if joint_at_limit[:, j].any()], "smoothness_rad_per_step2": smooth}


def _policies():
    info = json.loads((bp.POLICY_FOLDER / "run.json").read_text())
    net = OnnxPolicyV2(bp.POLICY_FOLDER / "policy.onnx")
    return {"expert": ExpertPolicy, "policy_v2": lambda: PolicyV2(net.actions, m=float(info["m"]), execute=info["execute"]),
            "do_nothing": bp.make_hold, "random": bp.make_random}


def _fmt(value, scale=1.0, digits=2) -> str:
    return "-" if value is None else f"{value * scale:.{digits}f}"


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def run(seeds, runs_dir: Path) -> tuple[Path, list[str], dict]:
    env, limits = Env(), Limits.default()
    low, high = limits.low, limits.high
    results, problems = {}, []
    for name, make in _policies().items():
        rows = []
        for seed in seeds:
            trace, success = record_episode(env, make(), seed)
            rows.append({"seed": int(seed), "success": success, **metrics(trace, low, high)})
        results[name] = rows
    n = len(seeds)
    for name, rows in results.items():
        for r in rows:
            if r["success"] and r["time_to_lift_s"] is None:
                problems.append(f"{name} seed {r['seed']}: the harness says success but the metrics never saw a lift")
    for r in results["do_nothing"]:
        if r["time_to_lift_s"] is not None:
            problems.append(f"do-nothing seed {r['seed']}: the metrics report a lift")
    lifts = {name: sum(r["success"] for r in rows) for name, rows in results.items()}
    if lifts["expert"] < math.ceil(EXPERT_GATE * n):
        problems.append(f"expert lifted {lifts['expert']} of {n}, below the gate {math.ceil(EXPERT_GATE * n)}")
    if lifts["do_nothing"] > 0:
        problems.append(f"do-nothing lifted {lifts['do_nothing']} of {n}")
    allowed = math.ceil(NULL_RANDOM_MAX_PER_100 * n / 100)
    if lifts["random"] > allowed:
        problems.append(f"random lifted {lifts['random']} of {n} (allowed {allowed})")
    folder = new_run_folder(runs_dir, "progress-metrics")
    (folder / "results.json").write_text(json.dumps({"seeds": [int(s) for s in seeds], "policies": results, "lifts": lifts, "problems": problems}, indent=1))
    return folder, problems, results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rll.progress_metrics")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--seeds", type=int, default=len(METRIC_SEEDS), help="the first N development v2 seeds")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        folder, problems, results = run(METRIC_SEEDS[:args.seeds], args.runs)
    except (OSError, ValueError, KeyError) as e:
        print(f"FAIL: cannot run the policies: {e!r}")
        return 1
    label = {"expert": "expert", "policy_v2": "policy v2", "do_nothing": "do-nothing", "random": "random"}
    print(f"{'policy':<11}{'lifts':>8}{'min dist mm':>13}{'time to lift s':>16}{'slips':>7}{'limit hits':>12}{'smoothness':>12}")
    for name, rows in results.items():
        lifts = sum(r["success"] for r in rows)
        print(f"{label[name]:<11}{f'{lifts}/{len(rows)}':>8}{_fmt(_mean([r['min_grasp_distance_m'] for r in rows]), 1000, 1):>13}"
              f"{_fmt(_mean([r['time_to_lift_s'] for r in rows])):>16}{_fmt(_mean([r['grasp_slips'] for r in rows])):>7}"
              f"{_fmt(_mean([r['joint_limit_hits'] for r in rows]), 1, 1):>12}{_fmt(_mean([r['smoothness_rad_per_step2'] for r in rows]), 1, 4):>12}")
    for name, rows in results.items():
        joints = sorted({j for r in rows for j in r["limit_hit_joints"]})
        print(f"{label[name]}: joints at a limit in some step: {', '.join(joints) or 'none'}")
    print(f"results: {folder}")
    if problems:
        print("FAIL: " + "; ".join(problems[:10]))
        return 1
    print("PASS: the metrics agree with the harness on every episode, the expert gate and the null checks hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
