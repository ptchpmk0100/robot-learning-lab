"""O2: the state policy in a browser, checked against Python. This module is the Python side.

`fixtures` writes everything the browser side reads, into a new folder under runs/: the full scene and the cube-less
controller model as compiled binary models (`.mjb`: an XML export keeps only 6 significant digits, so the browser
would start from a slightly different robot; found by `test_fixture_model_matches_build_model`), the episodes (seed, cube x, y; the page never reproduces numpy's
RNG), the constants of the Env, the random policy's actions, and what this repository's own Env gives for the
do-nothing and random policies (the Python side of every comparison).

    env -u PYTHONPATH uv run python -m rll.browser_parity fixtures

Seeds: ten development seeds (20000-20009) for the browser-versus-Python comparison and all hundred (20000-20099) for
the null checks. The held-out block is never touched.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import mujoco
from teleop_il import env as teleop_env
from teleop_il.env import CUBE_HALF, HOME_ARM, HOME_GRIPPER, Env, build_model
from teleop_il.evaluation import DEV_SEEDS, MAX_STEPS, HoldPolicy, RandomPolicy

from rll.run_folder import new_run_folder

BROWSER_SEEDS: tuple[int, ...] = tuple(DEV_SEEDS[:10])     # 20000-20009: the browser-versus-Python comparison
NULL_SEEDS: tuple[int, ...] = tuple(DEV_SEEDS)             # 20000-20099: the null checks (do-nothing 0, random at most 2)
REPO = Path(__file__).resolve().parents[2]


def make_hold() -> HoldPolicy:
    return HoldPolicy()


def make_random() -> RandomPolicy:
    return RandomPolicy(*Env().action_bounds, seed=0)


def python_outcome(make_policy, seed: int, env: Env | None = None) -> dict:
    """The evaluation harness's loop for one seed, keeping what a comparison needs (all read from MuJoCo state)."""
    env = Env() if env is None else env
    policy = make_policy()
    obs = env.reset(seed)
    policy.reset()
    steps = 0
    for _ in range(MAX_STEPS):
        obs = env.step(policy(obs))
        steps += 1
        if env.success():
            break
    return {"seed": int(seed), "success": bool(env.success()), "steps": steps, "cube_z": float(env.cube_position()[2]),
            "lift_height": float(env.lift_height()), "cube_pose": [float(v) for v in env.cube_pose()],
            "joint_pos": [float(v) for v in obs["joint_pos"]]}


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_fixtures(runs_dir: Path, seeds=BROWSER_SEEDS, null_seeds=NULL_SEEDS) -> Path:
    folder = new_run_folder(Path(runs_dir), "browser-fixtures")
    (folder / "scene").mkdir()
    for name, with_cube in (("scene.mjb", True), ("ik.mjb", False)):
        mujoco.mj_saveModel(build_model(with_cube), str(folder / "scene" / name), None)
    env = Env()

    def episodes(block):
        out = []
        for seed in block:
            cube = env.reset(seed)["cube_pose"]
            out.append({"seed": int(seed), "x": float(cube[0]), "y": float(cube[1])})
        return out

    constants = {"substeps": env._substeps, "hold_steps": round(teleop_env.LIFT_HOLD_SECONDS / teleop_env.CONTROL_DT),
                 "max_steps": MAX_STEPS, "lift_threshold": teleop_env.LIFT_THRESHOLD, "cube_half": CUBE_HALF,
                 "home": [float(v) for v in env._home], "home_arm": list(HOME_ARM), "home_gripper": HOME_GRIPPER,
                 "ctrl_lo": [float(v) for v in env.action_bounds[0]], "ctrl_hi": [float(v) for v in env.action_bounds[1]]}
    (folder / "episodes.json").write_text(json.dumps({"constants": constants, "episodes": episodes(seeds),
                                                      "null_episodes": episodes(null_seeds)}))
    random_policy = make_random()
    random_policy.reset()
    (folder / "random_actions.json").write_text(json.dumps({"actions": [[float(v) for v in random_policy(None)]
                                                                         for _ in range(MAX_STEPS)]}))
    for name, make in (("python_hold.json", make_hold), ("python_random.json", make_random)):
        (folder / name).write_text(json.dumps({"episodes": [python_outcome(make, s, env) for s in null_seeds]}))
    (folder / "run.json").write_text(json.dumps({"command": "python -m rll.browser_parity fixtures", "git_head": _git_head(),
                                                 "mujoco": mujoco.__version__, "seeds": list(seeds),
                                                 "null_seeds": list(null_seeds)}))
    return folder


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["fixtures"]:
        print("usage: python -m rll.browser_parity fixtures")
        return 2
    folder = write_fixtures(REPO / "runs")
    print(f"fixtures written: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
