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

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
from teleop_il import env as teleop_env
from teleop_il.controller import GripperController
from teleop_il.env import CUBE_HALF, HOME_ARM, HOME_GRIPPER, Env, build_model
from teleop_il.evaluation import DEV_SEEDS, MAX_STEPS, HoldPolicy, RandomPolicy
from teleop_il.policy_v2 import OnnxPolicyV2, PolicyV2

from rll.run_folder import new_run_folder

BROWSER_SEEDS: tuple[int, ...] = tuple(DEV_SEEDS[:10])     # 20000-20009: the browser-versus-Python comparison
NULL_SEEDS: tuple[int, ...] = tuple(DEV_SEEDS)             # 20000-20099: the null checks (do-nothing 0, random at most 2)
REPO = Path(__file__).resolve().parents[2]
POLICY_FOLDER = REPO / "vendor" / "teleop-il" / "models" / "state_policy_v2" / "copies_seed0"   # the pinned policy (G1, decision 1)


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


class _RecordingController(GripperController):
    """The vendor controller, noting every call: what the browser's controller and features are compared with."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict] = []

    def gripper_position(self, joints):
        ee = super().gripper_position(joints)
        self.rows.append({"joints": [float(v) for v in joints], "ee": [float(v) for v in ee]})
        return ee

    def command(self, joints, target, closed):
        out = super().command(joints, target, closed)
        self.rows[-1].update(target=[float(v) for v in target], closed=bool(closed), command=[float(v) for v in out])
        return out


def policy_trace(policy_folder: Path, onnx_file: Path, seeds, env: Env | None = None) -> tuple[list[dict], list[dict]]:
    """Run the pinned policy in Python (ONNX Runtime, temporal ensemble, hysteresis, IK controller) on each seed and keep
    every step: joints, cube pose, gripper position, the 6 network inputs, the network's 20x4 chunk, the blended target,
    the closed flag and the 6 joint targets. Returns (trace per episode, outcome per episode)."""
    env = Env() if env is None else env
    run = json.loads((policy_folder / "run.json").read_text())
    net = OnnxPolicyV2(onnx_file)
    traces, outcomes = [], []
    for seed in seeds:
        controller, pending = _RecordingController(), {}

        def actions(x, pending=pending):
            out = net.actions(x)
            pending.update(features=[float(v) for v in x[0]], chunk=[[float(v) for v in row] for row in out[0]])
            return out

        policy = PolicyV2(actions, m=run["m"], execute=run["execute"], controller=controller)
        obs = env.reset(seed)
        policy.reset()
        steps, cubes = 0, []
        for _ in range(MAX_STEPS):
            cubes.append([float(v) for v in obs["cube_pose"]])
            obs = env.step(policy(obs))
            controller.rows[-1].update(features=pending["features"], chunk=pending["chunk"], cube_pose=cubes[-1])
            steps += 1
            if env.success():
                break
        traces.append({"seed": int(seed), "steps": controller.rows})
        outcomes.append({"seed": int(seed), "success": bool(env.success()), "steps": steps, "cube_z": float(env.cube_position()[2]),
                         "lift_height": float(env.lift_height()), "cube_pose": [float(v) for v in env.cube_pose()],
                         "joint_pos": [float(v) for v in obs["joint_pos"]]})
    return traces, outcomes


def random_trace(seeds, env: Env | None = None) -> list[dict]:
    """Per control step, the six joint positions and the cube position under the random policy: lets the physics test show
    how far the WASM and native runs drift apart step by step (float noise amplified by contact)."""
    env = Env() if env is None else env
    out = []
    for seed in seeds:
        policy = make_random()
        obs = env.reset(seed)
        policy.reset()
        rows = []
        for _ in range(MAX_STEPS):
            obs = env.step(policy(obs))
            rows.append([float(v) for v in obs["joint_pos"]] + [float(v) for v in obs["cube_pose"][:3]])
            if env.success():
                break
        out.append({"seed": int(seed), "rows": rows})
    return out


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
    (folder / "python_random_trace.json").write_text(json.dumps({"episodes": random_trace(seeds[:3], env)}))
    (folder / "policy").mkdir()
    onnx = folder / "policy" / "policy.onnx"
    shutil.copy2(POLICY_FOLDER / "policy.onnx", onnx)
    shutil.copy2(POLICY_FOLDER / "run.json", folder / "policy" / "run.json")
    run = json.loads((POLICY_FOLDER / "run.json").read_text())
    traces, outcomes = policy_trace(POLICY_FOLDER, onnx, seeds, env)
    (folder / "policy_trace.json").write_text(json.dumps({"episodes": traces}))
    (folder / "python_policy.json").write_text(json.dumps({"episodes": outcomes}))
    (folder / "run.json").write_text(json.dumps({"command": "python -m rll.browser_parity fixtures", "git_head": _git_head(),
                                                 "policy": {"folder": str(POLICY_FOLDER.relative_to(REPO)),
                                                            "sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
                                                            "m": run["m"], "execute": run["execute"]},
                                                 "mujoco": mujoco.__version__, "seeds": list(seeds),
                                                 "null_seeds": list(null_seeds)}))
    return folder


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["compare"]:
        from rll import browser_compare
        return browser_compare.main(argv[1:])
    if argv[:1] != ["fixtures"]:
        print("usage: python -m rll.browser_parity fixtures | compare FIXTURE_FOLDER RESULT_FOLDER")
        return 2
    folder = write_fixtures(REPO / "runs")
    print(f"fixtures written: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
