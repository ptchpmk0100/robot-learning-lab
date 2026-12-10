"""E1a diagnostic: which part of the camera observation costs a policy its lifts (tuning seeds 4000-4099).

    env -u PYTHONPATH uv run python scripts/estimator_ablation.py --policy <folder> [--policy ...] [--cell POSITION:ORIENT]

Each cell plays the policy with the cube position `true`, `estimated` (the camera estimator, as in `rll.EstimatedEnv`),
`est-xy` (estimated x and y, true height) or `est-z` (true x and y, estimated height), and the orientation `true` or
`identity`. Lifts are read from simulator state. Do-nothing and random policies are checked on the plain and the camera
env. Writes a new folder under runs/. Exit 1 on a missing or malformed policy folder, or if the null checks fail; a low
lift count is a measurement, not a failure.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # rendering needs an OpenGL backend (set before mujoco loads)

import numpy as np
from teleop_il.env import Env
from teleop_il.evaluation import evaluate

from rll.estimated_env import EstimatedEnv
from rll.gate import null_problems
from rll.policy_scores import load_policy
from rll.run_folder import new_run_folder
from rll.seeds import ESTIMATOR_TUNE_SEEDS

POSITIONS = ("true", "estimated", "est-xy", "est-z")
ORIENTATIONS = ("true", "identity")
CELLS = (("estimated", "identity"), ("est-xy", "identity"), ("est-z", "identity"),       # in the order they are run
         ("true", "identity"), ("estimated", "true"), ("true", "true"))


class AblationEnv(EstimatedEnv):
    """EstimatedEnv with the cube pose the policy sees mixed from the camera estimate and the simulator's truth."""

    def __init__(self, position: str, orientation: str) -> None:
        super().__init__()
        self._position, self._orientation = position, orientation

    def _observed(self, obs: dict) -> dict:
        truth = obs["cube_pose"]
        pose = truth.copy()
        if self._position != "true":                       # the true-position cells need no picture
            estimate = super()._observed(obs)["cube_pose"][:3]
            axes = {"estimated": [0, 1, 2], "est-xy": [0, 1], "est-z": [2]}[self._position]
            pose[axes] = estimate[axes]
        if self._orientation == "identity":
            pose[3:] = [1.0, 0.0, 0.0, 0.0]
        return {**obs, "cube_pose": pose}


def _unreadable(paths, policy_factory) -> str | None:
    """Load every policy and ask it for one command; the first problem found, or None."""
    obs = Env().reset(0)
    for path in paths:
        try:
            policy = policy_factory(path)
            if hasattr(policy, "reset"):
                policy.reset()
            if np.shape(policy(obs)) != (6,):
                return f"{path}: the policy did not give 6 joint targets"
        except Exception as error:  # noqa: BLE001 - onnxruntime raises its own types; any failure to load is a FAIL
            return f"{path}: {type(error).__name__}: {error}"
    return None


def _table(policies: list[dict]) -> str:
    rows = [("policy", "position", "orientation", "lifts", "failed seeds")]
    for policy in policies:
        for cell in policy["cells"]:
            failed = [str(s) for s, ok in zip(cell["seeds"], cell["per_seed"]) if not ok]
            rows.append((policy["path"], cell["position"], cell["orientation"], f"{cell['successes']}/{cell['n']}",
                         " ".join(failed) or "-"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def main(argv=None, *, seeds=ESTIMATOR_TUNE_SEEDS, policy_factory=load_policy) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--policy", action="append", required=True, help="a state-policy folder (repeatable)")
    parser.add_argument("--cell", action="append", metavar="POSITION:ORIENT", help="run only this cell (repeatable)")
    args = parser.parse_args(argv)
    cells = tuple(tuple(c.split(":")) for c in args.cell) if args.cell else CELLS
    for cell in cells:
        if len(cell) != 2 or cell[0] not in POSITIONS or cell[1] not in ORIENTATIONS:
            parser.error(f"--cell must be one of {POSITIONS} : {ORIENTATIONS}")
    problem = _unreadable(args.policy, policy_factory)
    if problem:
        print(f"FAIL: {problem}")
        return 1
    started = time.time()
    problems = null_problems(Env(), seeds) + null_problems(EstimatedEnv(), seeds)

    policies = []
    for path in args.policy:
        entries = []
        for position, orientation in cells:
            result = evaluate(policy_factory(path), seeds=seeds, env=AblationEnv(position, orientation))
            entries.append({"position": position, "orientation": orientation, "n": result.n, "successes": result.successes,
                            "ci": [result.ci_low, result.ci_high], "seeds": list(seeds), "per_seed": list(result.per_seed)})
            print(f"{path} position {position} orientation {orientation}: {result.successes}/{result.n}", flush=True)
        policies.append({"path": path, "cells": entries})

    table = _table(policies)
    folder = new_run_folder(Path(args.runs_dir), "estimator-ablation")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "scripts/estimator_ablation.py",
                     *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "seconds": time.time() - started, "null_problems": problems,
         "policies": policies}, indent=2) + "\n")
    print(table)
    print(f"{'DONE' if not problems else 'FAIL (null checks)'}: {folder}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
