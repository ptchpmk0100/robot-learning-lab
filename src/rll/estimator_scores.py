"""`python -m rll.estimator_scores [--policy DIR ...]`: the camera cube estimator (E1) on development v2 seeds.

Three things are measured: (1) the estimate from the first picture of each episode (cube at rest, nothing hiding it) against
the simulator's cube position, which the gate reads: root-mean-square error in x and y at most 2 mm, the A1 camera accuracy
budget (z is reported but not gated: the first picture puts the cube on the table, which is where a resting cube is); (2) the estimation error over every step of the episodes the policies play; (3) each policy's lift rate when its
cube position comes from the camera, next to the same policy on true state, which must be at least 95 of 100 (the level at
which the budget was defined). The scripted expert is always scored, as the reference. Null checks run on the camera env.
Writes a new folder under runs/. Exit 0 only if all of that holds."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from teleop_il.env import Env
from teleop_il.evaluation import evaluate
from teleop_il.expert import ExpertPolicy

from rll.estimated_env import EstimatedEnv
from rll.gate import null_problems
from rll.policy_scores import load_policy
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

GATE_MAX_RMS = 0.002             # metres per axis: the A1 camera accuracy budget (README, runs/20261116T161640Z-stress-sweep)
MIN_LIFTS_PER_100 = 95           # lifts of 100 that defined the budget


class _LoggedEstimatedEnv(EstimatedEnv):
    """Keeps the error log of every finished episode (the plain env overwrites it at each reset)."""

    def __init__(self) -> None:
        super().__init__()
        self.episodes: list[np.ndarray] = []

    def reset(self, seed: int) -> dict:
        self._keep()
        return super().reset(seed)

    def _keep(self) -> None:
        if self.errors:
            self.episodes.append(np.array(self.errors))

    def finish(self) -> list[np.ndarray]:
        self._keep()
        self.errors = []
        return self.episodes


def _rms_mm(errors: np.ndarray) -> list[float]:
    return [float(v) for v in np.sqrt((errors ** 2).mean(axis=0)) * 1e3]


def _summary(errors: np.ndarray) -> dict:
    return {"n": int(len(errors)), "rms_mm": _rms_mm(errors), "max_mm": [float(v) for v in np.abs(errors).max(axis=0) * 1e3]}


def _score(factory, path, seeds) -> dict:
    env = _LoggedEstimatedEnv()
    camera = evaluate(factory(path), seeds=seeds, env=env)
    episodes = env.finish()
    true_state = evaluate(factory(path), seeds=seeds, env=Env())
    return {"on_camera": _entry(camera), "true_state": _entry(true_state),
            "episode_error": _summary(np.concatenate(episodes)), "first_picture": _summary(np.array([e[0] for e in episodes]))}


def _entry(result) -> dict:
    return {"n": result.n, "successes": result.successes, "ci": [result.ci_low, result.ci_high]}


def _table(first: dict, policies: list[dict]) -> str:
    def axes(values):
        return " ".join(f"{x:.2f}" for x in values)
    lines = [f"first picture, cube at rest ({first['n']} seeds): rms mm x y z = {axes(first['rms_mm'])}, "
             f"max mm = {axes(first['max_mm'])}  (gate: x and y rms <= {GATE_MAX_RMS * 1e3:g}; z is the table height by construction)", ""]
    rows = [("policy", "lifts on camera", "95% CI", "lifts true state", "episode rms mm x y z")]
    for policy in policies:
        camera, true_state = policy["on_camera"], policy["true_state"]
        rows.append((policy["path"], f"{camera['successes']}/{camera['n']}", f"{camera['ci'][0]:.2f}-{camera['ci'][1]:.2f}",
                     f"{true_state['successes']}/{true_state['n']}", axes(policy["episode_error"]["rms_mm"])))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join(lines + ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows])


def main(argv=None, *, seeds=DEV_V2, policy_factory=load_policy) -> int:
    parser = argparse.ArgumentParser(prog="rll.estimator_scores", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--policy", action="append", default=[], help="a state-policy folder (repeatable)")
    args = parser.parse_args(argv)
    started = time.time()

    problems = null_problems(EstimatedEnv(), seeds)                       # on the camera env, independent of the policy
    policies = [{"path": "expert", **_score(lambda _: ExpertPolicy(), "expert", seeds)}]
    policies += [{"path": path, **_score(policy_factory, path, seeds)} for path in args.policy]
    first = policies[0]["first_picture"]                                  # the same seeds for every policy: take one
    lifts_ok = all(p["on_camera"]["successes"] * 100 >= MIN_LIFTS_PER_100 * p["on_camera"]["n"] for p in policies)
    accuracy_ok = max(first["rms_mm"][:2]) <= GATE_MAX_RMS * 1e3          # x and y; z is the table height by construction
    ok = not problems and accuracy_ok and lifts_ok

    table = _table(first, policies)
    folder = new_run_folder(Path(args.runs_dir), "estimator-scores")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.estimator_scores",
                     *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "seconds": time.time() - started,
         "gate": {"max_rms_mm": GATE_MAX_RMS * 1e3, "min_lifts_per_100": MIN_LIFTS_PER_100},
         "null_problems": problems, "first_picture": first, "policies": policies,
         "accuracy_ok": accuracy_ok, "lifts_ok": lifts_ok, "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
