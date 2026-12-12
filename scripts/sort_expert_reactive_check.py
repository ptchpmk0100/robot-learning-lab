"""Independent check of the reactive scripted expert on tune seeds it was NOT tuned on (9920-9999). Diagnosis plus a loud pass/fail.

    memgate run 3000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/sort_expert_reactive_check.py [--count 80]

The reactive expert was tuned on tune seeds 9900-9919 (16 of 20, then 20 of 20 on those same seeds), so those seeds are not evidence.
This script scores it on the remaining tune seeds, success read from the simulator, and also prints the longest run of steps in the first
100 where the joints move less than 0.002 rad, and the episode length. Null checks on the same seeds: do-nothing must score 0 and a
random policy at most 2. Writes result.json in a NEW runs/<UTC>-sort-expert-reactive-check/ folder. Exit 1 (one FAIL line) when fewer
than 90 percent sort, a null check fails, the longest still run exceeds 5 in any episode, or an argument is bad.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rll.run_folder import new_run_folder
from rll.seeds import SORT_TUNE_SEEDS
from rll.sort_expert import SortExpert
from rll.sort_scene import EPISODE_STEPS, SORT_HOME, SortEnv

CHECK_SEEDS = tuple(seed for seed in SORT_TUNE_SEEDS if seed >= 9920)      # 9900-9919 were used for tuning
STILL_RAD = 0.002
MAX_STILL_STEPS = 5


def longest_still(joints: np.ndarray, steps: int = 100) -> int:
    moved = np.abs(np.diff(joints[:steps + 1, :6], axis=0)).max(axis=1) < STILL_RAD
    best = run = 0
    for flag in moved:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def expert_trial(env, seed: int, expert) -> tuple[bool, int, int]:
    obs = env.reset(seed)
    expert.reset()
    joints = [env.data.qpos[:6].copy()]
    steps = 0
    for steps in range(1, EPISODE_STEPS + 1):
        obs = env.step(expert(obs))
        joints.append(env.data.qpos[:6].copy())
        if env.success():
            break
    return bool(env.success()), steps, longest_still(np.array(joints))


def null_score(env, seeds, kind: str) -> int:
    rng = np.random.default_rng(0)
    wins = 0
    for seed in seeds:
        env.reset(seed)
        for _ in range(EPISODE_STEPS):
            env.step(np.array(SORT_HOME) if kind == "do-nothing" else rng.uniform(-1, 1, 6))
            if env.success():
                break
        wins += bool(env.success())
    return wins


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=len(CHECK_SEEDS))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    try:
        args = parser.parse_args(argv)
        if not 1 <= args.count <= len(CHECK_SEEDS):
            raise ValueError(f"--count must be between 1 and {len(CHECK_SEEDS)}")
    except (SystemExit, ValueError) as error:
        print(f"FAIL: bad arguments: {error}")
        return 1
    seeds = CHECK_SEEDS[:args.count]
    env = SortEnv()
    expert = SortExpert(reactive=True)
    rows = []
    for seed in seeds:
        success, steps, still = expert_trial(env, seed, expert)
        rows.append({"seed": int(seed), "success": success, "steps": steps, "longest_still": int(still)})
    nulls = {kind: null_score(env, seeds, kind) for kind in ("do-nothing", "random")}
    wins = sum(row["success"] for row in rows)
    result = {"seed_block": "SORT_TUNE_SEEDS[20:] (9920-9999)", "seeds": [int(s) for s in seeds], "successes": wins,
              "count": len(seeds), "null": nulls, "max_longest_still": max(row["longest_still"] for row in rows),
              "episodes": rows}
    folder = new_run_folder(args.runs_dir, "sort-expert-reactive-check")
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    print(f"reactive expert {wins} of {len(seeds)}; do-nothing {nulls['do-nothing']}, random {nulls['random']}; longest still run "
          f"{result['max_longest_still']}; steps median {int(np.median([r['steps'] for r in rows]))}; wrote {folder}")
    problems = []
    if wins < 0.9 * len(seeds):
        problems.append(f"only {wins} of {len(seeds)} sorted")
    if nulls["do-nothing"] or nulls["random"] > 2:
        problems.append(f"null checks failed: {nulls}")
    if result["max_longest_still"] > MAX_STILL_STEPS:
        problems.append(f"a still run of {result['max_longest_still']} steps")
    if problems:
        print("FAIL: " + "; ".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
