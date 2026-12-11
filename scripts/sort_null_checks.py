"""Run with `memgate run 4000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/sort_null_checks.py`."""
from __future__ import annotations

import sys

from teleop_il.evaluation import HoldPolicy, RandomPolicy

from rll.seeds import SORT_DEV_SEEDS
from rll.sort_scene import EPISODE_STEPS, SortEnv


def _score(policy, seeds) -> int:
    env = SortEnv()
    successes = 0
    for seed in seeds:
        obs = env.reset(seed)
        policy.reset()
        for _ in range(EPISODE_STEPS):
            obs = env.step(policy(obs))
            if env.success():
                break
        successes += int(env.success())
    return successes


def null_counts(seeds=SORT_DEV_SEEDS) -> tuple[int, int]:
    bounds = SortEnv().action_bounds
    return _score(HoldPolicy(), seeds), _score(RandomPolicy(*bounds, seed=0), seeds)


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args:
        print(f"error: unexpected arguments: {' '.join(args)}", file=sys.stderr)
        return 1
    try:
        hold, random = null_counts()
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"do-nothing {hold}/100, random {random}/100")
    return 0 if hold == 0 and random <= 2 else 1


if __name__ == "__main__":
    sys.exit(main())
