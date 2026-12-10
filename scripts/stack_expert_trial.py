"""Trial of the stack expert on its tuning seeds (rll.seeds.STACK_DEMO_SEEDS), never on seeds that score. A trial, not a gate.

Command: env -u PYTHONPATH uv run python scripts/stack_expert_trial.py 20
Prints one line per seed (steps to success or None, final green-to-base xy distance, cube heights) and a count."""
import sys

import numpy as np

from rll.seeds import STACK_DEMO_SEEDS
from rll.stack import StackEnv
from rll.stack_expert import StackExpert


def main(n: int) -> int:
    env, expert, ok = StackEnv(), StackExpert(), 0
    for seed in STACK_DEMO_SEEDS[:n]:
        obs, done = env.reset(seed), None
        expert.reset()
        for k in range(300):
            obs = env.step(expert(obs))
            if env.success():
                done = k + 1
                break
        c, b = env.cube_position(), env.base_position()
        ok += done is not None
        print(seed, done, f"dxy={np.linalg.norm(c[:2] - b[:2]):.4f}", f"cz={c[2]:.4f} bz={b[2]:.4f}")
    print(f"trial (STACK_DEMO_SEEDS[:{n}]): {ok}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 20))
