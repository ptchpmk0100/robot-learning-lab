"""How fast the reach expert and trained PPO policies get there, on development v2 seeds 40000-40099 (not held-out).

    env -u PYTHONPATH uv run python scripts/reach_steps.py [POLICY_FOLDER ...]

For the IK expert and each `train_reach` folder given, prints how many seeds reached the target, then the minimum, median and
maximum control step at which success was read from simulator state (the 10-step hold completes inside the first 100), and the
largest distance from the gripper frame to the target at that step. Exit 0 only if every policy reached on every seed."""
import sys

import numpy as np

from rll.reach import HORIZON, ReachEnv
from rll.reach_expert import ReachExpert
from rll.reach_policy import load_reach_policy
from rll.seeds import DEV_V2


def run(policy, env):
    steps, dists = [], []
    for seed in DEV_V2:
        obs = env.reset(seed)
        policy.reset()
        for i in range(HORIZON):
            obs = env.step(policy(obs))
            if env.success():
                steps.append(i + 1)
                dists.append(float(np.linalg.norm(env.ee_position() - env.target)))
                break
    return steps, dists


env, ok = ReachEnv(), True
for name, policy in [("expert", ReachExpert()), *[(p, load_reach_policy(p)) for p in sys.argv[1:]]]:
    steps, dists = run(policy, env)
    ok &= len(steps) == len(DEV_V2)
    print(f"{name}: {len(steps)} of {len(DEV_V2)} reached; step min {min(steps)}, median {np.median(steps):g}, max {max(steps)}; "
          f"largest distance at success {max(dists) * 100:.2f} cm")
sys.exit(0 if ok else 1)
