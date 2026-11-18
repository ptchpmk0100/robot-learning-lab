"""How many control steps the scripted place expert needs, on the tuning seeds 5000-5099 (not a scored block).

    env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/place_expert_steps.py

Prints the number of seeds that placed the cube, then the minimum, median and maximum step at which success was read from
simulator state. Exit 0 only if every seed placed within the 300-step episode of the harness."""
import sys

import numpy as np

from rll.place import PlaceEnv
from rll.place_expert import PlaceExpert
from rll.seeds import PLACE_DEMO_SEEDS

env, expert, steps = PlaceEnv(), PlaceExpert(), []
for seed in PLACE_DEMO_SEEDS:
    obs = env.reset(seed)
    expert.reset()
    for i in range(300):
        obs = env.step(expert(obs))
        if env.success():
            steps.append(i + 1)
            break
print(f"{len(steps)} of {len(PLACE_DEMO_SEEDS)} placed; steps min {min(steps)}, median {np.median(steps):g}, max {max(steps)}")
sys.exit(0 if len(steps) == len(PLACE_DEMO_SEEDS) else 1)
