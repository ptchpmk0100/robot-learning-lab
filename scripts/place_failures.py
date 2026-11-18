"""Where do the place policies fail? The start geometry (cube to target distance) of the seeds a place_scores result lists as
failed, against the same distance over all of its seeds. Needs a result.json written by `rll.place_scores --policy ...`.

    env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/place_failures.py runs/<place-scores folder>/result.json

Prints, per policy, its failed seeds with their separation in cm, then the median separation of all seeds in the result.
Reads no policy and scores nothing; exit 0 always (it is a description, not a gate)."""
import json
import sys

import numpy as np

from rll.place import PlaceEnv

with open(sys.argv[1]) as f:
    result = json.load(f)
env = PlaceEnv()
lo, hi = result["seeds"]
seeds = range(lo, hi + 1)


def separation_cm(seed: int) -> float:
    obs = env.reset(seed)
    return float(np.linalg.norm(np.array(obs["target_xy"]) - obs["cube_pose"][:2]) * 100)


everyone = {s: separation_cm(s) for s in seeds}
for policy in result["policies"]:
    print(policy["path"], " ".join(f"{s}:{everyone[s]:.1f}" for s in policy["failed_seeds"]))
print(f"median separation of all {len(everyone)} seeds: {np.median(list(everyone.values())):.1f} cm; "
      f"minimum {min(everyone.values()):.1f} cm; seeds under 10 cm: {sum(v < 10 for v in everyone.values())}")
