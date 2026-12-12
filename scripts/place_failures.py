"""Where do the place policies fail? The start geometry (cube to target distance) of the seeds a place_scores result lists as
failed, against the same distance over all of its seeds. Needs a result.json written by `rll.place_scores --policy ...`.

    env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/place_failures.py runs/<place-scores folder>/result.json

Prints, per policy, its failed seeds with their separation in cm, then the median separation of all seeds in the result.
Reads no policy and scores nothing. Exits 1 if the result cannot be read."""
import json
import sys

import numpy as np

from rll.place import PlaceEnv

try:
    with open(sys.argv[1]) as f:
        result = json.load(f)
    lo, hi = result["seeds"]
    if any(type(bound) is not int or bound < 0 for bound in (lo, hi)):
        raise ValueError("the result's seed bounds must be non-negative integers")
    seeds = range(lo, hi + 1)
    if not seeds:
        raise ValueError("the result has no seeds")
    policies = [(policy["path"], list(policy["failed_seeds"])) for policy in result["policies"]]
    if any(seed not in seeds for _, failed in policies for seed in failed):
        raise ValueError("a failed seed is outside the result's seed range")
except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
    print(f"FAIL: cannot read the place result: {error!r}")
    sys.exit(1)
env = PlaceEnv()


def separation_cm(seed: int) -> float:
    obs = env.reset(seed)
    return float(np.linalg.norm(np.array(obs["target_xy"]) - obs["cube_pose"][:2]) * 100)


everyone = {s: separation_cm(s) for s in seeds}
for path, failed in policies:
    print(path, " ".join(f"{s}:{everyone[s]:.1f}" for s in failed))
print(f"median separation of all {len(everyone)} seeds: {np.median(list(everyone.values())):.1f} cm; "
      f"minimum {min(everyone.values()):.1f} cm; seeds under 10 cm: {sum(v < 10 for v in everyone.values())}")
