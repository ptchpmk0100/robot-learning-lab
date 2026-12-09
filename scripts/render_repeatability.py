"""How repeatable is the policy-camera render? Renders one simulator state many times, with one renderer and with fresh
environments, and prints how often two renders differ, by how many pixels and by how many gray levels at most (S1/A2).

    env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/render_repeatability.py [--repeats 20]
    env -u PYTHONPATH MUJOCO_GL=osmesa uv run python scripts/render_repeatability.py [--repeats 20]

Exit 0 always: this measures, it does not gate. The harness tests allow a difference of 2 gray levels between two renders of
one state because of what this prints for EGL."""
import argparse
import os

import numpy as np
from teleop_il.env import Env

SEED = 40_000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    env = Env()
    env.reset(SEED)
    reference = env.render()
    same_renderer = [env.render() for _ in range(args.repeats)]
    fresh = []
    for _ in range(args.repeats):
        other = Env()
        other.reset(SEED)
        fresh.append(other.render())
    for name, images in (("same renderer", same_renderer), ("fresh environment", fresh)):
        diffs = [np.abs(img.astype(int) - reference.astype(int)) for img in images]
        differing = sum(bool(d.any()) for d in diffs)
        print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL', '(unset)')}  {name}: {differing}/{args.repeats} renders differ from the first; "
              f"most pixels differing {max(int((d > 0).sum()) for d in diffs)}, largest gap {max(int(d.max()) for d in diffs)} gray level(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
