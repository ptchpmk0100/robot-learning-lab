"""Step 1 of the feed check: render the first frame of one sorting seed exactly as the policy harness does, and save it.

The memorize test (6 training demos) passed the frame check but scored 0/6 in closed loop. This asks whether the closed-loop
feed (a fresh render, joints, sentence) equals the stored training frame. Run in the main env, then run
`scripts/feed_compare.py` in the LeRobot env on the file this writes:

    env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/feed_render_first.py --seed 9400 --tray left --out runs/<new-folder>/first9400.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tray", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"FAIL: {out} already exists; results are never overwritten")
        return 1
    if not out.parent.is_dir():
        print(f"FAIL: folder {out.parent} does not exist; make a new folder under runs/ first")
        return 1
    from rll.sort_scene import CAMERAS, SortEnv

    env = SortEnv()
    obs = env.reset(args.seed, tray=args.tray)
    images = {camera: env.render(camera) for camera in CAMERAS}
    np.savez(out, joint_pos=np.asarray(obs["joint_pos"], dtype=float), sentence=env.task, **images)
    print(f"WROTE {out}: cameras {list(images)}, sentence {env.task!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
