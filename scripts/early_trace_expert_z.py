"""Hand height of the stored expert, for comparison with scripts/early_trace.py part b. Diagnosis only, writes nothing.

    env -u PYTHONPATH uv run python scripts/early_trace_expert_z.py --demos runs/20261211T134605Z-sort-demos \
        --episodes 0,100,200 --steps 100

Per episode it puts the simulator in each stored state, reads the z of the gripperframe site, and prints the first step where
it is below 0.10 m (the same line part b uses for "descent start"), its height at step 44, and the stored gripper command at
steps 44, 84 and 99. Exits 1 with one FAIL line on a bad input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
from early_trace import read_episodes

from rll.sort_scene import SortEnv


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--episodes", default="0,100,200")
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args(argv)
    try:
        if args.steps < 100:
            raise ValueError("--steps must be at least 100 (the gripper is read at step 99)")
        rows = read_episodes(args.demos, [int(x) for x in args.episodes.split(",")])
        env = SortEnv()
        site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        for index, seed, tray, qpos, _, targets in rows:
            if len(qpos) < args.steps or len(targets) < args.steps:
                raise ValueError(f"episode {index} has fewer than {args.steps} stored rows")
            env.reset(seed, tray=tray)
            heights = []
            for state in qpos[:args.steps]:
                env.data.qpos[:] = state
                mujoco.mj_forward(env.model, env.data)
                heights.append(float(env.data.site_xpos[site, 2]))
            first = next((k for k, z in enumerate(heights) if z < 0.10), "never")
            grips = [round(float(targets[k][5]), 3) for k in (44, 84, 99)]
            print(f"episode {index} seed {seed} tray {tray}: hand z below 0.10 at step {first}, "
                  f"z at step 44 {heights[44]:.3f}, stored gripper at 44/84/99 {grips}")
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, EOFError, BadZipFile,
            UnpicklingError) as error:
        print(f"FAIL: {type(error).__name__}: {' '.join(str(error).splitlines())}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
