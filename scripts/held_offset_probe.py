"""Where the held cube sits relative to the gripper frame during the cube-tracking occlusion, on the first ten TRAINING seeds (below 10000),
so the filter's HELD_OFFSET is checked against seeds that are not scored. Prints the mean and range of (cube - gripper) per axis in mm.

    env -u PYTHONPATH uv run python scripts/held_offset_probe.py
"""
from __future__ import annotations

import sys

import numpy as np
from teleop_il.env import Env

from rll import cube_tracking as ct


def main() -> int:
    env = Env()
    rows = []
    for seed in range(10):
        sc = ct.lift_scenario(seed, env)
        rows.append((sc.truth - sc.ee)[sc.occlusion])
    held = np.vstack(rows) * 1000
    for axis, name in enumerate("xyz"):
        print(f"{name}: mean {held[:, axis].mean():+.1f} mm, range {held[:, axis].min():+.1f} to {held[:, axis].max():+.1f} mm "
              f"(HELD_OFFSET {ct.HELD_OFFSET[axis] * 1000:+.1f} mm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
