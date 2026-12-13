"""Do the memorize demonstrations start from one arm state, and how fast do their targets part? CPU only, no model. Diagnosis only.

    env -u PYTHONPATH uv run python scripts/demo_openings.py --demos runs/20261212T112022Z-sort-demos --episodes 0,1,2,3,4,5

Prints the largest difference between the episodes' first arm states (six joints, rad) and, at steps 0, 10, 20, 30 and 39, the
across-episode standard deviation of the stored joint targets (largest of the six joints, rad). A start gap near zero means only the
picture and the sentence tell the episodes apart at the reset. Only demonstration seeds (below 10000) are accepted. Writes nothing.
Exits 1 with one FAIL line on a bad input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as a script, scripts/ imports as a package

from scripts.chunk_from_demo_state import read_episodes

STEPS = (0, 10, 20, 30, 39)


def opening_stats(start: np.ndarray, targets: np.ndarray, steps) -> dict:
    """start: (episodes, 6) first arm states; targets: (episodes, steps, 6)."""
    if any(not 0 <= s < targets.shape[1] for s in steps):
        raise ValueError(f"a step in {list(steps)} is outside the {targets.shape[1]} stored steps")
    return {"start_gap": float(np.ptp(start, axis=0).max()),
            "target_spread": {s: float(targets[:, s].std(axis=0).max()) for s in steps}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", required=True)
    parser.add_argument("--episodes", default="0,1,2,3,4,5")
    args = parser.parse_args(argv)
    try:
        wanted = [int(x) for x in args.episodes.split(",")]
        if len(wanted) < 2:
            raise ValueError("--episodes needs at least two episodes")
        rows = read_episodes(Path(args.demos), wanted)
        n = min(len(r[5]) for r in rows)
        result = opening_stats(np.stack([r[3][0, :6] for r in rows]), np.stack([r[5][:n] for r in rows]),
                               [s for s in STEPS if s < n])
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError) as error:
        print(f"FAIL: cannot use the inputs: {type(error).__name__}: {error}")
        return 1
    print(f"episodes {wanted}: largest difference between first arm states {result['start_gap']:.2e} rad")
    for step, spread in result["target_spread"].items():
        print(f"step {step}: across-episode std of the joint targets (largest joint) {spread:.3f} rad")
    return 0


if __name__ == "__main__":
    sys.exit(main())
