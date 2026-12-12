"""Summarise a `rll.cube_tracking run` folder: per mode the median and worst of the largest error in the occlusion, how many seeds exceed
the budget, and the fused filter's mean NEES. These are the numbers in the README's P1 table.

    env -u PYTHONPATH uv run python scripts/cube_tracking_summary.py runs/<stamp>-cube-tracking
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path


def _finite_number(row, field):
    value = row[field]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return value


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: cube_tracking_summary.py RUN_FOLDER")
        return 2
    try:
        res = json.loads((Path(argv[0]) / "results.json").read_text())
        episodes, budget = res["episodes"], float(_finite_number(res, "budget_m"))
        lines = []
        for mode in ("fused", "camera", "hold"):
            errors = [_finite_number(e, f"{mode}_max_error_m") * 1000 for e in episodes]
            over = sum(v > budget * 1000 for v in errors)
            lines.append(f"{mode}: median {statistics.median(errors):.2f} mm, worst {max(errors):.2f} mm, over the {budget * 1000:.0f} mm budget on {over} of {len(errors)}")
        nees = [_finite_number(e, "fused_mean_nees") for e in episodes]
        lines.append(f"fused mean NEES: overall {statistics.mean(nees):.2f}, per seed {min(nees):.2f} to {max(nees):.2f} (3 degrees of freedom, ideal about 3)")
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as e:
        print(f"FAIL: cannot summarise {argv[0]!r}: {e!r}")
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
