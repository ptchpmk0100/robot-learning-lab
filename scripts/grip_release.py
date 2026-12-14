"""Do failed grasps end because the policy opens the jaws, or because the cube slips? Diagnosis only (cannot pass).

    env -u PYTHONPATH uv run python scripts/grip_release.py runs/<stamp>-sort-harness/trace.json

Reads a trace written by `rll.sort_harness score --trace-out` (rows with gripper_cmd). For each success, C is the mean gripper
command over the 5 steps ending at its last grasp step; M is the median of those and S their standard deviation. For each failed
episode that `failure_phases.phase` calls grasped_not_lifted, C is the mean command over the 5 steps before the first step after
the first grasp where the grasp is lost. The open side is the side of M where the command at step 0 lies (the jaws start open).
"opened": C is more than 3 S from M toward the open side; "slip": C is within 3 S of M; "no claim": C is more than 3 S from M
toward the closed side. Prints the counts. One FAIL line and exit 1 on a bad file, an old trace without gripper_cmd, or no
spread among the successes (S = 0).
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

try:
    from scripts import failure_phases as fp
except ImportError:   # run as a script from scripts/
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import failure_phases as fp

WINDOW = 5


class BadTrace(Exception):
    pass


def _window(rows: list, end: int) -> float:
    """Mean gripper_cmd over the WINDOW steps ending before index `end` (exclusive)."""
    cmds = [r["gripper_cmd"] for r in rows[max(0, end - WINDOW):end]]
    if not cmds:
        raise BadTrace("an episode has no steps before the release")
    return statistics.fmean(cmds)


def _first_release(rows: list) -> int | None:
    seen = False
    for index, r in enumerate(rows):
        if r["grasp"]:
            seen = True
        elif seen:
            return index
    return None


def _last_grasp(rows: list) -> int | None:
    found = [i for i, r in enumerate(rows) if r["grasp"]]
    return found[-1] + 1 if found else None


def classify(data: dict) -> dict:
    successes, starts, failed = [], [], []
    for episode in data["episodes"]:
        rows = episode["rows"]
        if not rows or any(not isinstance(r.get("gripper_cmd"), (int, float)) or isinstance(r.get("gripper_cmd"), bool)
                           for r in rows):
            raise BadTrace("a trace row has no numeric gripper_cmd (an old trace?)")
        if episode["success"]:
            end = _last_grasp(rows)
            if end is not None:
                successes.append(_window(rows, end))
                starts.append(rows[0]["gripper_cmd"])
        elif fp.phase(rows) == "grasped_not_lifted":
            release = _first_release(rows)
            if release is not None:
                failed.append(_window(rows, release))
    if len(successes) < 2:
        raise BadTrace("fewer than 2 successes with a grasp: no reference")
    m, s = statistics.median(successes), statistics.pstdev(successes)
    if s == 0:
        raise BadTrace("the success commands have no spread (S = 0)")
    open_sign = 1 if statistics.median(starts) >= m else -1
    counts = {"opened": 0, "slip": 0, "no claim": 0}
    for c in failed:
        away = open_sign * (c - m)
        counts["opened" if away > 3 * s else "slip" if abs(c - m) <= 3 * s else "no claim"] += 1
    return {"successes": len(successes), "median": m, "spread": s, "open_sign": open_sign,
            "failed": len(failed), **counts}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("FAIL: usage: grip_release.py TRACE_JSON", file=sys.stderr)
        return 1
    try:
        with open(argv[0], encoding="utf-8") as stream:
            data = json.load(stream)
        fp._check(data)   # same shape checks as failure_phases (one FAIL line on a bad file)
        result = classify(data)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, fp.BadTrace, BadTrace) as error:
        print("FAIL: " + " ".join(str(error).splitlines()), file=sys.stderr)
        return 1
    print(f"{result['successes']} successes with a grasp: command before the grasp ends, median {result['median']:.3f}, "
          f"spread {result['spread']:.3f}, open side {'higher' if result['open_sign'] > 0 else 'lower'}")
    print(f"{result['failed']} grasped_not_lifted failures: opened {result['opened']}, slip {result['slip']}, "
          f"no claim {result['no claim']}")
    half = result["failed"] / 2
    main_class = next((name for name in ("opened", "slip") if result[name] >= 15 and result[name] >= half), None)
    print(f"main finding: {main_class or 'mixed, no main cause'} (needs at least half and at least 15 of the failures)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
