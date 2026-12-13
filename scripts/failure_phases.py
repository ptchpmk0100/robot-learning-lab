"""Say how far each failed sorting episode got, from the traces `sort_harness score --trace-out` saves.

    env -u PYTHONPATH uv run python scripts/failure_phases.py runs/<stamp>-sort-harness/trace.json

Phases, in order of progress, and the furthest one an episode reached is its phase (the thresholds are chosen
here, not measured, and are fixed in docs/BARS.md before the first trace is read):
  never_reached        the hand never came within REACH_M of the cube
  reached_no_grasp     within REACH_M, but both jaws never touched the cube for GRASP_STEPS steps in a row
  grasped_not_lifted   grasped, but the cube bottom never rose LIFT_M above its first-row height
  lifted_not_in_tray   lifted, but the cube was never inside the asked tray
  in_tray_then_left    the cube was inside the asked tray at some step but not sorted at the end
Only episodes with success false are counted. A malformed file prints one FAIL line and exits 1.
"""
from __future__ import annotations

import json
import sys
from collections import Counter

REACH_M, GRASP_STEPS, LIFT_M = 0.04, 3, 0.03
PHASES = ("never_reached", "reached_no_grasp", "grasped_not_lifted", "lifted_not_in_tray", "in_tray_then_left")
ROW_KEYS = {"step": int, "ee_cube": (int, float), "bottom": (int, float), "grasp": bool, "in_tray": bool}


class BadTrace(Exception):
    """The trace file is not what `--trace-out` writes."""


def phase(rows: list) -> str:
    if min(r["ee_cube"] for r in rows) > REACH_M:
        return PHASES[0]
    run = longest = 0
    for r in rows:
        run = run + 1 if r["grasp"] else 0
        longest = max(longest, run)
    if longest < GRASP_STEPS:
        return PHASES[1]
    base = rows[0]["bottom"]
    if max(r["bottom"] for r in rows) - base < LIFT_M:
        return PHASES[2]
    if not any(r["in_tray"] for r in rows):
        return PHASES[3]
    return PHASES[4]


def count(data: dict) -> Counter:
    counts = Counter({name: 0 for name in PHASES})
    for episode in data["episodes"]:
        if not episode["success"]:
            counts[phase(episode["rows"])] += 1
    return counts


def _check(data) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
        raise BadTrace("expected an object with a list of episodes")
    for number, episode in enumerate(data["episodes"]):
        if not isinstance(episode, dict) or not isinstance(episode.get("success"), bool):
            raise BadTrace(f"episode {number}: expected an object with a true or false success")
        rows = episode.get("rows")
        if not isinstance(rows, list) or not rows:
            raise BadTrace(f"episode {number}: expected a non-empty list of rows")
        for row in rows:
            if not isinstance(row, dict):
                raise BadTrace(f"episode {number}: a row is not an object")
            for key, kind in ROW_KEYS.items():
                value = row.get(key)
                if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
                    raise BadTrace(f"episode {number}: row field {key!r} is missing or has the wrong type")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("FAIL: usage: failure_phases.py TRACE_JSON", file=sys.stderr)
        return 1
    try:
        with open(argv[0], encoding="utf-8") as stream:
            data = json.load(stream)
        _check(data)
        counts = count(data)
    except (OSError, ValueError, BadTrace) as error:    # json.JSONDecodeError and UnicodeDecodeError are ValueErrors
        print("FAIL: " + " ".join(str(error).splitlines())[:200], file=sys.stderr)
        return 1
    failed = sum(counts.values())
    print(f"{failed} failed of {len(data['episodes'])} episodes in {argv[0]}")
    for name in PHASES:
        print(f"{name:22s} {counts[name]:4d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
