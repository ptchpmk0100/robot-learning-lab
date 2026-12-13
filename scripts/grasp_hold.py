"""How long and how well the jaws held the cube: grasped-but-not-lifted failures against the successes.

    env -u PYTHONPATH uv run python scripts/grasp_hold.py runs/<stamp>-sort-harness/trace.json

Reads the traces `sort_harness score --trace-out` saves. Two groups: the failed episodes whose furthest phase is
"grasped but not lifted" (`scripts/failure_phases.py` decides that) and the successful episodes. Per episode: the
first step with both jaws on the cube, the longest run of such steps, the number of such steps and runs, the highest
rise of the cube bottom, and the rise during the longest run. A group's line shows medians. Diagnosis only; it does not
say why a hold fails. A malformed file prints one FAIL line and exits 1.
"""
from __future__ import annotations

import json
import statistics
import sys

try:
    from scripts import failure_phases as fp
except ImportError:                      # run as a script: scripts/ is on sys.path
    import failure_phases as fp

GROUPS = ("success", "grasped_not_lifted")
FIELDS = ("first_grasp_step", "longest_hold", "grasp_steps", "grasp_runs", "max_rise", "rise_during_longest_hold")


def hold_stats(rows: list) -> dict:
    base = rows[0]["bottom"]
    first, run, longest, longest_start, runs, steps = None, 0, 0, 0, 0, 0
    for index, r in enumerate(rows):
        if r["grasp"]:
            if run == 0:
                runs += 1
            run += 1
            steps += 1
            if first is None:
                first = r["step"]
            if run > longest:
                longest, longest_start = run, index - run + 1
        else:
            run = 0
    window = rows[longest_start:longest_start + longest]
    rise_in_hold = max((r["bottom"] for r in window), default=base) - base if longest else 0.0
    return {"first_grasp_step": first, "longest_hold": longest, "grasp_steps": steps, "grasp_runs": runs,
            "max_rise": max(r["bottom"] for r in rows) - base, "rise_during_longest_hold": rise_in_hold}


def groups(data: dict) -> dict:
    out = {name: [] for name in GROUPS}
    for episode in data["episodes"]:
        rows = episode["rows"]
        if episode["success"]:
            out["success"].append(hold_stats(rows))
        elif fp.phase(rows) == "grasped_not_lifted":
            out["grasped_not_lifted"].append(hold_stats(rows))
    return out


def summary(grouped: dict) -> str:
    lines = [f"{'group':20s} {'n':>3s} " + " ".join(f"{name:>24s}" for name in FIELDS)]
    for name in GROUPS:
        entries = grouped[name]
        if not entries:
            lines.append(f"{name:20s} {0:3d}  none")
            continue
        cells = []
        for field in FIELDS:
            values = [e[field] for e in entries if e[field] is not None]
            cells.append(f"{statistics.median(values):24.3f}" if values else f"{'-':>24s}")
        lines.append(f"{name:20s} {len(entries):3d} " + " ".join(cells))
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("FAIL: usage: grasp_hold.py TRACE_JSON", file=sys.stderr)
        return 1
    try:
        with open(argv[0], encoding="utf-8") as stream:
            data = json.load(stream)
        fp._check(data)
        text = summary(groups(data))
    except (OSError, ValueError, fp.BadTrace) as error:
        print("FAIL: " + " ".join(str(error).splitlines())[:200], file=sys.stderr)
        return 1
    print(f"{argv[0]}\n{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
