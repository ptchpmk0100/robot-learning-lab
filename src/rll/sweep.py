"""`python -m rll.sweep`: the reactive expert on development v2 seeds as the observation gets worse, one factor at a
time (cube-position noise 0/2/5/10/20 mm with no delay; delay 0/1/2/4 control steps with no noise). Prints the table and
the camera-accuracy budget (the largest noise at which it still lifts at least 95 of 100), writes a new folder under
runs/ and exits 0 only if the budget exists and the null checks pass on every row."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from teleop_il.evaluation import evaluate

from rll.condition import Condition
from rll.condition_env import ConditionEnv
from rll.experts import ReactiveExpert
from rll.gate import lifts_at_least, null_problems
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

NOISE_MM = (0, 2, 5, 10, 20)
DELAYS = (0, 1, 2, 4)
BUDGET_MIN_SUCCESSES = 95        # of 100 (scaled by n)


def budget_mm(rows: list[dict]) -> int | None:
    """The largest noise (mm, no delay) the expert still lifts at least 95 of 100 at, counting only levels reached
    without a failing smaller one (a budget must hold at every smaller noise too). None if even no noise fails."""
    best = None
    for row in sorted((r for r in rows if r["delay_steps"] == 0), key=lambda r: r["noise_mm"]):
        if not lifts_at_least(row["successes"], row["n"], BUDGET_MIN_SUCCESSES):
            break
        best = row["noise_mm"]
    return best


def _condition(noise_mm: float, delay: int) -> Condition:
    return Condition(f"noise{noise_mm:g}mm_delay{delay}", obs_noise=(noise_mm / 1000,) * 2, obs_delay=(delay, delay))


def _table(rows: list[dict], budget: int | None) -> str:
    lines = [("noise (mm)", "delay (steps)", "reactive expert", "95% CI", "null checks")]
    for r in rows:
        lines.append((f"{r['noise_mm']:g}", str(r["delay_steps"]), f"{r['successes']}/{r['n']}",
                      f"{r['ci'][0]:.2f}-{r['ci'][1]:.2f}", "pass" if not r["null_problems"] else "FAIL"))
    widths = [max(len(l[i]) for l in lines) for i in range(len(lines[0]))]
    text = "\n".join("  ".join(c.ljust(w) for c, w in zip(l, widths)) for l in lines)
    return text + f"\ncamera accuracy budget: {'none' if budget is None else f'{budget} mm'} (largest noise, no delay, " \
                  f"with at least {BUDGET_MIN_SUCCESSES} of 100 lifts and every smaller noise also passing)"


def main(argv=None, *, seeds=DEV_V2, noise_mm=NOISE_MM, delays=DELAYS, expert_factory=ReactiveExpert) -> int:
    parser = argparse.ArgumentParser(prog="rll.sweep", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    args = parser.parse_args(argv)

    points = [(mm, 0) for mm in noise_mm] + [(0, k) for k in delays if k != 0]
    rows = []
    for mm, k in points:
        env = ConditionEnv(_condition(mm, k))
        r = evaluate(expert_factory(), seeds=seeds, env=env)
        rows.append({"noise_mm": mm, "delay_steps": k, "n": r.n, "successes": r.successes, "ci": [r.ci_low, r.ci_high],
                     "null_problems": null_problems(env, seeds)})
    budget = budget_mm(rows)
    ok = budget is not None and not any(r["null_problems"] for r in rows)

    table = _table(rows, budget)
    folder = new_run_folder(Path(args.runs_dir), "stress-sweep")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.sweep", *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "expert": "reactive", "rows": rows, "budget_mm": budget,
         "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
