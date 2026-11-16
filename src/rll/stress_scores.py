"""`python -m rll.stress_scores`: every stress condition on development v2 seeds with its expert gate and the null
checks. Prints one table, writes a new folder under runs/, exits 0 only if every kept condition and every null check
passes. A condition dropped after three halvings is reported and does not fail the run."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from teleop_il.evaluation import evaluate
from teleop_il.expert import ExpertPolicy

from rll.condition import HEAVY_SLIPPERY, PUSH, SIZE, STANDARD, START_POSE, TURNED, Condition
from rll.condition_env import ConditionEnv
from rll.experts import AwareExpert, ReactiveExpert
from rll.gate import Calibration, at_most_push_limit, calibrate, null_problems, passes, strengthen
from rll.seeds import DEV_V2

CONDITIONS = (STANDARD, TURNED, SIZE, HEAVY_SLIPPERY, START_POSE, PUSH)


def _range_text(c: Condition) -> str:
    changed = c.changed_axes()
    return ", ".join(f"{k} {lo:g}..{hi:g}" for k, (lo, hi) in changed.items()) or "default"


def _ranges(c: Condition) -> dict:
    return {k: list(v) for k, v in c.changed_axes().items()}


def _entry(cal: Calibration, reference, problems: list[str] | None, expert: str, raises: int) -> dict:
    r = cal.result
    return {"name": cal.initial.name, "expert": expert, "status": cal.status, "raises": raises,
            "halvings": cal.halvings, "n": r.n,
            "successes": r.successes, "ci": [r.ci_low, r.ci_high],
            "initial": _ranges(cal.initial), "final": _ranges(cal.condition),
            "reference": {"expert": "foundation expert, unmodified", "successes": reference.successes, "n": reference.n},
            "null_problems": problems}


def _table(entries: list[dict], cals: list[Calibration]) -> str:
    rows = [("condition", "final range", "raises", "halvings", "gate expert", "", "95% CI", "foundation expert", "status",
             "null checks")]
    for e, cal in zip(entries, cals):
        null = "n/a" if e["null_problems"] is None else ("pass" if not e["null_problems"] else "FAIL")
        ref = e["reference"]
        rows.append((e["name"], _range_text(cal.condition), str(e["raises"]), str(e["halvings"]),
                     f"{e['successes']}/{e['n']}", f"({e['expert']})", f"{e['ci'][0]:.2f}-{e['ci'][1]:.2f}",
                     f"{ref['successes']}/{ref['n']}", e["status"], null))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)


def _new_folder(runs_dir: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs_dir.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):
        folder = runs_dir / (f"{stamp}-stress-scores" if n == 1 else f"{stamp}-{n}-stress-scores")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise RuntimeError("could not make a new run folder")


def main(argv=None, *, seeds=DEV_V2, conditions=CONDITIONS, expert_factory=AwareExpert,
         reactive_factory=ReactiveExpert, reference_factory=ExpertPolicy) -> int:
    parser = argparse.ArgumentParser(prog="rll.stress_scores", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    args = parser.parse_args(argv)

    cals, entries, ok = [], [], True
    for condition in conditions:
        start, raises, factory = condition, 0, expert_factory
        if condition.pushes:         # the push-strength rule first (written before the run), then the reactive expert
            start, raises, _ = strengthen(
                condition, lambda c: evaluate(reference_factory(), seeds=seeds, env=ConditionEnv(c)))
            factory = reactive_factory
        cal = replace(calibrate(start, lambda c: evaluate(factory(), seeds=seeds, env=ConditionEnv(c))),
                      initial=condition)
        reference = evaluate(reference_factory(), seeds=seeds, env=ConditionEnv(cal.condition))
        problems = None
        if cal.status == "kept":
            problems = null_problems(ConditionEnv(cal.condition), seeds)
            ok = ok and not problems
            if condition.pushes and not at_most_push_limit(reference):      # the push does not need reaction: loud
                cal = replace(cal, status="failed")
        ok = ok and cal.status != "failed"
        cals.append(cal)
        entries.append(_entry(cal, reference, problems, "reactive" if condition.pushes else "aware", raises))

    reactive_standard = None
    if any(c.pushes for c in conditions):           # the reactive expert must also lift when nothing is pushed
        r = evaluate(reactive_factory(), seeds=seeds, env=ConditionEnv(STANDARD))
        reactive_standard = {"successes": r.successes, "n": r.n, "ci": [r.ci_low, r.ci_high], "passed": passes(r)}
        ok = ok and reactive_standard["passed"]

    table = _table(entries, cals)
    if reactive_standard:
        table += (f"\nreactive expert on standard: {reactive_standard['successes']}/{reactive_standard['n']} "
                  f"({'pass' if reactive_standard['passed'] else 'FAIL'})")
    folder = _new_folder(Path(args.runs_dir))
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["python", "-m", "rll.stress_scores", *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "conditions": entries,
         "reactive_standard": reactive_standard, "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
