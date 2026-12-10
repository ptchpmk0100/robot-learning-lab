"""`python -m rll.stack_scores`: the scripted stack expert on development v2 seeds (40000-40099), with the null checks.

Exit 0 only if (1) the expert stacks the green cube on the red base in at least 90 of 100 seeds (the G2 expert check),
(2) the null checks pass on the stack env (do-nothing 0 of 100, random actions at most 2 of 100), and (3) the unmodified
foundation lift expert stacks 0 of 100: lifting the green cube and holding it aloft must never count. Success is read from
simulator state. Writes a new folder under runs/. The expert was tuned on `rll.seeds.STACK_DEMO_SEEDS` only; held-out seeds
are not used."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from teleop_il.evaluation import evaluate
from teleop_il.expert import ExpertPolicy

from rll.gate import lifts_at_least, null_problems
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2
from rll.stack import StackEnv
from rll.stack_expert import StackExpert

GATE_MIN_PER_100 = 90            # G2 expert check: at least 90 of 100


def _entry(result, seeds=None) -> dict:
    entry = {"n": result.n, "successes": result.successes, "ci": [result.ci_low, result.ci_high]}
    if seeds is not None:
        entry["failed_seeds"] = [int(seed) for seed, ok in zip(seeds, result.per_seed) if not ok]
    return entry


def _table(expert: dict, lift: dict, problems: list[str]) -> str:
    rows = [("policy", "stacks", "95% CI"),
            ("stack expert", f"{expert['successes']}/{expert['n']}", f"{expert['ci'][0]:.2f}-{expert['ci'][1]:.2f}"),
            ("foundation lift expert", f"{lift['successes']}/{lift['n']}", f"{lift['ci'][0]:.2f}-{lift['ci'][1]:.2f}"),
            ("null checks", "pass" if not problems else "FAIL: " + "; ".join(problems), "")]
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def main(argv=None, *, seeds=DEV_V2, expert_factory=StackExpert) -> int:
    parser = argparse.ArgumentParser(prog="rll.stack_scores", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    args = parser.parse_args(argv)
    started = time.time()

    problems = null_problems(StackEnv(), seeds)
    expert = evaluate(expert_factory(), seeds=seeds, env=StackEnv())
    lift = evaluate(ExpertPolicy(), seeds=seeds, env=StackEnv())
    gate_ok = lifts_at_least(expert.successes, expert.n, GATE_MIN_PER_100)
    ok = gate_ok and not problems and lift.successes == 0

    table = _table(_entry(expert), _entry(lift), problems)
    folder = new_run_folder(Path(args.runs_dir), "stack-scores")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.stack_scores",
                     *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "seconds": time.time() - started,
         "gate": {"expert_min_per_100": GATE_MIN_PER_100, "foundation_lift_expert_max": 0},
         "expert": _entry(expert, seeds), "foundation_lift_expert": _entry(lift), "null_problems": problems,
         "gate_ok": gate_ok, "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
