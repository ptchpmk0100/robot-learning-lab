"""`python -m rll.reach_scores`: the scripted reach expert on development v2 seeds (40000-40099), with the null checks.

Exit 0 only if (1) the expert reaches the target in at least 90 of 100 seeds (the roadmap's H1 check applies the same
number to the PPO policy; the expert proves the task is solvable first) and (2) the null checks pass on the reach env
(do-nothing 0 of 100, random actions at most 2 of 100). Success is read from simulator state. Writes a new folder under
runs/. Each `--policy` folder (written by `rll.train_reach`) is scored on the same seeds as a measurement: a low score
does not fail the command. Held-out seeds are not used (that is `rll.reach_checkpoint`)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from teleop_il.evaluation import evaluate

from rll.gate import lifts_at_least, null_problems
from rll.reach import ReachEnv
from rll.reach_expert import ReachExpert
from rll.reach_policy import load_reach_policy
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

GATE_MIN_PER_100 = 90            # the roadmap's check for H1: at least 90 of 100


def _entry(result, seeds=None) -> dict:
    """The counts of a result; with `seeds`, also which of them failed (so a score is never a bare number)."""
    entry = {"n": result.n, "successes": result.successes, "ci": [result.ci_low, result.ci_high]}
    if seeds is not None:
        entry["failed_seeds"] = [int(seed) for seed, ok in zip(seeds, result.per_seed) if not ok]
    return entry


def _table(expert: dict, problems: list[str], policies: list[dict]) -> str:
    rows = [("policy", "reaches", "95% CI"),
            ("reach expert", f"{expert['successes']}/{expert['n']}", f"{expert['ci'][0]:.2f}-{expert['ci'][1]:.2f}"),
            *[(p["path"], f"{p['successes']}/{p['n']}", f"{p['ci'][0]:.2f}-{p['ci'][1]:.2f}") for p in policies],
            ("null checks", "pass" if not problems else "FAIL: " + "; ".join(problems), "")]
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def main(argv=None, *, seeds=DEV_V2, expert_factory=ReachExpert, policy_factory=load_reach_policy) -> int:
    parser = argparse.ArgumentParser(prog="rll.reach_scores", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--policy", action="append", default=[], help="a train_reach folder (repeatable)")
    args = parser.parse_args(argv)
    started = time.time()

    problems = null_problems(ReachEnv(), seeds)
    expert = evaluate(expert_factory(), seeds=seeds, env=ReachEnv())
    policies = [{"path": path, **_entry(evaluate(policy_factory(path), seeds=seeds, env=ReachEnv()), seeds)}
                for path in args.policy]
    gate_ok = lifts_at_least(expert.successes, expert.n, GATE_MIN_PER_100)
    ok = gate_ok and not problems

    table = _table(_entry(expert), problems, policies)
    folder = new_run_folder(Path(args.runs_dir), "reach-scores")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.reach_scores",
                     *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "seconds": time.time() - started,
         "gate": {"expert_min_per_100": GATE_MIN_PER_100},
         "expert": _entry(expert, seeds), "policies": policies, "null_problems": problems, "gate_ok": gate_ok, "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
