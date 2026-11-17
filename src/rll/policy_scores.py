"""`python -m rll.policy_scores --policy DIR`: each policy scored on each stress condition over development v2 seeds,
with the null checks of every condition. Prints one table and writes a new folder under runs/. Exit 0 only if the
null checks pass; a low score is a measurement, not a failure."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from teleop_il.evaluation import evaluate

from rll.condition import Condition, DELAY, HEAVY_SLIPPERY, NOISE, PUSH, SIZE, STANDARD, START_POSE, TURNED
from rll.condition_env import ConditionEnv
from rll.gate import null_problems
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

CONDITIONS = (STANDARD, TURNED, SIZE, HEAVY_SLIPPERY, START_POSE, PUSH, NOISE, DELAY)


def load_policy(folder):
    """The harness policy of a trained state-policy folder: `policy.onnx` plus the blend settings in `run.json`."""
    from teleop_il.policy_v2 import OnnxPolicyV2, PolicyV2
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    return PolicyV2(OnnxPolicyV2(str(folder / "policy.onnx")).actions, m=run["m"], execute=run["execute"])


def conditions_from_result(path) -> tuple[Condition, ...]:
    """The conditions of a stress_scores result at their final ranges; a dropped condition has none and is left out."""
    entries = json.loads(Path(path).read_text())["conditions"]
    return tuple(Condition(e["name"], **{k: tuple(v) for k, v in e["final"].items()})
                 for e in entries if e["status"] != "dropped")


def _table(policies: list[dict]) -> str:
    rows = [("policy", "condition", "lifts", "95% CI", "null checks")]
    for p in policies:
        for c in p["conditions"]:
            null = "pass" if not c["null_problems"] else "FAIL"
            rows.append((p["path"], c["name"], f"{c['successes']}/{c['n']}", f"{c['ci'][0]:.2f}-{c['ci'][1]:.2f}", null))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)


def main(argv=None, *, seeds=DEV_V2, conditions=CONDITIONS, policy_factory=load_policy) -> int:
    parser = argparse.ArgumentParser(prog="rll.policy_scores", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--conditions-from", help="a stress_scores result.json: score its conditions at their final ranges")
    parser.add_argument("--policy", action="append", required=True, help="a policy folder (repeatable)")
    args = parser.parse_args(argv)
    started = time.time()
    if args.conditions_from:
        conditions = conditions_from_result(args.conditions_from)

    problems_of = {c.name: null_problems(ConditionEnv(c), seeds) for c in conditions}     # independent of the policy
    ok, policies = not any(problems_of.values()), []
    for path in args.policy:
        entries = []
        for condition in conditions:
            result = evaluate(policy_factory(path), seeds=seeds, env=ConditionEnv(condition))
            problems = problems_of[condition.name]
            entries.append({"name": condition.name, "final": {k: list(v) for k, v in condition.changed_axes().items()},
                            "n": result.n, "successes": result.successes,
                            "ci": [result.ci_low, result.ci_high], "null_problems": problems})
        policies.append({"path": path, "conditions": entries})

    table = _table(policies)
    folder = new_run_folder(Path(args.runs_dir), "policy-scores")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.policy_scores",
                     *(argv if argv is not None else sys.argv[1:])],
         "conditions_from": args.conditions_from, "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "seconds": time.time() - started,
         "policies": policies, "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
