"""`python -m rll.reach_checkpoint --dev-result FILE --policy DIR [--policy DIR ...]`: the H1 checkpoint. The policies that
were chosen on development v2 are scored once on held-out v2 (30000-30099) and nothing is chosen from the numbers.

Exit 0 only if every policy reaches the target in at least 90 of 100 seeds (the roadmap's H1 check) and the null checks pass on
the held-out seeds. Guards, so the block stays clean: `--dev-result` must be a passed `reach_scores` result (the choice was
made there); a policy folder that an earlier checkpoint in the same runs folder already scored is refused (once per chosen
configuration); only the held-out v2 block is accepted. Writes a new folder under runs/."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from teleop_il.evaluation import evaluate

from rll.gate import lifts_at_least, null_problems
from rll.reach import ReachEnv
from rll.reach_policy import load_reach_policy
from rll.run_folder import new_run_folder
from rll.seeds import HELD_OUT_V2

MIN_POLICIES = 3                 # the three training seeds of H1: a checkpoint of fewer is refused
MIN_PER_100 = 90                 # the roadmap's check for H1: policy at least 90 of 100 held-out


def _same(path) -> str:
    """One spelling of a folder (`./a`, `a` and its absolute path are the same policy)."""
    return str(Path(path).resolve())


def _scored_before(runs_dir: Path) -> set[str]:
    done: set[str] = set()
    for result in runs_dir.glob("*-reach-checkpoint/result.json"):
        done |= {_same(p["path"]) for p in json.loads(result.read_text())["policies"]}
    return done


def main(argv=None, *, seeds=HELD_OUT_V2, policy_factory=load_reach_policy, min_policies=MIN_POLICIES) -> int:
    parser = argparse.ArgumentParser(prog="rll.reach_checkpoint", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--dev-result", required=True, help="the passed reach_scores result.json that chose the policies")
    parser.add_argument("--policy", action="append", required=True, help="a train_reach folder (repeatable)")
    args = parser.parse_args(argv)
    if len(set(args.policy)) < min_policies:
        parser.error(f"the checkpoint scores all {min_policies} training seeds, got {len(set(args.policy))} different policies")
    if not set(seeds) <= set(HELD_OUT_V2):
        parser.error("only the held-out v2 block 30000-30099 is scored here")
    dev = Path(args.dev_result)
    dev_data = json.loads(dev.read_text()) if dev.is_file() else {}
    if dev_data.get("passed") is not True:
        parser.error(f"{dev} is not a passed reach_scores result: choose on development v2 first")
    unchosen = [p for p in args.policy if _same(p) not in {_same(q["path"]) for q in dev_data.get("policies", [])}]
    if unchosen:
        parser.error(f"not scored in {dev}, so not chosen on development v2: {', '.join(unchosen)}")
    runs_dir = Path(args.runs_dir)
    again = sorted(p for p in args.policy if _same(p) in _scored_before(runs_dir))
    if again:
        parser.error(f"already scored at a checkpoint (once per chosen configuration): {', '.join(again)}")
    started = time.time()

    problems = null_problems(ReachEnv(), seeds)
    policies = []
    for path in args.policy:
        result = evaluate(policy_factory(path), seeds=seeds, env=ReachEnv())
        policies.append({"path": path, "n": result.n, "successes": result.successes,
                         "ci": [result.ci_low, result.ci_high],
                         "failed_seeds": [int(s) for s, ok in zip(seeds, result.per_seed) if not ok],
                         "meets_bar": lifts_at_least(result.successes, result.n, MIN_PER_100)})
    ok = not problems and all(p["meets_bar"] for p in policies)

    rows = [("policy", "reaches", "95% CI", "bar 90/100")] + [
        (p["path"], f"{p['successes']}/{p['n']}", f"{p['ci'][0]:.2f}-{p['ci'][1]:.2f}", "met" if p["meets_bar"] else "MISSED")
        for p in policies] + [("null checks", "pass" if not problems else "FAIL: " + "; ".join(problems), "", "")]
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    table = "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)
    folder = new_run_folder(runs_dir, "reach-checkpoint")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.reach_checkpoint",
                     *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "seconds": time.time() - started, "min_per_100": MIN_PER_100,
         "dev_result": str(dev), "null_problems": problems, "policies": policies, "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
