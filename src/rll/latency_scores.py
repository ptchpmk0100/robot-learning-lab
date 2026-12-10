"""`python -m rll.latency_scores --policy DIR [--scene NAME] [--delay-ms MS ...]`: each policy scored on one scene (default
the standard task; `push` is the one where reacting matters) with its chunks arriving 0 to 300 ms late (simulated time, whole 50 ms control steps), over development v2 seeds, with the null checks. Prints one table and
writes a new folder under runs/. Exit 0 only if the null checks pass and the delay-0 row equals the plain policy seed for
seed; a low score at a long delay is a measurement, not a failure."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from teleop_il.evaluation import evaluate

from rll.condition_env import ConditionEnv
from rll.delayed_policy import LEVELS_MS, DelayedPolicyV2, delay_steps
from rll.gate import null_problems
from rll.policy_scores import CONDITIONS, load_policy
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

SCENES = {c.name: c for c in CONDITIONS}


def load_delayed_policy(folder, steps: int) -> DelayedPolicyV2:
    """The harness policy of a trained state-policy folder, with every chunk `steps` control steps late."""
    from teleop_il.policy_v2 import OnnxPolicyV2
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    return DelayedPolicyV2(OnnxPolicyV2(str(folder / "policy.onnx")).actions, steps, m=run["m"], execute=run["execute"])


def _table(policies: list[dict]) -> str:
    rows = [("policy", "delay ms", "lifts", "95% CI")]
    for p in policies:
        rows += [(p["path"], str(d["delay_ms"]), f"{d['successes']}/{d['n']}", f"{d['ci'][0]:.2f}-{d['ci'][1]:.2f}")
                 for d in p["delays"]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)


def main(argv=None, *, seeds=DEV_V2, levels_ms=LEVELS_MS, policy_factory=load_delayed_policy,
         plain_factory=load_policy) -> int:
    parser = argparse.ArgumentParser(prog="rll.latency_scores", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--policy", action="append", required=True, help="a policy folder (repeatable)")
    parser.add_argument("--scene", default="standard", choices=sorted(SCENES), help="the condition scored (default standard)")
    parser.add_argument("--delay-ms", type=int, action="append", help="a delay level (repeatable; default 0 to 300 by 50)")
    args = parser.parse_args(argv)
    started = time.time()
    scene = SCENES[args.scene]
    if args.delay_ms:
        levels_ms = tuple(args.delay_ms)
    steps_of = [delay_steps(ms) for ms in levels_ms]            # refuses a value between control steps before any run
    if not levels_ms or levels_ms[0] != 0:
        raise ValueError("the levels must start at 0 ms: that row is checked against the plain policy")

    problems = null_problems(ConditionEnv(scene), seeds)      # independent of the policy and of the delay
    ok, policies = not problems, []
    for path in args.policy:
        plain = evaluate(plain_factory(path), seeds=seeds, env=ConditionEnv(scene))
        delays = []
        for ms, steps in zip(levels_ms, steps_of):
            result = evaluate(policy_factory(path, steps), seeds=seeds, env=ConditionEnv(scene))
            delays.append({"delay_ms": ms, "delay_steps": steps, "n": result.n, "successes": result.successes,
                           "ci": [result.ci_low, result.ci_high], "per_seed": list(result.per_seed)})
        matches = delays[0]["per_seed"] == list(plain.per_seed)
        ok = ok and matches
        policies.append({"path": path, "plain_successes": plain.successes, "delay0_matches_plain": matches,
                         "delays": delays})

    table = _table(policies)
    folder = new_run_folder(Path(args.runs_dir), "latency-scores")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.latency_scores",
                     *(argv if argv is not None else sys.argv[1:])],
         "condition": scene.name, "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "levels_ms": list(levels_ms),
         "seconds": time.time() - started, "null_problems": problems, "policies": policies, "passed": ok},
        indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
