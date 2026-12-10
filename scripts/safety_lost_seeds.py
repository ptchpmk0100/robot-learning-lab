"""J1 diagnostic: replay the seeds a policy lifted unfiltered and lost behind the safety filter, one line each.

    env -u PYTHONPATH uv run python scripts/safety_lost_seeds.py --result runs/<stamp>-safety-scores --stress-result \
        runs/20261116T162305Z-stress-scores/result.json [--policy-index 0]

Prints one summary line per row of a `rll.safety_scores` result.json (lifts, seeds lost and gained, worst state excess with and
without the filter), then replays the `only_unfiltered` seeds of each stress row behind the filter, printing the final
gripper-frame and cube positions, the lift and the filter's intervention counts. Fault rows are skipped (they need
the fault wrapper, which the scorer applies). Writes nothing; the numbers it prints are a claim until quoted with this command.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from teleop_il.evaluation import MAX_STEPS

from rll.condition_env import ConditionEnv
from rll.limits import Limits
from rll.policy_scores import conditions_from_result, load_policy
from rll.safety_filter import SafetyFilter


def _worst(entry: dict) -> str:
    return "/".join(f"{entry['worst'][k]:.4f}" for k in ("joint", "speed", "workspace"))


def replay_limits(result: dict) -> Limits:
    """The limits the scored filter worked to (`filter_limits`; older results have one `limits` for filter and monitor)."""
    written = result.get("filter_limits", result["limits"])
    return Limits(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in written.items()})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, help="a safety_scores run folder")
    parser.add_argument("--stress-result", required=True, help="the stress_scores result.json the scorer used")
    parser.add_argument("--policy-index", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        result = json.loads((Path(args.result) / "result.json").read_text())
        entry = result["policies"][args.policy_index]
        conditions = {c.name: c for c in conditions_from_result(args.stress_result)}
        limits = replay_limits(result)
        for row in entry["rows"]:
            _worst(row["unfiltered"]), _worst(row["filtered"]), len(row["only_unfiltered"]), len(row["only_filtered"])
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:     # unreadable input
        print(f"FAIL: cannot read {args.result} or {args.stress_result}: {type(error).__name__}: {error}")
        return 1
    print(f"{'row':15s} lifts plain -> filtered, lost, gained, worst state excess plain (joint rad, speed rad/s, workspace m) "
          "and filtered")
    for row in entry["rows"]:
        u, f = row["unfiltered"], row["filtered"]
        print(f"{row['name']:15s} {u['successes']:3d} -> {f['successes']:3d}  lost {len(row['only_unfiltered'])} "
              f"gained {len(row['only_filtered'])}  plain {_worst(u)}  filtered {_worst(f)}")
    for row in entry["rows"]:
        if row["name"] not in conditions:
            continue
        for seed in row["only_unfiltered"]:
            env = ConditionEnv(conditions[row["name"]])
            policy = SafetyFilter(load_policy(entry["path"]), limits)
            obs = env.reset(seed)
            policy.reset()
            for _ in range(MAX_STEPS):
                obs = env.step(policy(obs))
                if env.success():
                    break
            print(f"{row['name']:15s} seed {seed} success {env.success()} interventions {policy.episodes[-1]} "
                  f"ee {env.ee_position().round(3).tolist()} cube {env.cube_position().round(3).tolist()} "
                  f"lift {env.lift_height():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
