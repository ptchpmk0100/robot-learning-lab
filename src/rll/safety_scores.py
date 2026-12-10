"""`python -m rll.safety_scores --policy DIR`: each policy scored on the stress conditions and three command faults, once
as it is and once behind the safety filter (J1), with a monitor reading limit violations from simulator state in both runs.
Prints one table and writes a new folder under runs/. `--trial N` scores only the first N seeds and always exits 1.
`--seeds tune` scores the safety tuning seeds (7000-7099) and always exits 1: margins are chosen there.
`--filter-variant` changes the numbers the FILTER uses, never the monitor's; `--only ROW` scores some rows and cannot pass.
Exit 0 only if (1) the filtered runs break no limit, (2) the null
policies pass through the filter, (3) no filtered score is below its unfiltered one, and (4) every limit was broken
somewhere by the unfiltered run, so none was left untested."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from teleop_il.evaluation import evaluate

from rll.command_faults import FAULTS, FaultedPolicy
from rll.condition import STANDARD
from rll.condition_env import ConditionEnv
from rll.gate import null_problems
from rll.limit_monitor import MonitoredEnv
from rll.limits import Limits
from rll.policy_scores import CONDITIONS, conditions_from_result, load_policy
from rll.run_folder import new_run_folder
from rll.safety_filter import SafetyFilter
from rll.seeds import DEV_V2, SAFETY_TUNE_SEEDS

LIMIT_TYPES = ("joint", "speed", "workspace")
# J1a: what the filter may change. The monitor's box, speed limit and joint tolerance are not here and do not move.
FILTER_VARIANTS = {"current": {},
                   "wide-box": {"box_slack": (0.005, 0.005, 0.005)},   # the monitor's box minus 5 mm
                   "joint-tolerance": {"inset": -0.01}}                # half of the monitor's 0.02 rad; env clips to range


def filter_limits(limits: Limits, variant: str) -> Limits:
    """The limits the filter works to under `variant`; the monitor keeps `limits`."""
    return replace(limits, **FILTER_VARIANTS[variant])


def _score(policy, condition, seeds, limits):
    """One run under the monitor; returns the harness result and the monitor."""
    env = MonitoredEnv(ConditionEnv(condition), limits)
    return evaluate(policy, seeds=seeds, env=env), env


def _entry(result, env, filt=None) -> dict:
    entry = {"n": result.n, "successes": result.successes, "ci": [result.ci_low, result.ci_high],
             "violations": env.violations(), "worst": {k: max((e[k + "_max"] for e in env.episodes), default=0.0)
                                                       for k in LIMIT_TYPES}}
    if filt is not None:
        eps = filt.episodes
        entry["interventions"] = {"steps": sum(e["steps"] for e in eps), **{k: sum(e[k] for e in eps) for k in LIMIT_TYPES},
                                  "seeds": sum(1 for e in eps if any(e[k] for k in LIMIT_TYPES))}
        entry["interventions"]["fraction_of_steps"] = {k: entry["interventions"][k] / max(entry["interventions"]["steps"], 1)
                                                       for k in LIMIT_TYPES}
    return entry


def _row(name, fault, condition, path, seeds, limits, filter_to, policy_factory, filter_factory) -> dict:
    def policy():
        base = policy_factory(path)
        return base if fault is None else FaultedPolicy(base, fault, limits)

    plain, plain_env = _score(policy(), condition, seeds, limits)
    filt = filter_factory(policy(), filter_to)
    safe, safe_env = _score(filt, condition, seeds, limits)
    only_plain = [s for s, a, b in zip(seeds, plain.per_seed, safe.per_seed) if a and not b]
    only_safe = [s for s, a, b in zip(seeds, plain.per_seed, safe.per_seed) if b and not a]
    return {"name": name, "unfiltered": _entry(plain, plain_env), "filtered": _entry(safe, safe_env, filt),
            "lower": safe.successes < plain.successes, "only_unfiltered": only_plain, "only_filtered": only_safe}


def _table(policies: list[dict]) -> str:
    rows = [("policy", "row", "lifts plain", "lifts filtered", "plain breaks j/s/w", "filtered breaks", "interventions j/s/w",
             "seeds touched")]
    for p in policies:
        for r in p["rows"]:
            u, f = r["unfiltered"]["violations"], r["filtered"]["violations"]
            i = r["filtered"]["interventions"]
            rows.append((p["path"], r["name"], f"{r['unfiltered']['successes']}/{r['unfiltered']['n']}",
                         f"{r['filtered']['successes']}/{r['filtered']['n']}",
                         f"{u['joint']}/{u['speed']}/{u['workspace']}", f"{f['joint']}/{f['speed']}/{f['workspace']}",
                         f"{i['joint']}/{i['speed']}/{i['workspace']}", f"{i['seeds']}/{r['filtered']['n']}"))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)


def main(argv=None, *, seeds=DEV_V2, conditions=CONDITIONS, faults=FAULTS, policy_factory=load_policy,
         filter_factory=SafetyFilter, limits=None, tune_seeds=SAFETY_TUNE_SEEDS) -> int:
    parser = argparse.ArgumentParser(prog="rll.safety_scores", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--conditions-from", help="a stress_scores result.json: score its conditions at their final ranges")
    parser.add_argument("--policy", action="append", required=True, help="a policy folder (repeatable)")
    parser.add_argument("--trial", type=int, metavar="N", help="score only the first N seeds, to try margins; the run is marked "
                        "as a trial in result.json and always exits 1, so it cannot pass for a scored run")
    parser.add_argument("--seeds", choices=("dev", "tune"), default="dev", dest="seed_set",
                        help="tune: the safety tuning seeds; the run is marked and always exits 1")
    parser.add_argument("--filter-variant", choices=tuple(FILTER_VARIANTS), default="current",
                        help="the numbers the filter works to (the monitor's never change)")
    parser.add_argument("--only", action="append", metavar="ROW", help="score only this condition or fault:NAME row "
                        "(repeatable); such a run always exits 1")
    args = parser.parse_args(argv)
    started = time.time()
    if args.seed_set == "tune":
        seeds = tune_seeds
    if args.trial is not None:
        if not 1 <= args.trial <= len(seeds):
            parser.error(f"--trial must be between 1 and {len(seeds)}")
        seeds = seeds[:args.trial]
    limits = limits or Limits.default()
    if args.conditions_from:
        conditions = conditions_from_result(args.conditions_from)

    if args.only:
        known = [c.name for c in conditions] + [f"fault:{f}" for f in faults]
        unknown = [name for name in args.only if name not in known]
        if unknown:
            parser.error(f"--only: no row {', '.join(unknown)}; the rows are {', '.join(known)}")
        conditions = tuple(c for c in conditions if c.name in args.only)
        faults = tuple(f for f in faults if f"fault:{f}" in args.only)
    filter_to = filter_limits(limits, args.filter_variant)

    # The null policies go through the filter on every stress condition (independent of the policy under test).
    null_of = {c.name: null_problems(ConditionEnv(c), seeds, wrap=lambda p: filter_factory(p, filter_to)) for c in conditions}
    policies = []
    for path in args.policy:
        rows = [_row(c.name, None, c, path, seeds, limits, filter_to, policy_factory, filter_factory) for c in conditions]
        rows += [_row(f"fault:{f}", f, STANDARD, path, seeds, limits, filter_to, policy_factory, filter_factory) for f in faults]
        broken = {k for r in rows for k in LIMIT_TYPES if r["unfiltered"]["violations"][k]}
        policies.append({"path": path, "rows": rows, "untested_limits": [k for k in LIMIT_TYPES if k not in broken]})

    rows_all = [r for p in policies for r in p["rows"]]
    checks = {"filtered_clean": all(r["filtered"]["violations"]["seeds"] == 0 for r in rows_all),
              "nulls": not any(null_of.values()),
              "not_lower": not any(r["lower"] for r in rows_all),
              "exercised": not any(p["untested_limits"] for p in policies)}
    mark = "TRIAL" if args.trial is not None else "TUNE" if args.seed_set == "tune" else "SOME ROWS" if args.only else None
    ok = all(checks.values()) and mark is None
    table = _table(policies)
    folder = new_run_folder(Path(args.runs_dir), "safety-scores")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.safety_scores",
                     *(argv if argv is not None else sys.argv[1:])],
         "conditions_from": args.conditions_from, "trial": args.trial, "seed_set": args.seed_set, "only": args.only,
         "filter_variant": args.filter_variant, "filter_limits": asdict(filter_to), "seeds": [seeds[0], seeds[-1]], "n": len(seeds),
         "limits": asdict(limits), "seconds": time.time() - started, "null_problems": null_of, "policies": policies,
         "checks": checks, "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{mark or ('PASS' if ok else 'FAIL')} {checks}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
