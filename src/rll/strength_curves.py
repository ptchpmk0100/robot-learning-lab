"""`python -m rll.strength_curves --stress-result RESULT --policy DIR [--policy DIR ...]`: each kept stress condition of a
stress_scores result at 1/3, 2/3 and 1 of its final range (scaled by the rule of `Condition.halved`, fixed before any
run), scoring the gate expert of that condition, the null checks and each policy folder on development v2 seeds. A
policy's break point is the first strength where it lifts fewer than 90 of 100 (the expert's gate). Writes a new folder
under runs/ with result.json and table.txt. Exit 1 if the expert misses the gate at any strength or a null check fails;
a policy's low score is a measurement, not a failure.

`python -m rll.strength_curves check RESULT`: recompute the verdict and the break points of a result.json from its
counts; prints PASS or FAIL, exit 1 on a disagreement or a malformed file."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

from teleop_il.evaluation import evaluate

from rll.condition import Condition
from rll.condition_env import ConditionEnv
from rll.experts import AwareExpert, ReactiveExpert
from rll.gate import GATE_MIN_SUCCESSES, lifts_at_least, null_problems
from rll.policy_scores import load_policy
from rll.run_folder import new_run_folder
from rll.seeds import DEV_V2

STRENGTHS = (1 / 3, 2 / 3, 1.0)
EXPERTS = {"aware": AwareExpert, "reactive": ReactiveExpert}
_AXES = {f.name for f in fields(Condition)} - {"name"}


class Malformed(ValueError):
    pass


def break_point(scores) -> float | None:
    """The first strength (in increasing order) whose (strength, successes, n) misses the gate; None if none does."""
    for strength, successes, n in sorted(scores):
        if not lifts_at_least(successes, n, GATE_MIN_SUCCESSES):
            return strength
    return None


def _conditions(path) -> list[tuple[Condition, str]]:
    """The kept conditions of a stress_scores result with a range to scale, each with its gate expert's name."""
    try:
        entries = json.loads(Path(path).read_text())["conditions"]
        out = []
        for e in entries:
            if e["status"] != "kept":
                continue
            final, expert = e["final"], e["expert"]
            if not isinstance(final, dict) or expert not in EXPERTS or not set(final) <= _AXES:
                raise Malformed(f"bad entry {e.get('name')!r}")
            ranges = {k: (float(v[0]), float(v[1])) for k, v in final.items() if len(v) == 2}
            if len(ranges) != len(final):
                raise Malformed(f"a range of {e['name']!r} is not two numbers")
            if ranges:
                out.append((Condition(str(e["name"]), **ranges), expert))
        return out
    except Malformed:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise Malformed(f"{type(exc).__name__}: {exc}") from exc


def _ranges(c: Condition) -> dict:
    return {k: list(v) for k, v in c.changed_axes().items()}


def _table(conditions: list[dict]) -> str:
    rows = [("condition", "strength", "range", "expert", "null checks", "policy", "lifts", "break point")]
    for c in conditions:
        for i, s in enumerate(c["strengths"]):
            rng = ", ".join(f"{k} {lo:.4g}..{hi:.4g}" for k, (lo, hi) in s["range"].items())
            null = "pass" if not s["null_problems"] else "FAIL"
            ex = f"{s['expert']['successes']}/{s['expert']['n']} ({c['expert']})"
            for p in c["policies"] or [None]:
                lifts = "" if p is None else f"{p['scores'][i]['successes']}/{p['scores'][i]['n']}"
                bp = "" if p is None else ("none" if p["break_point"] is None else f"{p['break_point']:.2f}")
                rows.append((c["name"], f"{s['strength']:.2f}", rng, ex, null, "" if p is None else p["path"], lifts, bp))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in rows)


def _verdict(conditions: list[dict]) -> bool:
    return all(lifts_at_least(s["expert"]["successes"], s["expert"]["n"], GATE_MIN_SUCCESSES) and not s["null_problems"]
               for c in conditions for s in c["strengths"])


def check(path) -> int:
    """Recompute the verdict and every break point from the counts of a result.json; FAIL on any disagreement."""
    try:
        result = json.loads(Path(path).read_text())
        conditions, problems = result["conditions"], []
        for c in conditions:
            strengths = [s["strength"] for s in c["strengths"]]
            for s in c["strengths"]:
                if not isinstance(s["null_problems"], list) or s["expert"]["n"] <= 0:
                    raise Malformed(f"bad strength entry in {c['name']!r}")
            for p in c["policies"]:
                if len(p["scores"]) != len(strengths):
                    raise Malformed(f"{p['path']!r} on {c['name']!r} has {len(p['scores'])} scores")
                bp = break_point([(st, sc["successes"], sc["n"]) for st, sc in zip(strengths, p["scores"])])
                if bp != p["break_point"]:
                    problems.append(f"{c['name']}/{p['path']}: break point {p['break_point']} but the counts give {bp}")
        verdict = _verdict(conditions)
        if verdict is not result["passed"]:
            problems.append(f"passed is {result['passed']} but the counts give {verdict}")
        if not verdict:
            problems.append("the expert misses the gate or a null check fails at some strength")
    except Malformed as exc:
        problems = [f"malformed result: {exc}"]
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        problems = [f"malformed result: {type(exc).__name__}: {exc}"]
    for p in problems:
        print(f"FAIL: {p}")
    if not problems:
        print(f"PASS: {path}")
    return 1 if problems else 0


def main(argv=None, *, seeds=DEV_V2, policy_factory=load_policy, expert_factories=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["check"]:
        if len(argv) != 2:
            print("FAIL: usage: python -m rll.strength_curves check RESULT")
            return 1
        return check(argv[1])
    parser = argparse.ArgumentParser(prog="rll.strength_curves", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--stress-result", required=True, help="a stress_scores result.json (final ranges, gate experts)")
    parser.add_argument("--policy", action="append", default=[], help="a policy folder (repeatable)")
    args = parser.parse_args(argv)
    experts = expert_factories or EXPERTS
    started = time.time()
    try:
        kept = _conditions(args.stress_result)
    except Malformed as exc:
        print(f"FAIL: malformed stress result {args.stress_result}: {exc}")
        return 1

    out = []
    for condition, expert in kept:
        strengths, scores = [], {path: [] for path in args.policy}
        for strength in STRENGTHS:
            c = condition.scaled(strength)
            env = ConditionEnv(c)
            r = evaluate(experts[expert](), seeds=seeds, env=env)
            strengths.append({"strength": strength, "range": _ranges(c),
                              "expert": {"successes": r.successes, "n": r.n, "ci": [r.ci_low, r.ci_high]},
                              "null_problems": null_problems(env, seeds)})
            for path in args.policy:
                p = evaluate(policy_factory(path), seeds=seeds, env=ConditionEnv(c))
                scores[path].append({"successes": p.successes, "n": p.n, "ci": [p.ci_low, p.ci_high]})
        policies = [{"path": path, "scores": s,
                     "break_point": break_point([(st, x["successes"], x["n"]) for st, x in zip(STRENGTHS, s)])}
                    for path, s in scores.items()]
        out.append({"name": condition.name, "expert": expert, "final": _ranges(condition),
                    "strengths": strengths, "policies": policies})

    ok = _verdict(out)
    table = _table(out)
    folder = new_run_folder(Path(args.runs_dir), "strength-curves")
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.strength_curves", *argv],
         "stress_result": args.stress_result, "strengths": list(STRENGTHS), "gate_per_100": GATE_MIN_SUCCESSES,
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "seconds": time.time() - started,
         "conditions": out, "passed": ok}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
