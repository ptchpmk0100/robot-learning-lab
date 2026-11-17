"""`python -m rll.b2_verdict BASELINE.json NEW.json`: the B2 pass rule applied to two policy_scores result files, each
holding the three training seeds. The rule was fixed before any retrained number existed (G1, Q9 and Q12), on the mean
of the three seeds: every condition whose baseline mean is under 90 of 100 must reach 90; `standard` may lose at most 3
points; the null checks must pass. Per-seed minima are printed for every condition and are not part of the rule.
Exit 0 if the rule holds, 10 if not, 2 if the two files cannot be compared."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rll.run_folder import new_run_folder

TARGET, STANDARD_LOSS_MAX, N_SEEDS = 90.0, 3.0, 3


def _per_100(result: dict) -> dict[str, list[float]]:
    policies = result["policies"]
    if len(policies) != N_SEEDS:
        raise ValueError(f"{len(policies)} policies, {N_SEEDS} expected")
    names = [[c["name"] for c in p["conditions"]] for p in policies]
    if any(n != names[0] for n in names) or not names[0]:
        raise ValueError("the policies do not share one non-empty list of conditions")
    return {name: [100.0 * p["conditions"][i]["successes"] / p["conditions"][i]["n"] for p in policies]
            for i, name in enumerate(names[0])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.b2_verdict", description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("new")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args(argv)
    base_file, new_file = (json.loads(Path(p).read_text()) for p in (args.baseline, args.new))
    try:
        base, new = _per_100(base_file), _per_100(new_file)
        if list(base) != list(new):
            raise ValueError(f"conditions differ: {list(base)} against {list(new)}")
    except ValueError as err:
        print(f"INPUT ERROR: {err}", file=sys.stderr)
        return 2
    problems, lines = [], []
    for name in base:
        b, n = sum(base[name]) / N_SEEDS, sum(new[name]) / N_SEEDS
        bound = b < TARGET
        lines.append(f"{name}: baseline mean {b:.1f} (min {min(base[name]):.0f}), new mean {n:.1f} "
                     f"(min {min(new[name]):.0f}){'  [bound by the rule]' if bound else ''}")
        if bound and n < TARGET:
            problems.append(f"{name}: mean {n:.1f} is under {TARGET:.0f}")
        if name == "standard" and n < b - STANDARD_LOSS_MAX:
            problems.append(f"standard: mean {n:.1f} lost more than {STANDARD_LOSS_MAX:.0f} points from {b:.1f}")
    if not new_file["passed"]:
        problems.append("the null checks of the new scores failed")
    if not base_file["passed"]:
        problems.append("the null checks of the baseline scores failed")
    passed = not problems
    text = "\n".join(lines + [f"{'PASS' if passed else 'FAIL'}" + ("" if passed else ": " + "; ".join(problems))])
    folder = new_run_folder(Path(args.runs_dir), "b2-verdict")
    (folder / "verdict.txt").write_text(text + "\n")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.b2_verdict",
                     *(argv if argv is not None else sys.argv[1:])],
         "baseline": args.baseline, "new": args.new, "baseline_per_100": base, "new_per_100": new,
         "problems": problems, "passed": passed}, indent=2) + "\n")
    print(text)
    print(f"verdict folder: {folder}")
    return 0 if passed else 10


if __name__ == "__main__":
    sys.exit(main())
