"""Apply the BARS execution-horizon rule to saved tune scorings. Reads results, scores nothing.

    env -u PYTHONPATH uv run python scripts/horizon_verdict.py LABEL=runs/<a>-sort-harness [LABEL=...] --baselines a,f

Each argument is LABEL=folder with a result.json (tune seeds, the three trays). The baselines named in --baselines are compared
with each other (a spread above 10 of 300 is printed as a noise warning); a candidate is better only if its tune total is at least 25 of
300 above the BETTER baseline total and no tray is more than 10 of 100 below that baseline's tray. Among the better ones the highest
total wins, a tie goes to the larger n_action_steps (read from the saved command; no flag means 100). One FAIL line and exit 1 when the scorings are not of one checkpoint, a baseline was run with an
execution flag, or on a
file that is not a tune scoring of left, middle and right with 100 episodes each, or whose nulls failed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BAR_TOTAL, BAR_TRAY, NOISE = 25, 10, 10
TRAYS = ("left", "middle", "right")


class Bad(Exception):
    pass


def read(label: str, folder: str) -> dict:
    path = Path(folder) / "result.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["seed_block"] != "tune" or data.get("null_problems"):
            raise Bad(f"{path}: not a tune scoring with passing null checks")
        rows = {row["tray"]: row for row in data["trays"]}
        if set(rows) != set(TRAYS) or any(row["n"] != 100 for row in rows.values()):
            raise Bad(f"{path}: expected left, middle and right with 100 episodes each")
        command = [str(part) for part in data["command"]]
        steps = 100
        for i, part in enumerate(command):
            if part == "--temporal-ensemble" or part.startswith("--temporal-ensemble="):
                steps = 1
            if part == "--n-action-steps" and i + 1 < len(command):
                steps = int(command[i + 1])
            elif part.startswith("--n-action-steps="):
                steps = int(part.split("=", 1)[1])
        ensemble = any(part == "--temporal-ensemble" or part.startswith("--temporal-ensemble=") for part in command)
        return {"label": label, "trays": {t: int(rows[t]["successes"]) for t in TRAYS}, "steps": steps,
                "ensemble": ensemble, "policy": str(data["policy"])}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Bad(f"{path}: {error}") from None


def verdict(runs: list[dict], baselines: list[str]) -> list[str]:
    base = [r for r in runs if r["label"] in baselines]
    if len(base) != len(baselines) or not base:
        raise Bad("every label named in --baselines must be among the scorings")
    if len({r["policy"] for r in runs}) != 1:
        raise Bad("the scorings are not of the same checkpoint: " + "; ".join(sorted({r["policy"] for r in runs})))
    for r in base:
        if r["steps"] != 100 or r["ensemble"]:
            raise Bad(f"baseline {r['label']} was run with an execution flag (n_action_steps {r['steps']}), not the default")
    totals = {r["label"]: sum(r["trays"].values()) for r in runs}
    best = max(base, key=lambda r: totals[r["label"]])
    lines = [f"{r['label']}: n_action_steps {r['steps']}, left {r['trays']['left']}, middle {r['trays']['middle']}, "
             f"right {r['trays']['right']}, total {totals[r['label']]}/300" for r in runs]
    spread = max(totals[r["label"]] for r in base) - min(totals[r["label"]] for r in base)
    if spread > NOISE:
        lines.append(f"NOISE WARNING: the baselines differ by {spread} of 300 (more than {NOISE})")
    lines.append(f"better baseline: {best['label']} ({totals[best['label']]}/300)")
    winners = []
    for r in runs:
        if r["label"] in baselines:
            continue
        gain = totals[r["label"]] - totals[best["label"]]
        worst = max(best["trays"][t] - r["trays"][t] for t in TRAYS)
        ok = gain >= BAR_TOTAL and worst <= BAR_TRAY
        lines.append(f"{r['label']}: {gain:+d} on the better baseline, worst tray {-worst:+d}: {'BETTER' if ok else 'not better'}")
        if ok:
            winners.append(r)
    if winners:
        top = max(winners, key=lambda r: (totals[r["label"]], r["steps"]))
        lines.append(f"winner: {top['label']} (n_action_steps {top['steps']}); score it once on dev")
    else:
        lines.append("no candidate qualifies: no effect of the execution horizon is claimed")
    return lines


def main(argv: list[str]) -> int:
    try:
        if "--baselines" not in argv or argv.index("--baselines") + 1 >= len(argv):
            raise Bad("usage: horizon_verdict.py LABEL=FOLDER ... --baselines a,f")
        at = argv.index("--baselines")
        baselines = [x for x in argv[at + 1].split(",") if x]
        pairs = argv[:at] + argv[at + 2:]
        runs = []
        for pair in pairs:
            label, sep, folder = pair.partition("=")
            if not sep or not label or not folder:
                raise Bad(f"{pair!r}: expected LABEL=FOLDER")
            runs.append(read(label, folder))
        if len({r["label"] for r in runs}) != len(runs):
            raise Bad("labels must be different")
        print("\n".join(verdict(runs, baselines)))
    except Bad as error:
        print("FAIL: " + " ".join(str(error).splitlines()), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
