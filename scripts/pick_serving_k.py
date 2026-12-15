"""Read the six E1 result folders and print "lever" or "no lever". Scores nothing; no GPU.

    env -u PYTHONPATH uv run python scripts/pick_serving_k.py FOLDER FOLDER FOLDER FOLDER FOLDER FOLDER

E1 (docs/research/grand-plan, v15) replays the six demonstration seeds of the old memorize checkpoint, one tray per command
(`--seeds list:...` needs `--tray`): left 9400,9401; middle 9507,9508; right 9611,9612, at `--n-action-steps 10` and at `--n-action-steps 5`.
That is six folders, each a `result.json` of a listed diagnosis (it cannot pass), the same checkpoint, null checks clean.
A K is a lever if it sorted at least 2 of the 6 starts (1 of 6 counts as under 2). The answer only says whether a K variant of the
next run is worth one labelled scoring; it does not choose a serving K. The best K is the one with most successes, a tie goes to the
larger K. One FAIL line on stderr and exit 1 for a missing or malformed file, a wrong seed list, another K, a repeated tray, two
checkpoints, a failed null check, or a count other than six folders.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SEEDS = {"left": [9400, 9401], "middle": [9507, 9508], "right": [9611, 9612]}
KS = (10, 5)
LEVER_AT = 2


class Bad(Exception):
    pass


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def read(folder: str) -> tuple[int, str, int, str]:
    """(K, tray, successes, policy) of one E1 result folder."""
    path = Path(folder) / "result.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Bad(f"{path}: cannot read it as JSON ({type(err).__name__})") from None
    if not isinstance(data, dict):
        raise Bad(f"{path}: not a result file")
    block = data.get("seed_block")
    if not isinstance(block, str) or not block.startswith("list:"):
        raise Bad(f"{path}: seed_block is not a list: diagnosis")
    rows = data.get("trays")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise Bad(f"{path}: expected exactly one tray")
    row = rows[0]
    tray = row.get("tray")
    if tray not in SEEDS:
        raise Bad(f"{path}: tray is not left, middle or right")
    if data.get("seeds") != SEEDS[tray] or block != "list:" + ",".join(map(str, SEEDS[tray])):
        raise Bad(f"{path}: the {tray} tray must score seeds {','.join(map(str, SEEDS[tray]))}")
    n, successes = row.get("n"), row.get("successes")
    if not _is_int(n) or n != len(SEEDS[tray]) or not _is_int(successes) or not 0 <= successes <= n:
        raise Bad(f"{path}: n or successes is not a count of the two seeds")
    execution = data.get("execution")
    k = execution.get("n_action_steps") if isinstance(execution, dict) else None
    if not _is_int(k) or k not in KS:
        raise Bad(f"{path}: n_action_steps must be one of the two settings K=10 and K=5")
    policy = data.get("policy")
    if not isinstance(policy, str) or not policy:
        raise Bad(f"{path}: no policy named")
    problems = data.get("null_problems")
    if not isinstance(problems, list):
        raise Bad(f"{path}: null_problems is not a list")
    if problems:
        raise Bad(f"{path}: the null checks did not pass: {problems}")
    return k, tray, successes, policy


def rows_for(folders: list[str]) -> dict[int, dict[str, int]]:
    if len(folders) != 6:
        raise Bad(f"expected 6 result folders (3 trays x K=10 and K=5), got {len(folders)}")
    found: dict[int, dict[str, int]] = {k: {} for k in KS}
    policies = set()
    for folder in folders:
        k, tray, successes, policy = read(folder)
        if tray in found[k]:
            raise Bad(f"the {tray} tray appears twice at K={k}")
        found[k][tray] = successes
        policies.add(policy)
    if len(policies) != 1:
        raise Bad("the six results are not of one checkpoint")
    return found


def verdict(found: dict[int, dict[str, int]]) -> list[str]:
    lines, totals = [], {}
    for k in KS:
        counts = found[k]
        totals[k] = sum(counts.values())
        lines.append(f"K={k}: " + ", ".join(f"{tray} {counts[tray]}/2" for tray in SEEDS) + f", total {totals[k]}/6")
    best = max(KS, key=lambda k: (totals[k], k))
    if totals[best] >= LEVER_AT:
        lines.append(f"lever: yes, K={best} reached {totals[best]} of 6")
    else:
        lines.append(f"lever: no (no K reached {LEVER_AT} of 6)")
    return lines


def main(argv: list[str]) -> int:
    try:
        print("\n".join(verdict(rows_for(argv))))
    except Bad as err:
        print("FAIL: " + " ".join(str(err).splitlines()), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
