"""Build or compare the S1 success-and-latency table from harness folders.

Success is independently recomputed from failed seeds; policy membership,
task, and run size are cross-checked against other harness fields.  Sentence
and latency have no second source in a harness run and are therefore reported
from its result.json as recorded measurements.

python tools/compare_table.py --diff README.md <run folders>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rll.demo_curve import Bad, read_harness

START = "<!-- compare-table -->"
END = "<!-- /compare-table -->"


def _policy_name(policy: str) -> str:
    """A checkpoint recorded by absolute path is shown from its ``runs/`` folder, so no home directory reaches the README."""
    kind, separator, path = policy.partition(":")
    if separator and path.startswith("/") and "/runs/" in path:
        return f"{kind}:runs/{path.rsplit('/runs/', 1)[1]}"
    return policy


def _markdown(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def build_table(folders: list[Path]) -> str:
    rows = []
    for folder in folders:
        _, cells = read_harness(folder)
        for cell in cells:
            rows.append(
                (
                    cell["policy"],
                    cell["task"],
                    cell["sentence"],
                    cell["successes"],
                    cell["n"],
                    cell["latency_ms"]["p50"],
                    cell["latency_ms"]["p95"],
                    folder.name,
                )
            )
    lines = [
        "| Policy | Task | Sentence | Success | p50 ms | p95 ms | Harness run |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for policy, task, sentence, successes, n, p50, p95, folder in rows:
        lines.append(
            f"| {_markdown(_policy_name(policy))} | {task} | {_markdown(sentence)} | {successes}/{n} | {p50:.2f} | {p95:.2f} | {folder} |"
        )
    return "\n".join(lines)


def _read_marker_table(path: Path) -> str:
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError) as error:
        raise Bad(f"cannot read {path}: {type(error).__name__}") from None
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) >= text.index(END):
        raise Bad(f"{path.name} has no complete compare-table marker block")
    return text.split(START, 1)[1].split(END, 1)[0].strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="compare_table.py")
    parser.add_argument("--diff", type=Path)
    parser.add_argument("run_folders", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        table = build_table(args.run_folders)
        if args.diff is None:
            print(table)
            return 0
        current = _read_marker_table(args.diff)
        if current != table:
            raise Bad(f"compare table in {args.diff.name} differs from regenerated table")
    except Bad as error:
        print(f"FAIL: {error}")
        return 1
    print(f"PASS: compare table matches {args.diff.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
