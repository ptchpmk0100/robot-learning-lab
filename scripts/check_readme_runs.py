"""Local check: every `runs/<stamp>-<name>` folder the README cites exists, so a number's source can be opened.

    env -u PYTHONPATH uv run python scripts/check_readme_runs.py [--readme README.md] [--root .]

Prints each missing folder and exits 1 if any is missing. `runs/` is gitignored, so this only means something on the machine
that produced the runs; it does not check that a folder prints the number cited, only that it is there.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

CITED = re.compile(r"runs/\d{8}T\d{6}Z(?:-\d+)?-[A-Za-z0-9_-]+")


def missing(readme: Path, root: Path) -> list[str]:
    cited = sorted(set(CITED.findall(readme.read_text())))
    return [c for c in cited if not (root / c).is_dir()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    gone = missing(Path(args.readme), Path(args.root))
    for folder in gone:
        print(f"missing: {folder}")
    print(f"{len(gone)} cited run folder(s) missing")
    return 1 if gone else 0


if __name__ == "__main__":
    sys.exit(main())
