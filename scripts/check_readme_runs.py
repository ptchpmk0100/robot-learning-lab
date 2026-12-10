"""Local check: every `runs/<stamp>-<name>` folder the README cites exists, so a number's source can be opened.

    env -u PYTHONPATH uv run python scripts/check_readme_runs.py [--readme README.md] [--root .]

Prints each missing folder and exits 1 if any is missing. `runs/` is gitignored, so this only means something on the machine
that produced the runs; it does not check that a folder prints the number cited, only that it is there.

It also holds the README text below the `<!-- label-check -->` line to the labelling contract: every "verified" is followed by
`(command, exit N)` (the parenthesis is read up to its first closing bracket, so put the exit status before any nested one), and
a claim never says its script was "not kept" (keep the script or drop the claim). Older sections above the marker are not held to it.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

CITED = re.compile(r"runs/\d{8}T\d{6}Z(?:-\d+)?-[A-Za-z0-9_-]+")
LABEL_MARKER = "<!-- label-check -->"
_VERIFIED = re.compile(r"\bverified\b(?: \(([^)]*)\))?", re.IGNORECASE)
_EXIT = re.compile(r"\bexit \d+")
_COMMAND = re.compile(r"`[^`]+`")
_NOT_KEPT = re.compile(r"\bnot kept\b", re.IGNORECASE)


def missing(readme: Path, root: Path) -> list[str]:
    cited = sorted(set(CITED.findall(readme.read_text())))
    return [c for c in cited if not (root / c).is_dir()]


def label_problems(text: str) -> list[str]:
    """`line N: ...` for each label below the marker that breaks the contract (none if the marker is absent)."""
    lines = text.splitlines(keepends=True)
    marked = [i for i, line in enumerate(lines) if LABEL_MARKER in line]
    if not marked:
        return []
    first = marked[0] + 1                       # index of the first line below the marker
    below = "".join(lines[first:])              # read as one text so a label wrapped over two lines is one label
    problems = []

    def line_of(pos: int) -> tuple[int, str]:
        number = first + below.count("\n", 0, pos)
        return number + 1, lines[number].strip()[:100]

    for found in _VERIFIED.finditer(below):
        if (found.group(1) is None or not _EXIT.search(found.group(1))
                or not _COMMAND.search(found.group(1))):
            number, line = line_of(found.start())
            problems.append(f"{number}: 'verified' without (command, exit N): {line}")
    for found in _NOT_KEPT.finditer(below):
        number, line = line_of(found.start())
        problems.append(f"{number}: 'not kept': keep the script and its command, or drop the claim: {line}")
    return sorted(problems, key=lambda p: int(p.split(":")[0]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    readme = Path(args.readme)
    try:
        text = readme.read_text()
    except (OSError, UnicodeDecodeError) as error:
        print(f"FAIL: cannot read {readme}: {error}")
        return 1
    cited = sorted(set(CITED.findall(text)))
    gone = [folder for folder in cited if not (Path(args.root) / folder).is_dir()]
    for folder in gone:
        print(f"missing: {folder}")
    print(f"{len(gone)} cited run folder(s) missing")
    bad = label_problems(text)
    for problem in bad:
        print(f"{readme.name}:{problem}")
    print(f"{len(bad)} label problem(s) below {LABEL_MARKER}")
    return 1 if gone or bad else 0


if __name__ == "__main__":
    sys.exit(main())
