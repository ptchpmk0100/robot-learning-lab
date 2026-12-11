"""Check that the bars were declared before any trained policy was scored (S1/A3).

    env -u PYTHONPATH uv run python tools/check_bars_first.py docs/BARS.md [--runs-dir runs] [--repo DIR]

Two things are checked:

  1. The bars file declares what the plan says it must, each under a heading with something below it: Seeds, Bars,
     Data-efficiency points, Parameter-study rows, Held-out paraphrase, Held-out use rule.
  2. The bars file is committed, and no run folder that scored a trained policy is older than the commit that FIRST added it.
     A scoring folder is a run folder whose result.json has a cell whose policy is not do-nothing, random or expert. The folder's
     age is the UTC stamp in its name; the file's age is the committer date of its first commit (an edit later, even a
     back-dated one, does not move it).
  3. A sorting score (rll.sort_harness: result.json with "task": "sort" and a "policy") of a trained policy must also be newer
     than the commit that FIRST added the sorting section of the bars file (its heading says "before any policy is trained
     on the sorting scene"). Sorting scores carry no "cells", so rule 2 alone never saw them.

Prints PASS (exit 0), or FAIL with each problem (exit 1). A missing or malformed file is a FAIL line, never a traceback."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

SECTIONS = ("Seeds", "Bars", "Data-efficiency points", "Parameter-study rows", "Held-out paraphrase", "Held-out use rule")
BUILTIN_POLICIES = {"do-nothing", "random", "expert"}
SORT_MARK = "before any policy is trained on the sorting scene"
STAMP = re.compile(r"^(\d{8}T\d{6})Z-")


class BarsError(Exception):
    """A file or the repository cannot be read; the message says why."""


class FailParser(argparse.ArgumentParser):
    def error(self, message):
        raise BarsError(f"usage: {self.prog} BARS [--repo REPO] [--runs-dir RUNS_DIR]: {message}")


def _git(repo: Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], check=False, capture_output=True, text=True)
    except OSError as e:
        raise BarsError(f"cannot run git: {e}") from e
    if r.returncode != 0:
        raise BarsError(f"git {' '.join(args)} failed: {r.stderr.strip() or 'no output'}")
    return r.stdout.strip()


def missing_sections(text: str) -> list[str]:
    """The required headings that are absent or have nothing below them."""
    problems = []
    for name in SECTIONS:
        found = re.findall(rf"^#+\s*{re.escape(name)}\s*$(.*?)(?=^#+\s|\Z)", text, re.MULTILINE | re.DOTALL | re.IGNORECASE)
        if not found:
            problems.append(f"the bars file has no '{name}' heading")
        elif not any(body.strip() for body in found):
            problems.append(f"the '{name}' section of the bars file is empty")
    return problems


def bars_time(repo: Path, bars: Path) -> datetime:
    """The committer date of the first commit that added the file."""
    try:
        relative = bars.resolve().relative_to(repo.resolve())
    except ValueError as e:
        raise BarsError(f"{bars} is not inside {repo}") from e
    try:
        dates = _git(repo, "log", "--diff-filter=A", "--format=%cI", "--", str(relative)).splitlines()
    except BarsError:       # a repository with no commit yet
        dates = []
    if not dates:
        raise BarsError(f"{bars} is not committed yet: the bars must be committed before any trained policy is scored")
    try:
        return datetime.fromisoformat(dates[-1]).astimezone(UTC)
    except ValueError as e:
        raise BarsError(f"cannot read the commit date {dates[-1]!r}") from e


def sorting_bars_time(repo: Path, bars: Path) -> datetime:
    """The committer date of the first commit whose diff added the sorting section's heading."""
    relative = bars.resolve().relative_to(repo.resolve())
    dates = _git(repo, "log", "-S" + SORT_MARK, "--format=%cI", "--", str(relative)).splitlines()
    if not dates:
        raise BarsError(f"{bars} has no committed sorting section (a heading that says '{SORT_MARK}'): "
                        "the sorting bars must be committed before a trained policy is scored on the sorting scene")
    try:
        return datetime.fromisoformat(dates[-1]).astimezone(UTC)
    except ValueError as e:
        raise BarsError(f"cannot read the commit date {dates[-1]!r}") from e


def sorting_policies(result: Path) -> list[str]:
    """The trained policy a sort-harness result scored, or none (another kind of result, or a built-in policy)."""
    try:
        data = json.loads(result.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BarsError(f"cannot read {result}: {e}") from e
    if not isinstance(data, dict) or data.get("task") != "sort":
        return []
    policy = data.get("policy")
    if not isinstance(policy, str) or not policy:
        raise BarsError(f"{result}: a sorting result must name its policy as text")
    return [] if policy in BUILTIN_POLICIES else [policy]


def trained_policies(result: Path) -> list[str]:
    try:
        data = json.loads(result.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BarsError(f"cannot read {result}: {e}") from e
    if isinstance(data, dict) and "cells" not in data:
        if result.parent.name.endswith("-policy-harness"):
            raise BarsError(f"{result}: a policy-harness result must have a 'cells' list")
        return []       # another kind of result (stress scores, policy scores, a gate): not scored through the harness
    cells = data.get("cells") if isinstance(data, dict) else None
    if not isinstance(cells, list) or not all(isinstance(c, dict) and isinstance(c.get("policy"), str) for c in cells):
        raise BarsError(f"{result}: 'cells' must be a list of objects that each name a policy")
    return sorted({c["policy"] for c in cells if c["policy"] not in BUILTIN_POLICIES})


def check(bars: Path, repo: Path, runs_dir: Path):
    try:
        text = bars.read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise BarsError(f"cannot read {bars}: {e}") from e
    if not runs_dir.is_dir():
        raise BarsError(f"no runs folder at {runs_dir}")
    _git(repo, "rev-parse", "--git-dir")
    problems = missing_sections(text)
    declared = bars_time(repo, bars)
    sorting_declared = None
    scored = []
    for result in sorted(runs_dir.glob("*/result.json")):
        policies = trained_policies(result)
        sorting = sorting_policies(result)
        if not policies and not sorting:
            continue
        policies = policies or sorting
        m = STAMP.match(result.parent.name)
        if m is None:
            raise BarsError(f"{result.parent} scored a trained policy but its name has no UTC stamp")
        made = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
        scored.append(result.parent.name)
        if sorting:
            sorting_declared = sorting_declared or sorting_bars_time(repo, bars)
            if made < sorting_declared:
                problems.append(f"{result.parent.name} scored {', '.join(policies)} on the sorting scene at {made:%Y-%m-%d %H:%M}Z, "
                                f"before the sorting bars were committed at {sorting_declared:%Y-%m-%d %H:%M}Z")
        if made < declared:
            problems.append(f"{result.parent.name} scored {', '.join(policies)} at {made:%Y-%m-%d %H:%M}Z, "
                            f"before the bars were committed at {declared:%Y-%m-%d %H:%M}Z")
    return declared, scored, problems


def main(argv=None) -> int:
    parser = FailParser(prog="check_bars_first", description=__doc__)
    parser.add_argument("bars", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    try:
        args = parser.parse_args(argv)
        declared, scored, problems = check(args.bars, args.repo, args.runs_dir)
    except BarsError as e:
        print(f"FAIL: {e}")
        return 1
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"PASS: bars committed {declared:%Y-%m-%d %H:%M}Z, {len(scored)} trained-policy scoring folder(s), none older")
    return 0


if __name__ == "__main__":
    sys.exit(main())
