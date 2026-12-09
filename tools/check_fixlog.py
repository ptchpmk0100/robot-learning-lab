"""Check the failure and fix log docs/FIXLOG.md against git and the folder tree (S1/A7c).

    env -u PYTHONPATH uv run python tools/check_fixlog.py docs/FIXLOG.md [--repo DIR]

The log has one marked table (`<!-- fixlog --> ... <!-- /fixlog -->`) with the columns
id | symptom | evidence | cause | fix commit | re-check. A row is checked, not trusted:

  - the fix commit cell is one hash; `git cat-file -e HASH^{commit}` must find a commit, and it must be in the history of HEAD;
  - every path in the evidence cell (run folders, scripts, in backticks) must exist inside the repository, and there must be one;
  - the re-check cell is a command in backticks that names at least one file under tests/, scripts/, tools/ or src/; each
    must exist, and the fix commit must have changed at least one of them (a fix whose re-check it did not touch has nothing
    that ties the check to the fix);
  - no empty cell, no repeated id.

Prints each row's id and what matched, then PASS (exit 0), or FAIL with each problem (exit 1). A malformed log or a folder that
is not a git repository is a FAIL line, never a traceback."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

COLUMNS = ("id", "symptom", "evidence", "cause", "fix commit", "re-check")
HASH = re.compile(r"[0-9a-f]{7,40}")
CODE_PATH = re.compile(r"(?:tests|scripts|tools|src)/[\w./-]+")


class LogError(Exception):
    """The log or the repository cannot be read; the message says why."""


def read_log(path: Path) -> list[dict]:
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise LogError(f"cannot read {path}: {e}") from e
    m = re.search(r"<!-- fixlog -->(.*?)<!-- /fixlog -->", text, re.DOTALL)
    if m is None:
        raise LogError("the log has no <!-- fixlog --> ... <!-- /fixlog --> block")
    rows = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if line.startswith("|") and not re.fullmatch(r"\|[\s\-|:]+\|", line):
            rows.append([c.strip() for c in line.strip("|").split("|")])
    rows = rows[1:]     # the header
    if not rows:
        raise LogError("the log's table has no rows")
    out = []
    for cells in rows:
        if len(cells) != len(COLUMNS):
            raise LogError(f"a row has {len(cells)} cells, expected {len(COLUMNS)}: {cells[:2]}")
        out.append(dict(zip(COLUMNS, cells, strict=True)))
    return out


def _git(repo: Path, *args: str):
    try:
        return subprocess.run(["git", "-C", str(repo), *args], check=False, capture_output=True, text=True)
    except OSError as e:
        raise LogError(f"cannot run git: {e}") from e


def _backticked(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def _inside(repo: Path, relative: str) -> Path | None:
    target = (repo / relative).resolve()
    return target if target.is_relative_to(repo.resolve()) else None


def check_row(repo: Path, row: dict) -> tuple[list[str], list[str]]:
    """(what matched, problems) for one row."""
    ident, matched, problems = row["id"], [], []
    for column in COLUMNS:
        if not row[column].strip():
            problems.append(f"{ident}: the {column} cell is empty")
    if problems:
        return matched, problems

    # the fix commit
    hashes = _backticked(row["fix commit"])
    if len(hashes) != 1 or not HASH.fullmatch(hashes[0]):
        problems.append(f"{ident}: the fix commit cell must be one hash in backticks, got {row['fix commit']!r}")
        commit = None
    else:
        commit = hashes[0]
        if _git(repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            problems.append(f"{ident}: no commit {commit} (git cat-file -e)")
            commit = None
        elif _git(repo, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
            problems.append(f"{ident}: commit {commit} is not in the history of HEAD")
            commit = None
        else:
            matched.append(f"commit {commit}")

    # the evidence
    paths = _backticked(row["evidence"])
    if not paths:
        problems.append(f"{ident}: the evidence cell names no path in backticks")
    for p in paths:
        target = _inside(repo, p)
        if target is None:
            problems.append(f"{ident}: evidence path {p} is outside the repository")
        elif not target.exists():
            problems.append(f"{ident}: evidence path {p} does not exist")
        else:
            matched.append(f"evidence {p}")

    # the re-check command
    commands = _backticked(row["re-check"])
    files = sorted({f for c in commands for f in CODE_PATH.findall(c)})
    if not files:
        problems.append(f"{ident}: the re-check cell names no file under tests/, scripts/, tools/ or src/")
    existing = []
    for f in files:
        target = _inside(repo, f)
        if target is None or not target.exists():
            problems.append(f"{ident}: re-check file {f} does not exist")
        else:
            existing.append(f)
    if existing and commit is not None:
        changed = _git(repo, "show", "--name-only", "--format=", commit)
        if changed.returncode != 0:
            problems.append(f"{ident}: cannot list the files changed by {commit}")
        else:
            touched = set(changed.stdout.split())
            tied = [f for f in existing if f in touched or any(t.startswith(f.rstrip("/") + "/") for t in touched)]
            if tied:
                matched.append(f"re-check {', '.join(tied)}")
            else:
                problems.append(f"{ident}: commit {commit} did not change any file the re-check names ({', '.join(existing)})")
    return matched, problems


def check(path: Path, repo: Path):
    if _git(repo, "rev-parse", "--git-dir").returncode != 0:
        raise LogError(f"{repo} is not a git repository")
    rows = read_log(path)
    seen, results, problems = set(), [], []
    for row in rows:
        if row["id"] in seen:
            problems.append(f"{row['id']}: the id appears more than once")
        seen.add(row["id"])
        matched, found = check_row(repo, row)
        results.append((row["id"], matched))
        problems += found
    return results, problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="check_fixlog", description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="the repository (default: the current folder)")
    args = parser.parse_args(argv)
    try:
        results, problems = check(args.log, args.repo)
    except LogError as e:
        print(f"FAIL: {e}")
        return 1
    for ident, matched in results:
        print(f"{ident}: " + ("; ".join(matched) if matched else "nothing matched"))
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"PASS: {len(results)} fix(es) checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
