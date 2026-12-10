"""Check docs/ARCHITECTURE.md: every path and name a node cites exists, and the diagram has its required parts (S1/A3b).

    env -u PYTHONPATH uv run python tools/check_diagram.py docs/ARCHITECTURE.md [--repo DIR]

The document holds one ```mermaid flowchart. A node cites code as `path` or `path::Name` in backticks. A path must exist inside
the repository; a Name must occur as a whole word in that file. A marked table (`<!-- arch-blocks --> ... <!-- /arch-blocks -->`,
columns block | file | name) is checked the same way, which is how names from a file outside the repository's own code are tied to
the pinned library that defines them. The diagram must have a node for each of: sentence, image, state, policy, action chunk,
joint targets, simulator, checker, run folder; every edge must join two declared nodes; no node may have no edge.

Prints each path matched and PASS (exit 0), or FAIL with each problem (exit 1). A missing or malformed file is a FAIL line,
never a traceback."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REQUIRED = ("sentence", "image", "state", "policy", "action chunk", "joint targets", "simulator", "checker", "run folder")
CITATION = re.compile(r"`([^`\s]+)`")
PATHLIKE = re.compile(r"[\w./-]*[/.][\w./-]*(?:::\w+)?")


class DiagramError(Exception):
    """The document cannot be read as a diagram; the message says why."""


class FailParser(argparse.ArgumentParser):
    def error(self, message):
        raise DiagramError(f"usage: {self.prog} doc [--repo REPO]: {message}")


def read_diagram(text: str) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """({node id: label}, [(from id, to id)]) of the first mermaid block."""
    m = re.search(r"```mermaid\n(.*?)```", text, re.DOTALL)
    if m is None:
        raise DiagramError("the document has no ```mermaid block")
    body = m.group(1)
    nodes: dict[str, str] = {}
    for ident, label in re.findall(r'(?<![\w"])([A-Za-z_]\w*)\s*\[\s*"(.*?)"\s*\]', body, re.DOTALL):
        nodes[ident] = label
    for ident, label in re.findall(r"(?<![\w\"])([A-Za-z_]\w*)\s*\[([^\"\]]*)\]", body):
        nodes.setdefault(ident, label)
    stripped = re.sub(r'\[\s*".*?"\s*\]|\[[^\]]*\]', "", body, flags=re.DOTALL)
    edges = [(a, b) for a, b in re.findall(r"([A-Za-z_]\w*)\s*(?:-->|---|-\.->|==>)(?:\|[^|]*\|)?\s*([A-Za-z_]\w*)", stripped)]
    if not nodes:
        raise DiagramError("the mermaid block declares no node")
    return nodes, edges


def citations(label: str) -> list[str]:
    return [c for c in CITATION.findall(label) if PATHLIKE.fullmatch(c)]


def check_citation(repo: Path, cite: str) -> str | None:
    """A problem text, or None when the path exists and the name (if any) is in the file."""
    path, _, name = cite.partition("::")
    target = (repo / path).resolve()
    if not target.is_relative_to(repo.resolve()):
        return f"{cite}: the path is outside the repository"
    if not target.exists():
        return f"{cite}: {path} does not exist"
    if name:
        if not target.is_file():
            return f"{cite}: {path} is not a file"
        try:
            text = target.read_text()
        except (OSError, UnicodeDecodeError) as e:
            return f"{cite}: cannot read {path}: {e}"
        if re.search(rf"\b{re.escape(name)}\b", text) is None:
            return f"{cite}: {name} does not occur in {path}"
    return None


def read_blocks(text: str) -> list[tuple[str, str]]:
    m = re.search(r"<!-- arch-blocks -->(.*?)<!-- /arch-blocks -->", text, re.DOTALL)
    if m is None:
        return []
    rows = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if line.startswith("|") and not re.fullmatch(r"\|[\s\-|:]+\|", line):
            rows.append([c.strip().strip("`") for c in line.strip("|").split("|")])
    cites = []
    for cells in rows[1:]:
        if len(cells) != 3:
            raise DiagramError(f"an arch-blocks row has {len(cells)} cells, expected 3: {cells}")
        cites.append((cells[0], f"{cells[1]}::{cells[2]}"))
    return cites


def check(doc: Path, repo: Path):
    try:
        text = doc.read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise DiagramError(f"cannot read {doc}: {e}") from e
    nodes, edges = read_diagram(text)
    matched, problems = [], []
    lowered = " ".join(nodes.values()).lower()
    for concept in REQUIRED:
        if re.search(rf"(?<!\w){re.escape(concept)}(?!\w)", lowered) is None:
            problems.append(f"no node for '{concept}'")
    declared = set(nodes)
    for a, b in edges:
        for end in (a, b):
            if end not in declared:
                problems.append(f"an edge uses {end}, which is not a declared node")
    joined = {x for edge in edges for x in edge}
    for ident in sorted(declared - joined):
        problems.append(f"node {ident} ({nodes[ident][:30]!r}) has no edge")
    cites = [(ident, c) for ident, label in nodes.items() for c in citations(label)]
    cites += [(f"block {name}", c) for name, c in read_blocks(text)]
    for where, cite in cites:
        problem = check_citation(repo, cite)
        (problems if problem else matched).append(problem or f"{where}: {cite}")
    return matched, problems


def main(argv=None) -> int:
    parser = FailParser(prog="check_diagram", description=__doc__)
    parser.add_argument("doc", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    try:
        args = parser.parse_args(argv)
        matched, problems = check(args.doc, args.repo)
    except DiagramError as e:
        print(f"FAIL: {e}")
        return 1
    for line in matched:
        print(f"ok  {line}")
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"PASS: {len(matched)} citation(s) matched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
