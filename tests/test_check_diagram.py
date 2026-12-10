"""S1/A3b: tools/check_diagram.py fails when a node of docs/ARCHITECTURE.md names a path or a name that does not exist."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "check_diagram.py"

NODES = {
    "S": "Task sentence",
    "I": "Camera image 96x128",
    "Q": "Joint state, six numbers",
    "P": "Policy: ACT or SmolVLA<br>`src/mod.py::Policy`",
    "C": "Action chunk",
    "T": "Joint targets",
    "M": "Simulator<br>`src/mod.py::Sim`",
    "K": "Independent checker<br>`src/mod.py::success`",
    "R": "Run folder<br>`runs/`",
}
EDGES = ["S --> P", "I --> P", "Q --> P", "P --> C", "C -->|first action| T", "T --> M", "M --> K", "K --> R"]


def diagram(nodes=None, edges=None, extra="") -> str:
    nodes = NODES if nodes is None else nodes
    edges = EDGES if edges is None else edges
    body = "\n".join(f'    {k}["{v}"]' for k, v in nodes.items()) + "\n" + "\n".join(f"    {e}" for e in edges)
    return f"# Architecture\n\n```mermaid\nflowchart LR\n{body}\n```\n{extra}"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "src" / "mod.py").write_text("class Policy: pass\nclass Sim: pass\ndef success(): pass\n")
    return tmp_path


def run(repo: Path, text: str | None):
    doc = repo / "docs" / "ARCHITECTURE.md"
    if text is not None:
        doc.write_text(text)
    return subprocess.run([sys.executable, str(TOOL), str(doc), "--repo", str(repo)], check=False, capture_output=True, text=True)


def clean_fail(r):
    assert r.returncode == 1, r.stdout + r.stderr
    assert "FAIL" in r.stdout and "Traceback" not in r.stdout + r.stderr


def test_a_diagram_whose_paths_and_names_exist_passes(repo):
    r = run(repo, diagram())
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout and "src/mod.py::Policy" in r.stdout


def test_a_node_naming_a_missing_path_fails(repo):
    nodes = {**NODES, "M": "Simulator<br>`src/gone.py::Sim`"}
    r = run(repo, diagram(nodes))
    assert r.returncode == 1 and "src/gone.py" in r.stdout


def test_a_node_naming_a_missing_run_folder_path_fails(repo):
    nodes = {**NODES, "R": "Run folder<br>`runs/nothing/`"}
    assert run(repo, diagram(nodes)).returncode == 1


def test_a_name_that_is_not_in_the_file_fails(repo):
    nodes = {**NODES, "K": "Independent checker<br>`src/mod.py::no_such_function`"}
    r = run(repo, diagram(nodes))
    assert r.returncode == 1 and "no_such_function" in r.stdout


def test_a_name_must_match_a_whole_word(repo):
    nodes = {**NODES, "K": "Independent checker<br>`src/mod.py::succ`"}     # a prefix of `success`
    assert run(repo, diagram(nodes)).returncode == 1


@pytest.mark.parametrize("key,concept", [("S", "sentence"), ("I", "image"), ("Q", "state"), ("C", "action chunk"),
                                         ("T", "joint targets"), ("K", "checker"), ("R", "run folder")])
def test_a_required_part_missing_from_the_diagram_fails(repo, key, concept):
    nodes = {k: v for k, v in NODES.items() if k != key}
    edges = [e for e in EDGES if key not in e.replace("-->", " ").split()]
    r = run(repo, diagram(nodes, edges))
    assert r.returncode == 1 and concept in r.stdout.lower()


def test_a_required_concept_must_be_a_whole_phrase_not_a_substring(repo):
    nodes = {**NODES, "Q": "Statement, six numbers"}
    r = run(repo, diagram(nodes))
    assert r.returncode == 1
    assert "state" in r.stdout.lower()


def test_usage_error_starts_with_fail():
    r = subprocess.run([sys.executable, str(TOOL)], check=False, capture_output=True, text=True)
    assert r.returncode == 1
    assert r.stdout.startswith("FAIL:")


def test_an_edge_to_a_node_that_is_not_declared_fails(repo):
    r = run(repo, diagram(edges=[*EDGES, "R --> Z"]))
    assert r.returncode == 1 and "Z" in r.stdout


def test_a_declared_node_with_no_edge_fails(repo):
    nodes = {**NODES, "X": "Orphan"}
    r = run(repo, diagram(nodes))
    assert r.returncode == 1 and "X" in r.stdout


def test_the_blocks_table_is_checked_too(repo):
    table = ("\n<!-- arch-blocks -->\n| block | file | name |\n|---|---|---|\n"
             "| state projection | `src/mod.py` | Policy |\n<!-- /arch-blocks -->\n")
    assert run(repo, diagram(extra=table)).returncode == 0
    bad = table.replace("| Policy |", "| missing_block |")
    r = run(repo, diagram(extra=bad))
    assert r.returncode == 1 and "missing_block" in r.stdout
    assert run(repo, diagram(extra=table.replace("src/mod.py", "src/none.py"))).returncode == 1


def test_a_path_that_climbs_out_of_the_repo_fails(repo):
    nodes = {**NODES, "R": "Run folder<br>`runs/`<br>`../../etc/passwd`"}
    clean_fail(run(repo, diagram(nodes)))


def test_no_mermaid_block(repo):
    clean_fail(run(repo, "# Architecture\n\nno diagram\n"))


def test_an_empty_mermaid_block(repo):
    clean_fail(run(repo, "```mermaid\n```\n"))


def test_missing_document(repo):
    doc = repo / "docs" / "ARCHITECTURE.md"
    assert not doc.exists()
    clean_fail(run(repo, None))


def test_a_blocks_table_row_with_the_wrong_number_of_cells(repo):
    table = "\n<!-- arch-blocks -->\n| block | file | name |\n|---|---|---|\n| only | two |\n<!-- /arch-blocks -->\n"
    clean_fail(run(repo, diagram(extra=table)))


def test_a_binary_file_as_the_named_file(repo):
    (repo / "src" / "blob.bin").write_bytes(b"\xff\xfe\x00")
    nodes = {**NODES, "M": "Simulator<br>`src/blob.bin::Sim`"}
    clean_fail(run(repo, diagram(nodes)))


def test_the_committed_document_parses():
    doc = Path(__file__).resolve().parent.parent / "docs" / "ARCHITECTURE.md"
    if not doc.exists():
        pytest.skip("docs/ARCHITECTURE.md not written yet")
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_diagram", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_diagram"] = mod
    spec.loader.exec_module(mod)
    nodes, edges = mod.read_diagram(doc.read_text())
    assert nodes and edges
