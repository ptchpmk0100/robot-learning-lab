"""S1/A7c: tools/check_fixlog.py reads docs/FIXLOG.md and fails when a fix commit or a path it names does not exist.

Each test builds a small git repository in a temporary folder, so the checks run on real `git` answers."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "check_fixlog.py"
HEADER = "| id | symptom | evidence | cause | fix commit | re-check |\n|---|---|---|---|---|---|\n"


def git(repo: Path, *args: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "PATH": "/usr/bin:/bin"}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "tests").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "runs" / "20260101T000000Z-thing").mkdir(parents=True)
    (tmp_path / "tests" / "test_a.py").write_text("def test_a(): pass\n")
    git(tmp_path, "add", "tests")
    git(tmp_path, "commit", "-q", "-m", "first")
    (tmp_path / "tests" / "test_b.py").write_text("def test_b(): pass\n")
    git(tmp_path, "add", "tests")
    git(tmp_path, "commit", "-q", "-m", "FIX: b")
    return tmp_path


def head(repo: Path) -> str:
    return git(repo, "rev-parse", "--short", "HEAD")


def log(repo: Path, *rows: str, name="FIXLOG.md") -> Path:
    path = repo / "docs" / name
    path.write_text("# Fix log\n\n<!-- fixlog -->\n" + HEADER + "\n".join(rows) + "\n<!-- /fixlog -->\n")
    return path


def row(*, id="F1", symptom="it crashed", evidence="`runs/20260101T000000Z-thing`", cause="a bug", commit="HEAD",
        recheck="`env -u PYTHONPATH uv run pytest tests/test_b.py -q`"):
    return f"| {id} | {symptom} | {evidence} | {cause} | `{commit}` | {recheck} |"


def run(repo: Path, path: Path):
    return subprocess.run([sys.executable, str(TOOL), str(path), "--repo", str(repo)], check=False,
                          capture_output=True, text=True)


def fixed(repo, **kw):
    kw["commit"] = head(repo) if kw.get("commit", "HEAD") == "HEAD" else kw["commit"]
    return log(repo, row(**kw))


def test_a_log_whose_commit_and_paths_exist_passes(repo):
    r = run(repo, fixed(repo))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout and "F1" in r.stdout


def test_a_missing_commit_fails(repo):
    r = run(repo, fixed(repo, commit="deadbeef"))
    assert r.returncode == 1 and "deadbeef" in r.stdout


def test_a_hash_that_is_a_tree_or_blob_not_a_commit_fails(repo):
    tree = git(repo, "rev-parse", "--short", "HEAD^{tree}")
    assert run(repo, fixed(repo, commit=tree)).returncode == 1


def test_a_commit_not_in_the_history_of_head_fails(repo):
    git(repo, "checkout", "-q", "-b", "other", "HEAD~1")
    (repo / "x.txt").write_text("x")
    git(repo, "add", "x.txt")
    git(repo, "commit", "-q", "-m", "elsewhere")
    elsewhere = head(repo)
    git(repo, "checkout", "-q", "main")
    r = run(repo, fixed(repo, commit=elsewhere))
    assert r.returncode == 1 and "history" in r.stdout


def test_a_missing_evidence_path_fails(repo):
    r = run(repo, fixed(repo, evidence="`runs/20260101T000000Z-gone`"))
    assert r.returncode == 1 and "20260101T000000Z-gone" in r.stdout


def test_evidence_may_name_a_script_or_several_paths(repo):
    (repo / "scripts").mkdir()
    (repo / "scripts" / "probe.py").write_text("")
    r = run(repo, fixed(repo, evidence="`runs/20260101T000000Z-thing`, `scripts/probe.py`"))
    assert r.returncode == 0, r.stdout


def test_evidence_with_no_path_fails(repo):
    assert run(repo, fixed(repo, evidence="we saw it once")).returncode == 1


def test_a_recheck_command_naming_a_missing_file_fails(repo):
    assert run(repo, fixed(repo, recheck="`env -u PYTHONPATH uv run pytest tests/test_nope.py -q`")).returncode == 1


def test_a_recheck_command_with_no_repo_path_fails(repo):
    assert run(repo, fixed(repo, recheck="`echo ok`")).returncode == 1


def test_a_recheck_the_fix_commit_did_not_touch_fails(repo):
    # tests/test_a.py exists, but the fix commit changed only tests/test_b.py: nothing ties the check to the fix
    r = run(repo, fixed(repo, recheck="`env -u PYTHONPATH uv run pytest tests/test_a.py -q`"))
    assert r.returncode == 1 and "did not change" in r.stdout


def test_an_empty_cell_fails(repo):
    for field in ("symptom", "cause"):
        assert run(repo, fixed(repo, **{field: " "})).returncode == 1


def test_a_repeated_id_fails(repo):
    h = head(repo)
    r = run(repo, log(repo, row(commit=h), row(commit=h)))
    assert r.returncode == 1 and "F1" in r.stdout


def test_two_rows_are_both_checked(repo):
    h = head(repo)
    r = run(repo, log(repo, row(id="F1", commit=h), row(id="F2", commit="deadbeef")))
    assert r.returncode == 1 and "F2" in r.stdout and "F1" in r.stdout


# --- malformed input: FAIL and exit 1, never a traceback --------------------------------------------------------

def _clean_fail(r):
    assert r.returncode == 1, r.stdout + r.stderr
    assert "FAIL" in r.stdout and "Traceback" not in r.stdout + r.stderr


def test_missing_log(repo):
    _clean_fail(run(repo, repo / "docs" / "nope.md"))


def test_log_without_the_marked_table(repo):
    path = repo / "docs" / "FIXLOG.md"
    path.write_text("# Fix log\n\nnothing\n")
    _clean_fail(run(repo, path))


def test_log_with_no_rows(repo):
    _clean_fail(run(repo, log(repo)))


def test_a_row_with_the_wrong_number_of_cells(repo):
    _clean_fail(run(repo, log(repo, "| F1 | only | three |")))


def test_a_repo_that_is_not_a_git_repository(tmp_path):
    (tmp_path / "docs").mkdir()
    path = tmp_path / "docs" / "FIXLOG.md"
    path.write_text("<!-- fixlog -->\n" + HEADER + row(commit="abc1234") + "\n<!-- /fixlog -->\n")
    _clean_fail(run(tmp_path, path))


def test_a_commit_cell_that_is_not_a_hash(repo):
    _clean_fail(run(repo, fixed(repo, commit="not a hash; rm -rf")))


def test_a_commit_cell_that_looks_like_a_git_option(repo):
    _clean_fail(run(repo, fixed(repo, commit="--help")))


def test_a_path_that_climbs_out_of_the_repo_fails(repo):
    _clean_fail(run(repo, fixed(repo, evidence="`../../etc/passwd`")))


def test_the_committed_log_parses():
    path = Path(__file__).resolve().parent.parent / "docs" / "FIXLOG.md"
    if not path.exists():
        pytest.skip("docs/FIXLOG.md not written yet")
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_fixlog", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_fixlog"] = mod
    spec.loader.exec_module(mod)
    assert mod.read_log(path)
