"""S1/A3: tools/check_bars_first.py fails if a trained policy was scored before the bars file was committed, or if the file
leaves out something it must declare. Each test builds a small git repository with its own commit dates."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "check_bars_first.py"
SECTIONS = ["Seeds", "Bars", "Data-efficiency points", "Parameter-study rows", "Held-out paraphrase", "Held-out use rule"]
BARS_DATE = "2026-12-10T12:00:00+00:00"


def git(repo: Path, *args: str, date: str | None = None) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "PATH": "/usr/bin:/bin"}
    if date:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = date
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env).stdout.strip()


def bars_text(skip: str | None = None, empty: str | None = None) -> str:
    out = ["# Bars\n"]
    for s in SECTIONS:
        if s == skip:
            continue
        out.append(f"## {s}\n\n" + ("" if s == empty else "something declared\n") + "\n")
    return "".join(out)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "runs").mkdir()
    return tmp_path


def commit_bars(repo: Path, text: str | None = None, date: str = BARS_DATE) -> Path:
    path = repo / "BARS.md"
    path.write_text(bars_text() if text is None else text)
    git(repo, "add", "BARS.md")
    git(repo, "commit", "-q", "-m", "bars", date=date)
    return path


def scored_folder(repo: Path, stamp: str, policy: str = "lerobot:models/act_lift") -> Path:
    folder = repo / "runs" / f"{stamp}-policy-harness"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"cells": [{"policy": policy, "task": "lift"}], "passed": True}))
    return folder


def run(repo: Path, path: Path):
    return subprocess.run([sys.executable, str(TOOL), str(path), "--repo", str(repo), "--runs-dir", str(repo / "runs")],
                          check=False, capture_output=True, text=True)


def _clean_fail(r):
    assert r.returncode == 1, r.stdout + r.stderr
    assert "FAIL" in r.stdout and "Traceback" not in r.stdout + r.stderr


def test_bars_committed_before_the_scored_folder_passes(repo):
    path = commit_bars(repo)
    scored_folder(repo, "20261211T090000Z")
    r = run(repo, path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout


def test_a_scored_folder_older_than_the_bars_fails_and_names_it(repo):
    path = commit_bars(repo)
    scored_folder(repo, "20261209T090000Z")
    r = run(repo, path)
    assert r.returncode == 1 and "20261209T090000Z-policy-harness" in r.stdout


def test_the_clock_is_compared_in_utc(repo):
    # 12:00+00:00 is 13:00+01:00: a folder stamped 12:30Z is after it, one stamped 11:30Z is before it
    path = commit_bars(repo, date="2026-12-10T13:00:00+01:00")
    scored_folder(repo, "20261210T123000Z")
    assert run(repo, path).returncode == 0
    scored_folder(repo, "20261210T113000Z")
    assert run(repo, path).returncode == 1


def test_null_and_expert_folders_before_the_bars_are_fine(repo):
    path = commit_bars(repo)
    for stamp, policy in (("20261209T090000Z", "do-nothing"), ("20261209T090100Z", "random"), ("20261209T090200Z", "expert")):
        scored_folder(repo, stamp, policy)
    r = run(repo, path)
    assert r.returncode == 0, r.stdout


def test_one_trained_cell_among_builtins_is_enough_to_fail(repo):
    path = commit_bars(repo)
    folder = scored_folder(repo, "20261209T090000Z", "do-nothing")
    data = json.loads((folder / "result.json").read_text())
    data["cells"].append({"policy": "pipe:python tools/lerobot_policy_server.py --policy models/x", "task": "lift"})
    (folder / "result.json").write_text(json.dumps(data))
    assert run(repo, path).returncode == 1


def test_a_bars_file_that_is_not_committed_fails(repo):
    path = repo / "BARS.md"
    path.write_text(bars_text())
    r = run(repo, path)
    _clean_fail(r)
    assert "not committed" in r.stdout


def test_a_bars_file_edited_after_its_first_commit_keeps_its_first_date(repo):
    path = commit_bars(repo)
    scored_folder(repo, "20261209T090000Z")          # before the bars
    path.write_text(bars_text() + "\nlater edit\n")
    git(repo, "add", "BARS.md")
    git(repo, "commit", "-q", "-m", "edit", date="2026-12-09T08:00:00+00:00")   # a back-dated edit must not hide it
    assert run(repo, path).returncode == 1


@pytest.mark.parametrize("section", SECTIONS)
def test_a_missing_section_fails_and_names_it(repo, section):
    path = commit_bars(repo, bars_text(skip=section))
    r = run(repo, path)
    assert r.returncode == 1 and section in r.stdout


@pytest.mark.parametrize("section", SECTIONS)
def test_an_empty_section_fails(repo, section):
    path = commit_bars(repo, bars_text(empty=section))
    r = run(repo, path)
    assert r.returncode == 1 and section in r.stdout


def test_missing_bars_file(repo):
    _clean_fail(run(repo, repo / "nope.md"))


def test_not_a_git_repository(tmp_path):
    (tmp_path / "runs").mkdir()
    path = tmp_path / "BARS.md"
    path.write_text(bars_text())
    _clean_fail(run(tmp_path, path))


@pytest.mark.parametrize("content", ["not json", "[]", "null", '{"cells": 5}', '{"cells": [3]}', '{"cells": [{"policy": 7}]}'])
def test_a_malformed_result_file_fails(repo, content):
    path = commit_bars(repo)
    folder = repo / "runs" / "20261211T090000Z-policy-harness"
    folder.mkdir()
    (folder / "result.json").write_text(content)
    _clean_fail(run(repo, path))


def test_a_result_file_of_another_kind_is_not_a_scoring_folder(repo):
    """The real runs/ folder holds 53 result.json files with no 'cells' (stress scores, gates, ...): they score no policy here."""
    path = commit_bars(repo)
    folder = repo / "runs" / "20261109T090000Z-stress-scores"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"seeds": [1], "passed": True}))
    assert run(repo, path).returncode == 0


def test_an_older_policy_scores_result_lists_policies_without_cells_and_passes(repo):
    path = commit_bars(repo)
    folder = repo / "runs" / "20261116T172821Z-policy-scores"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"policies": [{"path": "models/x", "conditions": []}]}))
    assert run(repo, path).returncode == 0


def test_a_harness_result_without_cells_fails(repo):
    path = commit_bars(repo)
    folder = repo / "runs" / "20261209T090000Z-policy-harness"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"policies": ["lerobot:/x"]}))
    _clean_fail(run(repo, path))


def test_usage_error_starts_with_fail():
    result = subprocess.run([sys.executable, str(TOOL)], check=False, capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stdout.startswith("FAIL:")


def test_a_result_folder_whose_name_has_no_timestamp_fails(repo):
    path = commit_bars(repo)
    folder = repo / "runs" / "scratch-policy-harness"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"cells": [{"policy": "lerobot:x"}]}))
    _clean_fail(run(repo, path))


def test_folders_without_a_result_file_are_ignored(repo):
    path = commit_bars(repo)
    (repo / "runs" / "20261209T090000Z-colab-spike").mkdir()
    assert run(repo, path).returncode == 0


def test_missing_runs_folder_is_a_fail(repo):
    path = commit_bars(repo)
    r = subprocess.run([sys.executable, str(TOOL), str(path), "--repo", str(repo), "--runs-dir", str(repo / "gone")],
                       check=False, capture_output=True, text=True)
    _clean_fail(r)


# --- the sorting scene: its scores carry no "cells", and its bars were added later than the first bars file -----------------
SORT_MARK = "before any policy is trained on the sorting scene"
SORT_DATE = "2026-12-11T12:00:00+00:00"


def commit_sorting_bars(repo: Path, date: str = SORT_DATE) -> None:
    path = repo / "BARS.md"
    path.write_text(path.read_text() + f"\n## Added 2026-12-11, {SORT_MARK}: bars for sorting\n\n- M, memorize.\n")
    git(repo, "add", "BARS.md")
    git(repo, "commit", "-q", "-m", "sorting bars", date=date)


def sort_folder(repo: Path, stamp: str, policy="lerobot-cuda:runs/x/pretrained_model") -> Path:
    folder = repo / "runs" / f"{stamp}-sort-harness"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"task": "sort", "policy": policy, "trays": [], "passed": True}))
    return folder


def test_a_sorting_score_before_the_sorting_bars_fails_and_names_it(repo):
    path = commit_bars(repo)
    commit_sorting_bars(repo)
    sort_folder(repo, "20261211T100000Z")          # after the first bars file, before the sorting bars
    r = run(repo, path)
    assert r.returncode == 1 and "20261211T100000Z-sort-harness" in r.stdout and "sorting" in r.stdout


def test_a_sorting_score_after_the_sorting_bars_passes_and_is_counted(repo):
    path = commit_bars(repo)
    commit_sorting_bars(repo)
    sort_folder(repo, "20261211T140000Z")
    r = run(repo, path)
    assert r.returncode == 0 and "1 trained-policy scoring folder" in r.stdout


def test_a_sorting_score_of_a_built_in_policy_before_the_sorting_bars_is_fine(repo):
    path = commit_bars(repo)
    commit_sorting_bars(repo)
    sort_folder(repo, "20261211T100000Z", policy="do-nothing")
    assert run(repo, path).returncode == 0


def test_a_sorting_score_when_no_sorting_bars_were_committed_fails(repo):
    path = commit_bars(repo)
    sort_folder(repo, "20261211T140000Z")
    r = run(repo, path)
    assert r.returncode == 1 and "sorting" in r.stdout and "Traceback" not in r.stderr


def test_a_sorting_result_whose_policy_is_not_text_fails(repo):
    path = commit_bars(repo)
    commit_sorting_bars(repo)
    sort_folder(repo, "20261211T140000Z", policy=["lerobot"])
    r = run(repo, path)
    assert r.returncode == 1 and r.stdout.startswith("FAIL") and "Traceback" not in r.stderr


def test_sorting_bars_edited_later_keep_their_first_date(repo):
    path = commit_bars(repo)
    commit_sorting_bars(repo)
    path.write_text(path.read_text() + "\nlater edit\n")
    git(repo, "commit", "-qam", "edit", date="2026-12-12T12:00:00+00:00")
    sort_folder(repo, "20261211T140000Z")
    assert run(repo, path).returncode == 0
