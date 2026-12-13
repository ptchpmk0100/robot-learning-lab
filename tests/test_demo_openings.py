import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package
from scripts import demo_openings as do


def test_identical_starts_and_known_spread():
    start = np.zeros((3, 6))
    targets = np.zeros((3, 40, 6))
    targets[1, 10, 2] = 0.5
    result = do.opening_stats(start, targets, [0, 10, 39])
    assert result["start_gap"] == 0.0
    assert result["target_spread"] == {0: 0.0, 10: float(np.std([0, 0.5, 0])), 39: 0.0}


def test_different_starts_are_reported():
    start = np.zeros((2, 6))
    start[1, 3] = 0.25
    assert do.opening_stats(start, np.zeros((2, 40, 6)), [0])["start_gap"] == 0.25


def test_a_step_beyond_the_demonstrations_is_refused():
    import pytest
    with pytest.raises(ValueError, match="step"):
        do.opening_stats(np.zeros((2, 6)), np.zeros((2, 10, 6)), [10])


def _one_fail_line(capsys, argv):
    assert do.main(argv) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("FAIL:")


def test_missing_folder_and_malformed_entries_are_one_fail_line(tmp_path, capsys):
    _one_fail_line(capsys, ["--demos", str(tmp_path / "none"), "--episodes", "0,1"])
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [None, None]}))
    _one_fail_line(capsys, ["--demos", str(tmp_path), "--episodes", "0,1"])


def test_seed_of_10000_or_more_and_one_episode_are_refused(tmp_path, capsys):
    entry = {"file": "e.npz", "seed": 70001, "sentence": "Put the green cube in the left tray."}
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [entry, entry]}))
    _one_fail_line(capsys, ["--demos", str(tmp_path), "--episodes", "0,1"])
    _one_fail_line(capsys, ["--demos", str(tmp_path), "--episodes", "0"])
