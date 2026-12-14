import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

from scripts import demo_retries as dr


def write(folder, index, gripper):
    (folder / "dataset").mkdir(parents=True, exist_ok=True)
    targets = np.zeros((len(gripper), 6))
    targets[:, 5] = gripper
    np.savez(folder / "dataset" / f"episode_{index:05d}.npz", joint_targets=targets)


def test_close_events_counts_open_to_closed_steps():
    assert dr.close_events([1.2, 1.2, -0.1, -0.1, 1.2, -0.1]) == 2
    assert dr.close_events([1.2, -0.1, -0.1, 1.2]) == 1
    assert dr.close_events([1.2, 1.2]) == 0


def test_count_reports_retry_share(tmp_path, capsys):
    write(tmp_path, 0, [1.2, -0.1, -0.1, 1.2])
    write(tmp_path, 1, [1.2, -0.1, 1.2, -0.1, 1.2])
    assert dr.count(tmp_path) == (2, 1)
    assert dr.main([str(tmp_path)]) == 0
    assert "2 episodes, 1 with at least 2 close events (50.0%)" in capsys.readouterr().out


def test_three_valued_gripper_is_refused(tmp_path, capsys):
    write(tmp_path, 0, [1.2, 0.5, -0.1])
    assert dr.main([str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("FAIL: ") and "episode_00000.npz" in err and len(err.splitlines()) == 1


@pytest.mark.parametrize("make", ["empty", "bad shape"])
def test_bad_folders_are_one_fail_line(tmp_path, capsys, make):
    if make == "bad shape":
        (tmp_path / "dataset").mkdir()
        np.savez(tmp_path / "dataset" / "episode_00000.npz", joint_targets=np.zeros((3, 4)))
    assert dr.main([str(tmp_path)]) == 1
    assert capsys.readouterr().err.startswith("FAIL: ")


def test_wrong_arguments(capsys):
    assert dr.main([]) == 1


def test_seeds_flag_lists_the_retry_seeds_in_order(tmp_path, capsys):
    import json
    write(tmp_path, 0, [1.2, -0.1, 1.2, -0.1, 1.2])
    write(tmp_path, 1, [1.2, -0.1, -0.1, 1.2])
    write(tmp_path, 2, [1.2, -0.1, 1.2, -0.1])
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [{"seed": 5103}, {"seed": 5104}, {"seed": 5105}]}))
    assert dr.main(["--seeds", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "5103,5105"


def test_seeds_flag_refuses_a_count_mismatch_in_one_line(tmp_path, capsys):
    import json
    write(tmp_path, 0, [1.2, -0.1])
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [{"seed": 1}, {"seed": 2}]}))
    assert dr.main(["--seeds", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("FAIL: ") and len(err.splitlines()) == 1
