"""Check the occlusion error and consistency summary on a small result file."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cube_tracking_summary


def write_results(folder, *, include_nees=True):
    episodes = [
        {"fused_max_error_m": 0.001, "camera_max_error_m": 0.004, "hold_max_error_m": 0.002, "fused_mean_nees": 2},
        {"fused_max_error_m": 0.003, "camera_max_error_m": 0.006, "hold_max_error_m": 0.004, "fused_mean_nees": 4},
    ]
    if not include_nees:
        del episodes[1]["fused_mean_nees"]
    (folder / "results.json").write_text(json.dumps({"budget_m": 0.003, "episodes": episodes}))


def test_reports_median_worst_budget_and_nees(tmp_path, capsys):
    write_results(tmp_path)

    assert cube_tracking_summary.main([str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "fused: median 2.00 mm, worst 3.00 mm, over the 3 mm budget on 0 of 2",
        "camera: median 5.00 mm, worst 6.00 mm, over the 3 mm budget on 2 of 2",
        "hold: median 3.00 mm, worst 4.00 mm, over the 3 mm budget on 1 of 2",
        "fused mean NEES: overall 3.00, per seed 2.00 to 4.00 (3 degrees of freedom, ideal about 3)",
    ]
    assert captured.err == ""


def assert_clean_fail(folder, capsys):
    assert cube_tracking_summary.main([str(folder)]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert len(captured.out.splitlines()) == 1
    assert captured.out.startswith("FAIL:")
    assert "Traceback" not in captured.out


def test_malformed_json_reports_one_failure(tmp_path, capsys):
    (tmp_path / "results.json").write_text("{")
    assert_clean_fail(tmp_path, capsys)


@pytest.mark.xfail(strict=True, reason="scripts/cube_tracking_summary.py:25 prints a partial summary before validating NEES")
def test_missing_nees_reports_one_failure(tmp_path, capsys):
    write_results(tmp_path, include_nees=False)
    assert_clean_fail(tmp_path, capsys)
