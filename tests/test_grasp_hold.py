import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

from scripts import grasp_hold as gh

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "grasp_hold.py"


def row(step, ee_cube=0.01, bottom=0.0, grasp=False, in_tray=False):
    return {"step": step, "ee_cube": ee_cube, "bottom": bottom, "grasp": grasp, "in_tray": in_tray}


def episode(rows, success=False, seed=60000, tray="left"):
    return {"tray": tray, "seed": seed, "success": success, "rows": rows}


def test_hold_numbers_for_a_known_trace():
    rows = [row(0), row(1, grasp=True), row(2, grasp=True), row(3), row(4, grasp=True, bottom=0.01),
            row(5, grasp=True, bottom=0.02), row(6, grasp=True, bottom=0.04), row(7, bottom=0.04)]
    stats = gh.hold_stats(rows)
    assert stats["first_grasp_step"] == 1
    assert stats["longest_hold"] == 3 and stats["grasp_steps"] == 5 and stats["grasp_runs"] == 2
    assert stats["max_rise"] == pytest.approx(0.04)
    assert stats["rise_during_longest_hold"] == pytest.approx(0.04)


def test_a_trace_without_any_grasp_has_no_first_grasp_step():
    stats = gh.hold_stats([row(0), row(1)])
    assert stats["first_grasp_step"] is None and stats["longest_hold"] == 0 and stats["grasp_runs"] == 0


def test_groups_split_successes_from_grasped_not_lifted_and_ignore_other_failures():
    held = [row(i, grasp=True) for i in range(10)]                                    # grasped, never lifted
    lifted_ok = [row(i, grasp=True, bottom=0.01 * i) for i in range(10)]
    never = [row(i, ee_cube=0.3) for i in range(10)]
    data = {"episodes": [episode(held), episode(lifted_ok, success=True), episode(never)]}
    groups = gh.groups(data)
    assert [len(groups[name]) for name in gh.GROUPS] == [1, 1]
    assert groups["grasped_not_lifted"][0]["longest_hold"] == 10 and groups["success"][0]["max_rise"] > 0.05


def test_summary_uses_medians_and_says_when_a_group_is_empty():
    text = gh.summary({"success": [], "grasped_not_lifted": [{"first_grasp_step": 10, "longest_hold": 4,
                       "grasp_steps": 4, "grasp_runs": 1, "max_rise": 0.0, "rise_during_longest_hold": 0.0}]})
    assert "success" in text and "none" in text.split("success")[1].splitlines()[0]
    assert "4" in text


def run(tmp_path, text):
    path = tmp_path / "trace.json"
    path.write_text(text, encoding="utf-8")
    return subprocess.run([sys.executable, SCRIPT, str(path)], capture_output=True, text=True, check=False)


def test_prints_both_groups_for_a_good_file(tmp_path):
    data = {"episodes": [episode([row(i, grasp=True) for i in range(5)]),
                         episode([row(i, grasp=True, bottom=0.01 * i) for i in range(5)], success=True)]}
    done = run(tmp_path, json.dumps(data))
    assert done.returncode == 0, done.stderr
    assert "grasped_not_lifted" in done.stdout and "success" in done.stdout


@pytest.mark.parametrize("text", ["", "{", "[]", '{"episodes": null}', '{"episodes": [null]}',
                                  '{"episodes": [{"success": true, "rows": []}]}',
                                  '{"episodes": [{"success": true, "rows": [{"step": 0}]}]}'])
def test_a_malformed_file_prints_one_fail_line(tmp_path, text):
    done = run(tmp_path, text)
    assert done.returncode == 1 and done.stdout == ""
    line, = done.stderr.splitlines()
    assert line.startswith("FAIL: ")


def test_a_missing_file_prints_one_fail_line(tmp_path):
    done = subprocess.run([sys.executable, SCRIPT, str(tmp_path / "none.json")], capture_output=True, text=True, check=False)
    assert done.returncode == 1
    line, = done.stderr.splitlines()
    assert line.startswith("FAIL: ")
