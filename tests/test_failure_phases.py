import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

from scripts import failure_phases as fp

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "failure_phases.py"


def row(step, ee_cube=0.30, bottom=0.0, grasp=False, in_tray=False):
    return {"step": step, "ee_cube": ee_cube, "bottom": bottom, "grasp": grasp, "in_tray": in_tray}


def episode(rows, success=False, seed=60000, tray="left"):
    return {"tray": tray, "seed": seed, "success": success, "rows": rows}


def test_each_failure_phase_is_the_furthest_one_reached():
    far = [row(i) for i in range(10)]
    near = [row(i, ee_cube=0.02) for i in range(10)]
    held = [row(i, ee_cube=0.01, grasp=True) for i in range(10)]
    lifted = [row(i, ee_cube=0.01, grasp=True, bottom=0.005 * i) for i in range(10)]
    entered = [row(i, ee_cube=0.01, grasp=True, bottom=0.005 * i, in_tray=i == 9) for i in range(10)]
    assert fp.phase(far) == "never_reached"
    assert fp.phase(near) == "reached_no_grasp"
    assert fp.phase(held) == "grasped_not_lifted"
    assert fp.phase(lifted) == "lifted_not_in_tray"
    assert fp.phase(entered) == "in_tray_then_left"


def test_a_grasp_shorter_than_three_steps_is_not_a_grasp():
    rows = [row(0, ee_cube=0.01, grasp=True), row(1, ee_cube=0.01), row(2, ee_cube=0.01, grasp=True)]
    assert fp.phase(rows) == "reached_no_grasp"


def test_lift_is_measured_from_the_first_row():
    rows = [row(i, ee_cube=0.01, grasp=True, bottom=0.50) for i in range(6)]
    assert fp.phase(rows) == "grasped_not_lifted"


def test_count_uses_failed_episodes_only_and_names_every_phase():
    data = {"episodes": [episode([row(0)], success=True), episode([row(0)]), episode([row(0, ee_cube=0.01)])]}
    counts = fp.count(data)
    assert counts["never_reached"] == 1 and counts["reached_no_grasp"] == 1
    assert sum(counts.values()) == 2 and set(counts) == set(fp.PHASES)


def run(tmp_path, text):
    path = tmp_path / "trace.json"
    path.write_text(text, encoding="utf-8")
    return subprocess.run([sys.executable, SCRIPT, str(path)], capture_output=True, text=True, check=False)


def test_prints_a_table_for_a_good_file(tmp_path):
    data = {"result_sha256": "x", "episodes": [episode([row(0)]), episode([row(0)])]}
    done = run(tmp_path, json.dumps(data))
    assert done.returncode == 0, done.stderr
    assert "never_reached" in done.stdout and "2" in done.stdout


@pytest.mark.parametrize("text", [
    "", "{", "[]", "null", '{"episodes": null}', '{"episodes": [null]}', '{"episodes": [{"rows": []}]}',
    '{"episodes": [{"tray": "left", "seed": 1, "success": false, "rows": [{"step": 0}]}]}',
    '{"episodes": [{"tray": "left", "seed": 1, "success": "no", "rows": [{"step": 0, "ee_cube": 0.1, "bottom": 0, "grasp": false, "in_tray": false}]}]}',
    '{"episodes": [{"tray": "left", "seed": 1, "success": false, "rows": [{"step": 0, "ee_cube": "x", "bottom": 0, "grasp": false, "in_tray": false}]}]}',
])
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
