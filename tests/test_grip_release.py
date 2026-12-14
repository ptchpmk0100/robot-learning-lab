import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

from scripts import grip_release as gr


def row(step, cmd, grasp, bottom=0.0):
    return {"step": step, "ee_cube": 0.01, "bottom": bottom, "grasp": grasp, "in_tray": False, "gripper_cmd": cmd, "gripper_pos": cmd}


def success(close=0.0, jitter=0.0):
    rows = [row(0, 1.0, False)] + [row(i, close + jitter * (i % 2), True, 0.1) for i in range(1, 15)]
    return {"success": True, "rows": rows}


def failure(cmd_before_release):
    rows = [row(0, 1.0, False, 0.0)] + [row(i, 0.0, True, 0.0) for i in range(1, 10)]
    rows += [row(10 + i, cmd_before_release, True, 0.0) for i in range(5)] + [row(15, cmd_before_release, False, 0.0)]
    return {"success": False, "rows": rows}


def data(*episodes):
    return {"episodes": list(episodes)}


def ref():
    return [success(0.0, 0.01), success(0.0, 0.0), success(0.0, 0.02)]


def test_failure_that_opens_before_release_is_opened():
    result = gr.classify(data(*ref(), failure(0.9)))
    assert (result["opened"], result["slip"], result["no claim"]) == (1, 0, 0)


def test_failure_that_keeps_the_closing_command_is_slip():
    result = gr.classify(data(*ref(), failure(0.0)))
    assert (result["opened"], result["slip"], result["no claim"]) == (0, 1, 0)


def test_failure_that_squeezes_harder_is_no_claim():
    result = gr.classify(data(*ref(), failure(-0.9)))
    assert (result["opened"], result["slip"], result["no claim"]) == (0, 0, 1)


def test_open_side_is_read_from_the_start_command():
    low = [success(1.0, 0.01), success(1.0, 0.0), success(1.0, 0.02)]
    for e in low:
        e["rows"][0]["gripper_cmd"] = 0.0
    bad = failure(0.0)
    for r in bad["rows"][1:]:
        r["gripper_cmd"] = 0.0
    result = gr.classify(data(*low, bad))
    assert result["open_sign"] == -1 and result["opened"] == 1


def write(tmp_path, content):
    path = tmp_path / "trace.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return str(path)


def test_main_prints_counts_and_main_finding(tmp_path, capsys):
    episodes = ref() + [failure(0.9) for _ in range(20)]
    assert gr.main([write(tmp_path, data(*episodes))]) == 0
    out = capsys.readouterr().out
    assert "opened 20, slip 0, no claim 0" in out and "main finding: opened" in out


def test_few_failures_are_mixed(tmp_path, capsys):
    assert gr.main([write(tmp_path, data(*ref(), failure(0.9), failure(0.0)))]) == 0
    assert "mixed, no main cause" in capsys.readouterr().out


@pytest.mark.parametrize("content", ["{", "[]", {"episodes": None}, {"episodes": [{"success": True, "rows": []}]},
                                     {"episodes": [success(), success()]}])
def test_bad_file_is_one_fail_line(tmp_path, capsys, content):
    assert gr.main([write(tmp_path, content)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("FAIL: ") and len(captured.err.splitlines()) == 1


def test_old_trace_without_gripper_cmd_is_one_fail_line(tmp_path, capsys):
    old = success()
    for r in old["rows"]:
        del r["gripper_cmd"], r["gripper_pos"]
    assert gr.main([write(tmp_path, data(old, old))]) == 1
    err = capsys.readouterr().err
    assert err.startswith("FAIL: ") and "gripper_cmd" in err and len(err.splitlines()) == 1


def test_missing_file_and_wrong_arguments(tmp_path, capsys):
    assert gr.main([str(tmp_path / "none.json")]) == 1
    assert gr.main([]) == 1
