import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from teleop_il.evaluation import wilson_interval

from rll.seeds import SORT_DEV_SEEDS, SORT_HELD_OUT_SEEDS, SORT_TUNE_SEEDS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pick_checkpoint.py"


def result(step="010000", successes=61, *, run="runs/right-act", tray="right"):
    n = len(SORT_TUNE_SEEDS)
    return {
        "task": "sort",
        "policy": f"lerobot-cuda:{run}/checkpoints/{step}/pretrained_model",
        "seed_block": "tune",
        "seeds": list(SORT_TUNE_SEEDS),
        "trial": None,
        "trays": [{"tray": tray, "n": n, "successes": successes, "ci": wilson_interval(successes, n),
                   "null": {"n": n, "do_nothing": 0, "random": 2}}],
        "null_problems": [],
        "passed": True,
    }


def write_result(tmp_path, name, data):
    folder = tmp_path / name
    folder.mkdir()
    path = folder / "result.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def pick(tmp_path, *folders, args=()):
    return subprocess.run([sys.executable, str(SCRIPT), "--results", ",".join(folders), *args],
                          check=False, cwd=tmp_path, capture_output=True, text=True)


def assert_failure(tmp_path, completed, message):
    assert completed.returncode == 1
    line, = completed.stdout.splitlines()
    assert line.startswith("FAIL: ") and message in line
    assert completed.stderr == ""
    assert not (tmp_path / "runs").exists()


def test_selects_highest_successes_and_records_input_digests(tmp_path):
    better = result(step="020000", successes=74)
    paths = [write_result(tmp_path, "better", better), write_result(tmp_path, "worse", result())]
    completed = pick(tmp_path, "better", "worse")
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "Chosen step: 20000" in completed.stdout
    lo, hi = better["trays"][0]["ci"]
    assert f"74/100  {lo:.2f}-{hi:.2f}" in completed.stdout
    assert completed.stdout.index("61/100") < completed.stdout.index("74/100")
    folder, = (tmp_path / "runs").iterdir()
    assert folder.name.endswith("-pick-checkpoint")
    output = folder / "result.json"
    saved = output.read_bytes()
    selection = json.loads(saved)
    assert selection["chosen_step"] == 20000
    assert selection["tray"] == "right"
    assert selection["training_run"] == "runs/right-act"
    assert f"Rule: {selection['rule']}" in completed.stdout
    assert [(entry["folder"], entry["sha256"]) for entry in selection["inputs"]] == [
        (path.parent.name, hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths
    ]

    assert pick(tmp_path, "better", "worse").returncode == 0
    assert len(list((tmp_path / "runs").iterdir())) == 2
    assert output.read_bytes() == saved


def test_tie_goes_to_earlier_step_for_requested_tray(tmp_path):
    write_result(tmp_path, "late", result(step="100000", tray="left"))
    write_result(tmp_path, "early", result(step="090000", tray="left"))
    completed = pick(tmp_path, "late", "early", args=("--tray", "left"))
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "Chosen step: 90000" in completed.stdout


@pytest.mark.parametrize(("block", "seeds"), [
    ("dev", SORT_DEV_SEEDS), ("held-out", SORT_HELD_OUT_SEEDS),
    ("tune", SORT_DEV_SEEDS), ("tune", SORT_TUNE_SEEDS[:-1]),
])
def test_requires_the_full_tune_block(tmp_path, block, seeds):
    write_result(tmp_path, "score", result() | {"seed_block": block, "seeds": list(seeds)})
    assert_failure(tmp_path, pick(tmp_path, "score"), "tune seed block")


def test_refuses_trial_even_with_the_full_seed_block(tmp_path):
    write_result(tmp_path, "trial", result() | {"trial": len(SORT_TUNE_SEEDS), "passed": False})
    assert_failure(tmp_path, pick(tmp_path, "trial"), "trial")


@pytest.mark.parametrize(("hold", "random", "problems", "passed"), [
    (1, 2, [], True), (0, 3, [], True), (0, 2, ["null problem"], False),
])
def test_refuses_failed_null_checks(tmp_path, hold, random, problems, passed):
    data = result() | {"null_problems": problems, "passed": passed}
    data["trays"][0]["null"].update(do_nothing=hold, random=random)
    write_result(tmp_path, "score", data)
    assert_failure(tmp_path, pick(tmp_path, "score"), "null checks")


def test_refuses_mixed_training_runs(tmp_path):
    write_result(tmp_path, "first", result())
    write_result(tmp_path, "second", result(run="runs/another-act"))
    assert_failure(tmp_path, pick(tmp_path, "first", "second"), "same training run")


def test_refuses_mixed_trays(tmp_path):
    write_result(tmp_path, "first", result())
    write_result(tmp_path, "second", result(tray="left"))
    assert_failure(tmp_path, pick(tmp_path, "first", "second"), "right tray alone")


def test_refuses_last_and_asks_for_numbered_folder(tmp_path):
    write_result(tmp_path, "score", result(step="last"))
    assert_failure(tmp_path, pick(tmp_path, "score"), "use the numbered checkpoint folder")


def test_reports_malformed_json_in_one_line(tmp_path):
    path = write_result(tmp_path, "broken", result())
    path.write_text('{"broken":\n', encoding="utf-8")
    assert_failure(tmp_path, pick(tmp_path, "broken"), "broken/result.json")


def test_reports_missing_field_in_one_line(tmp_path):
    data = result()
    del data["trays"][0]["ci"]
    write_result(tmp_path, "broken", data)
    assert_failure(tmp_path, pick(tmp_path, "broken"), "broken/result.json")


def test_reports_missing_folder_in_one_line(tmp_path):
    assert_failure(tmp_path, pick(tmp_path, "missing"), "missing/result.json")
