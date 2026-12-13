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
        "command": ["python", "-m", "rll.sort_harness", "score", "--policy", "x", "--seeds", "tune"],
        "task": "sort",
        "policy": f"lerobot-cuda:{run}/checkpoints/{step}/pretrained_model",
        "seed_block": "tune",
        "seeds": list(SORT_TUNE_SEEDS),
        "trial": None,
        "max_steps": 400,
        "trays": [{"tray": tray, "n": n, "successes": successes, "ci": wilson_interval(successes, n),
                   "episodes": [{"seed": seed, "success": i < successes, "ended": tray if i < successes else "none"}
                                for i, seed in enumerate(SORT_TUNE_SEEDS)],
                   "null": {"n": n, "do_nothing": 0, "random": 2}}],
        "null_problems": [],
        "passed": True,
    }


def write_result(tmp_path, name, data):
    return write_raw_result(tmp_path, name, json.dumps(data))


def write_raw_result(tmp_path, name, content):
    folder = tmp_path / name
    folder.mkdir()
    path = folder / "result.json"
    path.write_text(content, encoding="utf-8")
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


def test_digest_uses_original_json_bytes(tmp_path):
    data = result()
    data["command"] = ["env", "-u", "PYTHONPATH", "MUJOCO_GL=egl", "uv", "run", *data["command"]]
    formatted = json.dumps(data, indent=4, sort_keys=True) + "\n"
    assert formatted != json.dumps(json.loads(formatted))
    write_raw_result(tmp_path, "score", formatted)

    completed = pick(tmp_path, "score")
    assert completed.returncode == 0, completed.stderr or completed.stdout
    output, = (tmp_path / "runs").glob("*/result.json")
    assert json.loads(output.read_text())["inputs"][0]["sha256"] == hashlib.sha256(formatted.encode()).hexdigest()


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


@pytest.mark.parametrize("trial_args", [("--trial", "100"), ("--trial=100",)])
def test_refuses_trial_recorded_in_command(tmp_path, trial_args):
    data = result()
    data["command"].extend(trial_args)
    write_result(tmp_path, "trial", data)
    assert_failure(tmp_path, pick(tmp_path, "trial"), "trial runs")


def test_refuses_trial_with_duplicate_keys(tmp_path):
    data = result()
    data["command"].extend(("--trial", "100"))
    write_raw_result(tmp_path, "trial", '{"trial":100,"passed":false,' + json.dumps(data)[1:])
    assert_failure(tmp_path, pick(tmp_path, "trial"), "duplicate key 'trial'")


def test_refuses_missing_recorded_command(tmp_path):
    data = result(successes=40)
    del data["command"]
    write_result(tmp_path, "score", data)
    assert_failure(tmp_path, pick(tmp_path, "score"), "recorded command")


@pytest.mark.parametrize("command", [
    ["echo", "unrelated"],
    ["echo", "-m", "rll.sort_harness", "score"],
    ["python", "-m", "rll.sort_harness", "check"],
])
def test_refuses_commands_that_do_not_invoke_harness_score(tmp_path, command):
    write_result(tmp_path, "score", result(successes=40) | {"command": command})
    assert_failure(tmp_path, pick(tmp_path, "score"), "rll.sort_harness score")


def test_refuses_wrong_interval(tmp_path):
    data = result(successes=40)
    data["trays"][0]["ci"] = [1, 1]
    write_result(tmp_path, "score", data)
    assert_failure(tmp_path, pick(tmp_path, "score"), "the interval is wrong")


@pytest.mark.parametrize("max_steps", [1, 400.0])
def test_requires_default_episode_length(tmp_path, max_steps):
    write_result(tmp_path, "score", result(successes=40) | {"max_steps": max_steps})
    assert_failure(tmp_path, pick(tmp_path, "score"), "the episodes were not run for 400 steps")


@pytest.mark.parametrize("seed", [9605, 9900.0])
def test_refuses_wrong_episode_seed(tmp_path, seed):
    data = result(successes=34)
    data["trays"][0]["episodes"][0]["seed"] = seed
    write_result(tmp_path, "score", data)
    assert_failure(tmp_path, pick(tmp_path, "score"), "episode seeds")


@pytest.mark.parametrize(("changes", "message"), [
    ({"success": 1}, "success flag"),
    ({"ended": "none"}, "success outside the right tray"),
])
def test_refuses_bad_episode_outcome(tmp_path, changes, message):
    data = result(successes=34)
    data["trays"][0]["episodes"][0].update(changes)
    write_result(tmp_path, "score", data)
    assert_failure(tmp_path, pick(tmp_path, "score"), message)


@pytest.mark.parametrize(("field", "value"), [("successes", 100), ("n", 99)])
def test_refuses_counts_that_disagree_with_episodes(tmp_path, field, value):
    data = result(successes=34)
    data["trays"][0][field] = value
    write_result(tmp_path, "score", data)
    assert_failure(tmp_path, pick(tmp_path, "score"), "n or successes disagree with the episodes")


def test_refuses_aggregate_without_episodes(tmp_path):
    data = result(successes=34)
    del data["trays"][0]["episodes"]
    write_result(tmp_path, "score", data)
    assert_failure(tmp_path, pick(tmp_path, "score"), "episodes")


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
    write_raw_result(tmp_path, "broken", '{"broken":\n')
    assert_failure(tmp_path, pick(tmp_path, "broken"), "broken/result.json")


def test_reports_missing_field_in_one_line(tmp_path):
    data = result()
    del data["trays"][0]["ci"]
    write_result(tmp_path, "broken", data)
    assert_failure(tmp_path, pick(tmp_path, "broken"), "broken/result.json")


def test_reports_missing_folder_in_one_line(tmp_path):
    assert_failure(tmp_path, pick(tmp_path, "missing"), "missing/result.json")


@pytest.mark.parametrize("seed_args", [
    ["--seeds", "held-out"], ["--seeds=dev"], ["--seeds", "tune", "--seeds", "held-out"], [],
    ["--seeds", "tune", "--seeds"],
])
def test_refuses_a_command_that_does_not_ask_for_exactly_the_tune_seeds(tmp_path, seed_args):
    command = ["python", "-m", "rll.sort_harness", "score", "--policy", "x", *seed_args]
    write_result(tmp_path, "score", result() | {"command": command})
    completed = pick(tmp_path, "score")
    assert_failure(tmp_path, completed, "--seeds tune")


@pytest.mark.parametrize("command", [
    ["python", "-m", "rll.sort_harness", "score", "--seeds", "tune"],
    ["python", "-m", "rll.sort_harness", "score", "--policy", "x", "--policy", "y", "--seeds", "tune"],
    ["python", "-m", "rll.sort_harness", "score", "--policy", "x", "--", "--seeds", "tune"],
])
def test_refuses_a_command_with_no_policy_two_policies_or_an_end_of_options_marker(tmp_path, command):
    write_result(tmp_path, "score", result() | {"command": command})
    assert_failure(tmp_path, pick(tmp_path, "score"), "exactly one --policy")


def result_all(step, successes_by_tray, *, run="runs/all-act"):
    data = result(step=step, run=run)
    n = len(SORT_TUNE_SEEDS)
    data["trays"] = [{"tray": tray, "n": n, "successes": k, "ci": wilson_interval(k, n),
                      "episodes": [{"seed": seed, "success": i < k, "ended": tray if i < k else "none"}
                                   for i, seed in enumerate(SORT_TUNE_SEEDS)],
                      "null": {"n": n, "do_nothing": 0, "random": 0}}
                     for tray, k in zip(("left", "middle", "right"), successes_by_tray, strict=True)]
    return data


def test_all_trays_picks_the_most_successes_added_over_the_three_trays(tmp_path):
    first = write_result(tmp_path, "a", result_all("010000", (40, 40, 40)))     # 120
    second = write_result(tmp_path, "b", result_all("020000", (10, 50, 70)))     # 130
    third = write_result(tmp_path, "c", result_all("030000", (60, 30, 40)))      # 130, later step loses the tie
    completed = pick(tmp_path, str(first.parent), str(second.parent), str(third.parent), args=("--tray", "all"))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Chosen step: 20000" in completed.stdout
    saved = json.loads(next((tmp_path / "runs").glob("*-pick-checkpoint/result.json")).read_text())
    assert saved["tray"] == "all" and saved["chosen_step"] == 20000
    assert [row["successes"] for row in saved["inputs"]] == [120, 130, 130] and saved["inputs"][0]["n"] == 300


@pytest.mark.parametrize("change", ["one tray only", "wrong order", "success in another tray", "bad interval", "null fails"])
def test_all_trays_refuses_a_result_that_is_not_the_full_three_tray_check(tmp_path, change):
    data = result_all("010000", (40, 40, 40))
    rows = data["trays"]
    if change == "one tray only":
        data["trays"] = rows[:1]
    elif change == "wrong order":
        data["trays"] = rows[::-1]
    elif change == "success in another tray":
        rows[0]["episodes"][0]["ended"] = "right"
    elif change == "bad interval":
        rows[1]["ci"] = [0.0, 1.0]
    else:
        rows[2]["null"]["do_nothing"] = 5
    folder = write_result(tmp_path, "a", data).parent
    completed = pick(tmp_path, str(folder), args=("--tray", "all"))
    assert completed.returncode == 1 and not (tmp_path / "runs").exists()
    line, = completed.stdout.splitlines()
    assert line.startswith("FAIL: ")


def test_a_single_tray_result_is_still_refused_for_all(tmp_path):
    folder = write_result(tmp_path, "a", result()).parent
    assert_failure(tmp_path, pick(tmp_path, str(folder), args=("--tray", "all")), "all trays in order")
