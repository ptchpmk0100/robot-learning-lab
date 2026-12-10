from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "tools" / "train_summary.py"


def good_row(task="lift", demos=10):
    episodes = ",".join(str(index) for index in range(demos))
    return {
        "task": task, "policy": "act", "demos": demos, "episodes": list(range(demos)),
        "steps_requested": 20000, "steps_done": 20000, "batch_size": 8, "seed": 0,
        "command": ["python", "-m", "lerobot.scripts.lerobot_train", "--policy.type=act",
                    "--policy.push_to_hub=false", f"--dataset.repo_id=local/s1_{task}_images",
                    f"--dataset.episodes=[{episodes}]", "--steps=20000", "--batch_size=8", "--seed=0"],
        "exit": 0,
        "step_s": 0.093, "peak_vram_gb": 3.2, "final_loss": 0.25,
        "checkpoint": f"{task}_act_{demos}-train/checkpoints/020000/pretrained_model",
        "seconds": 100.0,
    }


GOOD_CONFIG = {"input_features": {"observation.state": {"type": "STATE", "shape": [6]},
                                  "observation.images.policy": {"type": "VISUAL", "shape": [3, 96, 128]}},
               "output_features": {"action": {"type": "ACTION", "shape": [6]}}}


def real_log(done=20000, total=20000, loss="0.231", step="20K"):
    return (
        f"Training: {100 * done // total:3d}%|██████████| {done}/{total} [33:55<00:00, 10.96step/s]"
        f"INFO 2026-12-09 15:26:44 ot_train.py:894 step:{step} smpl:160K loss:{loss} grdn:12.0 step_s:0.098 mem_gb:0.95\n"
    )


def make_run(tmp_path, rows=(('lift', 10),)):
    run = tmp_path / "returned"
    run.mkdir(parents=True)
    for task, demos in rows:
        row = good_row(task, demos)
        (run / f"{task}_act_{demos}.json").write_text(json.dumps(row))
        (run / f"{task}_act_{demos}.log").write_text(real_log())
        checkpoint = run / row["checkpoint"]
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text(json.dumps(GOOD_CONFIG))
        with (checkpoint / "model.safetensors").open("wb") as model:
            model.truncate(1_000_001)
        (checkpoint / "train_config.json").write_text(json.dumps({
            "dataset": {"episodes": list(range(demos))},
            "seed": row["seed"], "batch_size": row["batch_size"], "steps": row["steps_requested"],
        }))
    return run


def summary(run, expect="lift:10"):
    return subprocess.run(
        [sys.executable, str(SUMMARY), str(run), "--expect", expect],
        check=False, capture_output=True, text=True,
    )


def assert_fails(result):
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL:" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


def test_good_returned_folder_passes_and_prints_table(tmp_path):
    result = summary(make_run(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "task" in result.stdout and "final_loss" in result.stdout
    assert "PASS" in result.stdout


@pytest.mark.parametrize("contents", [None, "{bad", "[]", "null"])
def test_missing_or_malformed_json_fails_without_traceback(tmp_path, contents):
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    if contents is None:
        path.unlink()
    else:
        path.write_text(contents)
    assert_fails(summary(run))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task", 3), ("policy", None), ("demos", "10"), ("episodes", "0-9"),
        ("steps_requested", 20000.0), ("steps_done", "20000"), ("batch_size", True),
        ("seed", "0"), ("command", "train"), ("exit", "0"), ("step_s", "0.1"),
        ("peak_vram_gb", "3.2"), ("final_loss", "0.2"), ("checkpoint", 7),
        ("seconds", "100"),
    ],
)
def test_wrong_field_type_fails(tmp_path, field, value):
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    row = json.loads(path.read_text())
    row[field] = value
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


@pytest.mark.parametrize("field", list(good_row()))
def test_missing_field_fails(tmp_path, field):
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    row = json.loads(path.read_text())
    row.pop(field)
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


def test_wrong_episodes_list_fails(tmp_path):
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    row = json.loads(path.read_text()); row["episodes"] = list(range(1, 11))
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


@pytest.mark.parametrize("problem", ["missing_checkpoint", "missing_config", "empty_weights"])
def test_checkpoint_artifacts_are_independently_checked(tmp_path, problem):
    run = make_run(tmp_path)
    checkpoint = run / good_row()["checkpoint"]
    if problem == "missing_checkpoint":
        checkpoint.rename(run / "moved")
    elif problem == "missing_config":
        (checkpoint / "config.json").unlink()
    else:
        (checkpoint / "model.safetensors").write_bytes(b"")
    assert_fails(summary(run))


def test_checkpoint_symlink_loop_fails_without_traceback(tmp_path):
    run = make_run(tmp_path)
    checkpoint = run / good_row()["checkpoint"]
    for path in checkpoint.iterdir():
        path.unlink()
    checkpoint.rmdir()
    checkpoint.symlink_to(checkpoint.name)
    assert_fails(summary(run))


def test_nan_loss_fails(tmp_path):
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    row = json.loads(path.read_text()); row["final_loss"] = float("nan")
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


def test_incomplete_or_failed_training_fails(tmp_path):
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    row = json.loads(path.read_text()); row["exit"] = 2
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


def test_steps_and_loss_come_from_the_log_not_from_the_json(tmp_path):
    """F11: a returned JSON written by the old parser says 800 steps and loss 2.381 for a run that finished 20000."""
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    row = json.loads(path.read_text()); row["steps_done"] = 800; row["final_loss"] = 2.381
    path.write_text(json.dumps(row))
    result = summary(run)
    assert result.returncode == 0, result.stdout + result.stderr
    table = "\n".join(line for line in result.stdout.splitlines() if not line.startswith("NOTE"))
    assert "0.2310" in table and "20000" in table
    assert "2.381" not in table
    assert "NOTE" in result.stdout and "json" in result.stdout.lower()


@pytest.mark.parametrize("log", [
    real_log(done=15000),
    real_log(total=10000),
    "no progress here\n",
    "\x00\xff garbage \n",
    real_log(loss="nan"),
    real_log(loss="inf"),
])
def test_a_log_that_does_not_show_every_step_or_a_finite_loss_fails(tmp_path, log):
    run = make_run(tmp_path)
    (run / "lift_act_10.log").write_text(log, errors="replace")
    assert_fails(summary(run))


def test_missing_log_fails(tmp_path):
    run = make_run(tmp_path)
    (run / "lift_act_10.log").unlink()
    assert_fails(summary(run))


@pytest.mark.parametrize(
    ("field", "value"),
    [("steps_requested", 10000), ("batch_size", 4), ("seed", 9)],
)
def test_training_fields_must_agree_with_recorded_command(tmp_path, field, value):
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    row = json.loads(path.read_text()); row[field] = value
    if field == "steps_requested":
        row["steps_done"] = value
        old = run / row["checkpoint"]
        row["checkpoint"] = "lift_act_10-train/checkpoints/010000/pretrained_model"
        new = run / row["checkpoint"]
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


@pytest.mark.parametrize("field,value", [
    ("seed", 7), ("batch_size", 64), ("steps", 5), ("episodes", [0]),
])
def test_training_fields_must_agree_with_checkpoint_train_config(tmp_path, field, value):
    run = make_run(tmp_path)
    path = run / good_row()["checkpoint"] / "train_config.json"
    config = json.loads(path.read_text())
    if field == "episodes":
        config["dataset"][field] = value
    else:
        config[field] = value
    path.write_text(json.dumps(config))
    assert_fails(summary(run))


def test_an_implausibly_small_model_file_fails(tmp_path):
    run = make_run(tmp_path)
    (run / good_row()["checkpoint"] / "model.safetensors").write_bytes(b"x" * 1024)
    assert_fails(summary(run))


def test_a_malformed_checkpoint_train_config_fails_without_traceback(tmp_path):
    run = make_run(tmp_path)
    (run / good_row()["checkpoint"] / "train_config.json").write_bytes(b"\xff\xfe\x00")
    assert_fails(summary(run))


def test_usage_error_starts_with_fail():
    result = subprocess.run([sys.executable, str(SUMMARY)], check=False, capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stdout.startswith("FAIL:")


def test_checkpoint_path_must_match_run_name_and_final_step(tmp_path):
    run = make_run(tmp_path)
    path = run / "lift_act_10.json"
    row = json.loads(path.read_text())
    old = run / row["checkpoint"]
    row["checkpoint"] = "somewhere/pretrained_model"
    new = run / row["checkpoint"]
    new.parent.mkdir(parents=True)
    old.rename(new)
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


def test_unexpected_run_is_reported_but_not_an_error(tmp_path):
    run = make_run(tmp_path, (("lift", 10), ("place", 25)))
    result = summary(run)
    assert result.returncode == 0
    assert "unexpected" in result.stdout.lower()
    assert "place_act_25.json" in result.stdout


def test_default_expectation_is_all_eight_runs(tmp_path):
    run = make_run(tmp_path, (("lift", 10),))
    result = subprocess.run(
        [sys.executable, str(SUMMARY), str(run)], check=False, capture_output=True, text=True
    )
    assert_fails(result)


@pytest.mark.parametrize("config", [
    {**GOOD_CONFIG, "input_features": {**GOOD_CONFIG["input_features"],
                                      "observation.environment_state": {"type": "ENV", "shape": [7]}}},
    {"input_features": {"observation.state": {"type": "STATE", "shape": [6]}}, "output_features": GOOD_CONFIG["output_features"]},
    {"input_features": [], "output_features": {}},
    {"output_features": GOOD_CONFIG["output_features"]},
    [], None, "text"])
def test_a_checkpoint_whose_inputs_are_not_exactly_state_and_camera_fails(tmp_path, config):
    """The cube pose (observation.environment_state) must not be an input of a camera policy; the camera and state must be."""
    run = make_run(tmp_path)
    (run / good_row()["checkpoint"] / "config.json").write_text(json.dumps(config))
    assert_fails(summary(run))


def test_a_config_that_is_not_json_fails(tmp_path):
    run = make_run(tmp_path)
    (run / good_row()["checkpoint"] / "config.json").write_text("{not json")
    assert_fails(summary(run))
