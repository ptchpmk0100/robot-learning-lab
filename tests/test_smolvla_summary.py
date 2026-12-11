from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "tools" / "smolvla_summary.py"
CAMERAS = [
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3",
    "observation.images.empty_camera_0",
    "observation.images.empty_camera_1",
]


def episodes(demos: int) -> list[int]:
    return [*range(demos), *range(100, 100 + demos)]


def good_row(name: str = "lora_25") -> dict:
    demos = 25 if name == "lora_25" else 100
    config = name.split("_")[0]
    return {
        "name": name,
        "demos_per_task": demos,
        "episodes": episodes(demos),
        "config": config,
        "steps_requested": 2000,
        "steps_done": 2000,
        "final_loss": 0.231,
        "step_s": 3.197,
        "peak_vram_gb": 3.1,
        "learnable_params": 742656 if config == "lora" else 100000000,
        "total_params": 450788832,
        "batch_size": 2 if name == "full_100" else 8,
        "seed": 0,
        "command": [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_train",
            f"--dataset.episodes=[{','.join(map(str, episodes(demos)))}]",
        ],
        "exit": 0,
        "checkpoint": f"{name}-train/checkpoints/002000/pretrained_model",
        "seconds": 6394.0,
    }


def real_log(done: int = 2000, total: int = 2000, loss: str = "0.231") -> str:
    return (
        "num_learnable_params=742656 (743K)\n"
        "num_total_params=450788832 (451M)\n"
        f"Training: 100%|##########| {done}/{total} [01:00<00:00]\n"
        f"step:2K loss:{loss} step_s:3.197 mem_gb:3.10\n"
    )


def saved_config() -> dict:
    return {
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [6]},
            **{camera: {"type": "VISUAL", "shape": [3, 256, 256]} for camera in CAMERAS},
        }
    }


def preprocessor(rename_map=None) -> dict:
    if rename_map is None:
        rename_map = {"observation.images.policy": "observation.images.camera1"}
    return {
        "name": "policy_preprocessor",
        "steps": [
            {
                "registry_name": "rename_observations_processor",
                "config": {"rename_map": rename_map},
            }
        ],
    }


def make_run(tmp_path: Path, names=("lora_25",)) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    for name in names:
        row = good_row(name)
        (run / f"{name}.json").write_text(json.dumps(row))
        (run / f"{name}.log").write_text(real_log())
        checkpoint = run / row["checkpoint"]
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text(json.dumps(saved_config()))
        (checkpoint / "policy_preprocessor.json").write_text(json.dumps(preprocessor()))
        if name.startswith("lora_"):
            (checkpoint / "adapter_config.json").write_text("{}")
            (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
        else:
            (checkpoint / "model.safetensors").write_bytes(b"weights")
    return run


def summary(run: Path, expect="lora_25") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SUMMARY), str(run), "--expect", expect],
        check=False,
        capture_output=True,
        text=True,
    )


def assert_fails(result: subprocess.CompletedProcess[str]):
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL:" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


def test_complete_returned_folder_passes_and_prints_table(tmp_path):
    result = summary(make_run(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    for heading in (
        "name",
        "demos/task",
        "steps",
        "step_s",
        "peak_vram_gb",
        "final_loss",
        "learnable",
        "total",
        "checkpoint",
    ):
        assert heading in result.stdout
    assert "PASS" in result.stdout


@pytest.mark.parametrize("contents", [None, "{bad", "[]", "null", "[" * 100_000 + "]" * 100_000])
def test_missing_or_malformed_result_json_fails_without_traceback(tmp_path, contents):
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    path.unlink() if contents is None else path.write_text(contents)
    assert_fails(summary(run))


@pytest.mark.parametrize("field", list(good_row()))
def test_every_result_field_is_required(tmp_path, field):
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    row = json.loads(path.read_text())
    row.pop(field)
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", 3),
        ("demos_per_task", "25"),
        ("episodes", "episodes"),
        ("config", None),
        ("steps_requested", 2000.0),
        ("steps_done", "2000"),
        ("final_loss", "0.2"),
        ("step_s", None),
        ("peak_vram_gb", float("inf")),
        ("learnable_params", True),
        ("total_params", 3.2),
        ("batch_size", 8.0),
        ("seed", "0"),
        ("command", "train"),
        ("exit", "0"),
        ("checkpoint", 7),
        ("seconds", "10"),
    ],
)
def test_wrong_result_field_type_fails(tmp_path, field, value):
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    row = json.loads(path.read_text())
    row[field] = value
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


@pytest.mark.parametrize(
    "log",
    [None, "no progress or loss\n", "\x00\ufffd malformed\n", real_log(done=1999), real_log(total=1000), real_log(loss="nan"), real_log(loss="bad")],
)
def test_missing_or_malformed_or_incomplete_log_fails_without_traceback(tmp_path, log):
    run = make_run(tmp_path)
    path = run / "lora_25.log"
    path.unlink() if log is None else path.write_text(log)
    assert_fails(summary(run))


def test_steps_and_loss_are_rederived_from_the_log(tmp_path):
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    row = json.loads(path.read_text())
    row["steps_done"] = 800
    row["final_loss"] = 9.9
    path.write_text(json.dumps(row))
    result = summary(run)
    assert result.returncode == 0, result.stdout + result.stderr
    table = "\n".join(line for line in result.stdout.splitlines() if not line.startswith("NOTE"))
    assert "2000" in table and "0.2310" in table and "9.9" not in table
    assert "NOTE" in result.stdout


@pytest.mark.parametrize("name", ["lora_25", "frozen_100", "full_100"])
def test_lora_and_non_lora_checkpoint_formats_pass(tmp_path, name):
    result = summary(make_run(tmp_path, (name,)), name)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "problem",
    ["folder", "config", "preprocessor", "adapter_config", "adapter_model"],
)
def test_missing_lora_checkpoint_artifacts_fail(tmp_path, problem):
    run = make_run(tmp_path)
    checkpoint = run / good_row()["checkpoint"]
    target = checkpoint if problem == "folder" else checkpoint / {
        "config": "config.json",
        "preprocessor": "policy_preprocessor.json",
        "adapter_config": "adapter_config.json",
        "adapter_model": "adapter_model.safetensors",
    }[problem]
    if target.is_dir():
        target.rename(run / "moved")
    else:
        target.unlink()
    assert_fails(summary(run))


def test_empty_lora_adapter_weights_fail(tmp_path):
    run = make_run(tmp_path)
    checkpoint = run / good_row()["checkpoint"]
    (checkpoint / "adapter_model.safetensors").write_bytes(b"")
    assert_fails(summary(run))


@pytest.mark.parametrize("empty", [False, True])
def test_missing_or_empty_non_lora_weights_fail(tmp_path, empty):
    run = make_run(tmp_path, ("frozen_100",))
    weights = run / good_row("frozen_100")["checkpoint"] / "model.safetensors"
    weights.write_bytes(b"") if empty else weights.unlink()
    assert_fails(summary(run, "frozen_100"))


@pytest.mark.parametrize("filename", ["config.json", "policy_preprocessor.json"])
@pytest.mark.parametrize("contents", ["{bad", "[]", "null"])
def test_malformed_checkpoint_json_files_fail_without_traceback(tmp_path, filename, contents):
    run = make_run(tmp_path)
    checkpoint = run / good_row()["checkpoint"]
    (checkpoint / filename).write_text(contents)
    assert_fails(summary(run))


@pytest.mark.parametrize("contents", ["{bad", "[]", "null"])
def test_malformed_adapter_config_fails_without_traceback(tmp_path, contents):
    run = make_run(tmp_path)
    checkpoint = run / good_row()["checkpoint"]
    (checkpoint / "adapter_config.json").write_text(contents)
    assert_fails(summary(run))


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"observation.state": {}},
        {**saved_config()["input_features"], "observation.environment_state": {}},
        {**saved_config()["input_features"], "observation.secret_state": {}},
        {key: value for key, value in saved_config()["input_features"].items() if key != CAMERAS[2]},
        [],
    ],
)
def test_saved_policy_must_have_state_and_all_cameras_but_not_environment_state(tmp_path, inputs):
    run = make_run(tmp_path)
    checkpoint = run / good_row()["checkpoint"]
    (checkpoint / "config.json").write_text(json.dumps({"input_features": inputs}))
    assert_fails(summary(run))


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"steps": []},
        {"steps": [{"registry_name": "other", "config": {"rename_map": {}}}]},
        preprocessor({}),
        preprocessor({"observation.images.policy": "observation.images.camera2"}),
        preprocessor({
            "observation.images.policy": "observation.images.camera1",
            "extra": "observation.images.camera2",
        }),
    ],
)
def test_preprocessor_rename_map_must_be_exact(tmp_path, value):
    run = make_run(tmp_path)
    checkpoint = run / good_row()["checkpoint"]
    (checkpoint / "policy_preprocessor.json").write_text(json.dumps(value))
    assert_fails(summary(run))


def test_episode_list_must_match_the_named_plan(tmp_path):
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    row = json.loads(path.read_text())
    row["episodes"] = list(range(50))
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


@pytest.mark.parametrize(
    ("learnable", "total"),
    [(0, 100), (-1, 100), (100, 100), (101, 100), (5, 100), (True, 100), (1, False)],
)
def test_parameter_counts_and_lora_fraction_are_checked(tmp_path, learnable, total):
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    row = json.loads(path.read_text())
    row["learnable_params"] = learnable
    row["total_params"] = total
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


def test_failed_trainer_is_rejected(tmp_path):
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    row = json.loads(path.read_text())
    row["exit"] = 7
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


def test_positive_batch_size_override_is_accepted(tmp_path):
    run = make_run(tmp_path, ("full_100",))
    path = run / "full_100.json"
    row = json.loads(path.read_text())
    row["batch_size"] = 3
    path.write_text(json.dumps(row))
    result = summary(run, "full_100")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("checkpoint", ["/tmp/outside", "../outside", "wrong/pretrained_model"])
def test_checkpoint_path_must_be_relative_and_match_the_final_step(tmp_path, checkpoint):
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    row = json.loads(path.read_text())
    row["checkpoint"] = checkpoint
    path.write_text(json.dumps(row))
    assert_fails(summary(run))


def test_default_expectation_is_all_four_runs(tmp_path):
    run = make_run(tmp_path)
    result = subprocess.run(
        [sys.executable, str(SUMMARY), str(run)], check=False, capture_output=True, text=True
    )
    assert_fails(result)


@pytest.mark.parametrize("expect", ["", "unknown", "lora_25,lora_25", "lora_25,"])
def test_expect_rejects_empty_unknown_or_repeated_names(tmp_path, expect):
    assert_fails(summary(make_run(tmp_path), expect))


def resumed_log(resume_step: int = 1200, logged_step: int | None = None) -> str:
    # Lines as LeRobot 0.7.0 printed them on a real local resume from step 4 to 8 (bar "4/4", carriage returns
    # between bar updates), scaled to a resume from 1200 to 2000; the trainer prints its config with checkpoint_path.
    logged_step = resume_step if logged_step is None else logged_step
    left = 2000 - resume_step
    return (
        f" 'checkpoint_path': '/kaggle/working/runs/x/lora_25-train/checkpoints/{logged_step:06d}',\n"
        "num_learnable_params=742656 (743K)\n"
        "num_total_params=450788832 (451M)\n"
        f"Training:   0%|          | 0/{left} [00:00<?, ?step/s]INFO Start offline training\n"
        f"Training:  50%|#####     | {left // 2}/{left} [00:18<00:15,  7.68s/step]\r"
        f"Training: 100%|##########| {left}/{left} [00:19<00:00,  3.08s/step]INFO Checkpoint policy after step 2000\n"
        "step:2K loss:0.231 step_s:3.197 mem_gb:3.10\n"
        f"Training: 100%|##########| {left}/{left} [00:25<00:00,  6.37s/step]\n"
    )


def make_resumed_run(tmp_path: Path, resume_step: int = 1200, logged_step: int | None = None, command_step=None) -> Path:
    run = make_run(tmp_path)
    path = run / "lora_25.json"
    row = json.loads(path.read_text())
    command_step = resume_step if command_step is None else command_step
    row["command"] += [
        "--resume=true",
        f"--config_path=/kaggle/working/runs/x/lora_25-train/checkpoints/{command_step:06d}/pretrained_model",
    ]
    path.write_text(json.dumps(row))
    (run / "lora_25.log").write_text(resumed_log(resume_step, logged_step))
    return run


def test_resumed_run_counts_the_bar_from_the_resume_point(tmp_path):
    result = summary(make_resumed_run(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout
    assert "NOTE" not in result.stdout


def test_resumed_bar_without_a_resume_command_fails(tmp_path):
    run = make_run(tmp_path)
    (run / "lora_25.log").write_text(resumed_log())
    assert_fails(summary(run))


@pytest.mark.parametrize(
    ("logged_step", "command_step"),
    [(800, None), (None, 800)],
)
def test_resume_point_must_agree_between_command_and_log(tmp_path, logged_step, command_step):
    assert_fails(summary(make_resumed_run(tmp_path, logged_step=logged_step, command_step=command_step)))


def test_resumed_log_without_its_checkpoint_path_fails(tmp_path):
    run = make_resumed_run(tmp_path)
    path = run / "lora_25.log"
    path.write_text("\n".join(path.read_text().splitlines()[1:]) + "\n")
    assert_fails(summary(run))


def rewrite_row(run: Path, name: str, change) -> None:
    path = run / f"{name}.json"
    row = json.loads(path.read_text())
    change(row)
    path.write_text(json.dumps(row))


DEFAULT_PLAN = {"lr": None, "constant_lr": False, "peft_r": None, "peft_alpha": None}


@pytest.mark.parametrize(
    "fields", [{}, DEFAULT_PLAN, {**DEFAULT_PLAN, "peft_r": 16}], ids=["older-row", "unset", "default-rank"]
)
def test_a_row_on_the_default_plan_passes(tmp_path, fields):
    run = make_run(tmp_path)
    rewrite_row(run, "lora_25", lambda row: row.update(fields))
    result = summary(run)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lr", 1e-3),
        ("constant_lr", True),
        ("peft_r", 64),
        ("peft_alpha", 64),
        ("lr", "fast"),
        ("lr", {}),
        ("constant_lr", 0),
        ("constant_lr", None),
        ("peft_r", 16.0),
        ("peft_r", [16]),
        ("peft_alpha", False),
    ],
)
def test_a_changed_or_malformed_training_option_fails(tmp_path, field, value):
    run = make_run(tmp_path)
    rewrite_row(run, "lora_25", lambda row: row.update({**DEFAULT_PLAN, field: value}))
    result = summary(run)
    assert_fails(result)
    assert field in result.stdout


def test_a_default_rank_is_refused_on_a_run_that_is_not_lora(tmp_path):
    run = make_run(tmp_path, ("frozen_100",))
    rewrite_row(run, "frozen_100", lambda row: row.update({**DEFAULT_PLAN, "peft_r": 16}))
    result = summary(run, "frozen_100")
    assert_fails(result)
    assert "peft_r" in result.stdout


@pytest.mark.parametrize(
    "flag",
    [
        "--policy.optimizer_lr=0.001",
        "--policy.scheduler_decay_lr=0.001",
        "--policy.scheduler_warmup_steps=0",
        "--peft.r=64",
        "--peft.lora_alpha=64",
    ],
)
def test_a_command_with_a_changed_training_flag_fails_even_if_the_row_is_silent(tmp_path, flag):
    run = make_run(tmp_path)
    rewrite_row(run, "lora_25", lambda row: row["command"].append(flag))
    result = summary(run)
    assert_fails(result)
    assert flag in result.stdout
