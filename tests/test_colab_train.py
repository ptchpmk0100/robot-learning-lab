from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "colab_train.py"


def load_module():
    spec = importlib.util.spec_from_file_location("colab_train", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_build_command_selects_first_episodes_and_training_options(tmp_path):
    module = load_module()
    args = module.build_command(
        task="lift", demos=3, data_root=tmp_path / "data", out_dir=tmp_path / "out",
        steps=123, batch_size=4, seed=7,
    )
    assert "--dataset.episodes=[0,1,2]" in args
    assert "--steps=123" in args
    assert "--batch_size=4" in args
    assert "--seed=7" in args
    assert "--policy.type=act" in args
    assert "--policy.push_to_hub=false" in args
    assert "--save_freq=123" in args


def test_episode_subset_is_one_nested_cli_value_starting_at_zero(tmp_path):
    module = load_module()
    args = module.build_command("place", 10, tmp_path / "data", tmp_path / "out")
    episode_args = [arg for arg in args if arg.startswith("--dataset.episodes=")]
    assert episode_args == ["--dataset.episodes=[0,1,2,3,4,5,6,7,8,9]"]


def test_log_step_time_is_the_median_of_every_logged_measurement():
    module = load_module()
    parsed = module.parse_log(
        "step:1 loss:3 step_s:9 mem_gb:1\n"
        "step:2 loss:2 step_s:1 mem_gb:2\n"
        "step:3 loss:1 step_s:2 mem_gb:3\n"
    )
    assert parsed["step_s"] == 2


REAL_LOG = (
    "Training:   4%|▍         | 800/20000 [01:20<32:10, 9.9step/s]INFO 2026-12-09 14:58:00 ot_train.py:894 "
    "step:800 smpl:6K ep:40 epch:0.40 loss:2.381 grdn:30.1 lr:1.0e-05 data_s:0.001 prep_s:0.000 updt_s:0.098 step_s:0.101 smp/s:80 mem_gb:0.95\r"
    "Training:  97%|█████████▋| 19399/20000 [32:55<00:59, 10.12step/s]INFO 2026-12-09 15:25:44 ot_train.py:894 "
    "step:19K smpl:155K ep:965 epch:9.65 loss:0.230 grdn:12.2 lr:1.0e-05 data_s:0.001 prep_s:0.000 updt_s:0.098 step_s:0.100 smp/s:80 mem_gb:0.95\r"
    "Training: 100%|██████████| 20000/20000 [33:55<00:00, 10.96step/s]INFO 2026-12-09 15:26:44 ot_train.py:894 "
    "step:20K smpl:160K ep:995 epch:9.95 loss:0.231 grdn:12.0 lr:1.0e-05 data_s:0.001 prep_s:0.000 updt_s:0.098 step_s:0.098 smp/s:81 mem_gb:0.95\n"
)


def test_log_with_abbreviated_steps_is_read_to_its_last_line():
    """F11: LeRobot prints step:19K, step:20K from 1000 up; the parser stopped at the last plain number, step:800 (loss 2.381)."""
    module = load_module()
    parsed = module.parse_log(REAL_LOG)
    assert parsed["steps_done"] == 20000
    assert parsed["final_loss"] == 0.231
    assert parsed["peak_vram_gb"] == 0.95


def test_step_progress_line_matches_the_abbreviated_form():
    module = load_module()
    assert module._STEP_LINE.search("INFO step:19K smpl:155K loss:0.2")
    assert module._STEP_LINE.search("INFO step:800 smpl:6K loss:0.2")
    assert not module._STEP_LINE.search("INFO mystep:5 loss:0.2")


def test_fake_trainer_success_writes_complete_record(tmp_path):
    module = load_module()
    run = tmp_path / "run"
    run.mkdir()
    fake = tmp_path / "fake.py"
    fake.write_text(
        "import pathlib,sys\n"
        "out=pathlib.Path(next(x.split('=',1)[1] for x in sys.argv if x.startswith('--output_dir=')))\n"
        "p=out/'checkpoints'/'000003'/'pretrained_model'; p.mkdir(parents=True)\n"
        "(p/'config.json').write_text('{}'); (p/'model.safetensors').write_bytes(b'x')\n"
        "print('step:1 loss:1.2 step_s:0.2 mem_gb:2.5')\n"
        "print('step:3 loss:0.8 step_s:0.1 mem_gb:3.0')\n"
    )
    code = module.run_training(
        "lift", 10, tmp_path / "data", run, steps=3, batch_size=8, seed=0,
        trainer=[sys.executable, str(fake)],
    )
    row = json.loads((run / "lift_act_10.json").read_text())
    assert code == 0
    assert row["steps_done"] == 3
    assert row["final_loss"] == 0.8
    assert row["checkpoint"] == "lift_act_10-train/checkpoints/000003/pretrained_model"
    assert row["episodes"] == list(range(10))


def test_failing_fake_trainer_is_recorded_and_runner_returns_one(tmp_path):
    module = load_module()
    run = tmp_path / "run"
    run.mkdir()
    fake = tmp_path / "fail.py"
    fake.write_text("import sys\nprint('deliberate failure')\nsys.exit(9)\n")
    code = module.run_training(
        "place", 25, tmp_path / "data", run, trainer=[sys.executable, str(fake)]
    )
    row = json.loads((run / "place_act_25.json").read_text())
    assert code == 1
    assert row["exit"] == 9
    assert "deliberate failure" in row["failure"]
    assert (run / "place_act_25.log").is_file()


def test_trainer_that_exits_zero_short_of_its_steps_returns_one(tmp_path):
    module = load_module()
    run = tmp_path / "run"
    run.mkdir()
    fake = tmp_path / "short.py"
    fake.write_text("print('step:2 loss:1.0 step_s:0.1 mem_gb:1.0')\n")
    code = module.run_training(
        "lift", 10, tmp_path / "data", run, steps=3, trainer=[sys.executable, str(fake)]
    )
    row = json.loads((run / "lift_act_10.json").read_text())
    assert code == 1
    assert row["exit"] == 0
    assert row["steps_done"] == 2


def test_existing_trainer_output_folder_is_never_overwritten(tmp_path):
    module = load_module()
    run = tmp_path / "run"
    (run / "lift_act_10-train").mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        module.run_training("lift", 10, tmp_path / "data", run)


def test_plan_has_core_first_then_smaller_counts():
    result = subprocess.run([sys.executable, str(SCRIPT), "plan"], check=False, capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "lift 100", "place 100", "lift 50", "place 50",
        "lift 25", "place 25", "lift 10", "place 10",
    ]


@pytest.mark.parametrize("value", ["0", "101", "-1", "nope"])
def test_invalid_demo_count_is_refused_cleanly(tmp_path, value):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--task", "lift", "--demos", value,
         "--data", str(tmp_path), "--out", str(tmp_path)], check=False, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_unknown_task_is_refused_cleanly(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--task", "stack", "--demos", "10",
         "--data", str(tmp_path), "--out", str(tmp_path)], check=False, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_the_policy_gets_only_the_state_and_the_camera_never_the_cube_pose(tmp_path):
    """S1/A4 smoke run: left to the dataset's features, ACT also takes observation.environment_state (the cube's true pose), which
    a camera policy must not see and the harness does not send. The input features are named explicitly."""
    import json as _json
    module = load_module()
    args = module.build_command("lift", 10, tmp_path / "data", tmp_path / "out")
    (inputs,) = [a for a in args if a.startswith("--policy.input_features=")]
    (outputs,) = [a for a in args if a.startswith("--policy.output_features=")]
    features = _json.loads(inputs.split("=", 1)[1])
    assert sorted(features) == ["observation.images.policy", "observation.state"]
    assert features["observation.state"] == {"type": "STATE", "shape": [6]}
    assert features["observation.images.policy"] == {"type": "VISUAL", "shape": [3, 96, 128]}
    assert _json.loads(outputs.split("=", 1)[1]) == {"action": {"type": "ACTION", "shape": [6]}}
    assert "environment_state" not in " ".join(args)


def test_other_progress_bars_do_not_count_as_training_steps():
    """F13: a failed SmolVLA run reported steps=489/2000 because "Loading weights 489/489 [" was read as the last bar."""
    module = load_module()
    log = (
        "Loading weights: 100%|██████████| 489/489 [00:02<00:00, 200.1it/s]\n"
        "Training:   5%|▌         | 100/2000 [05:41<1:42:47,  3.25s/step]INFO 2026-12-09 21:23:22 ot_train.py:894 "
        "step:100 smpl:800 loss:0.813 step_s:3.410 mem_gb:3.10\n"
        "Fetching 12 files: 100%|██████████| 12/12 [00:01<00:00,  9.0it/s]\n"
    )
    assert module.parse_log(log)["steps_done"] == 100
    assert module.parse_log("Loading weights: 100%|██████████| 489/489 [00:02<00:00]\n")["steps_done"] == 0
