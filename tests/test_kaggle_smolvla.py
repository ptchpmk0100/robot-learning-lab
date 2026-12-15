from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "kaggle_smolvla.py"


def load_module():
    spec = importlib.util.spec_from_file_location("kaggle_smolvla", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def option(args: list[str], prefix: str) -> str:
    return next(arg for arg in args if arg.startswith(prefix))


@pytest.mark.parametrize(
    ("name", "config", "demos", "batch_size"),
    [
        ("lora_100", "lora", 100, 8),
        ("lora_25", "lora", 25, 8),
        ("frozen_100", "frozen", 100, 8),
        ("full_100", "full", 100, 2),
    ],
)
def test_build_command_has_the_named_configuration(name, config, demos, batch_size, tmp_path):
    module = load_module()
    args = module.build_command(name, tmp_path / "dataset", tmp_path / "out")

    assert option(args, "--dataset.repo_id=") == "--dataset.repo_id=local/s1_both_images"
    assert option(args, "--dataset.root=") == f"--dataset.root={tmp_path / 'dataset'}"
    assert option(args, "--policy.path=") == "--policy.path=lerobot/smolvla_base"
    assert option(args, "--dataset.episodes=") == (
        "--dataset.episodes=[" + ",".join(map(str, [*range(demos), *range(100, 100 + demos)])) + "]"
    )
    assert "--policy.empty_cameras=2" in args
    assert '--rename_map={"observation.images.policy":"observation.images.camera1"}' in args
    assert "--policy.push_to_hub=false" in args
    assert "--policy.device=cuda" in args
    assert "--steps=2000" in args
    assert f"--batch_size={batch_size}" in args
    assert "--seed=0" in args
    assert "--save_freq=2000" in args
    assert "--num_workers=2" in args
    assert "--log_freq=100" in args
    assert option(args, "--output_dir=") == f"--output_dir={tmp_path / 'out' / f'{name}-train'}"
    input_features = json.loads(option(args, "--policy.input_features=").split("=", 1)[1])
    assert set(input_features) == {
        "observation.state",
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.images.camera3",
        "observation.images.empty_camera_0",
        "observation.images.empty_camera_1",
    }
    assert "observation.environment_state" not in input_features

    tuning = {
        arg
        for arg in args
        if arg.startswith(("--policy.freeze_vision_encoder", "--policy.train_expert_only", "--policy.use_peft", "--peft."))
    }
    if config == "lora":
        assert tuning == {
            "--policy.freeze_vision_encoder=false",
            "--policy.train_expert_only=false",
            "--policy.use_peft=true",
            "--peft.method_type=LORA",
            "--peft.r=16",
        }
    elif config == "frozen":
        assert tuning == set()
    else:
        assert tuning == {
            "--policy.freeze_vision_encoder=false",
            "--policy.train_expert_only=false",
        }


def test_overrides_are_carried_to_the_command(tmp_path):
    module = load_module()
    args = module.build_command(
        "full_100", tmp_path / "dataset", tmp_path / "out", steps=17, batch_size=3, seed=9
    )
    assert "--steps=17" in args
    assert "--batch_size=3" in args
    assert "--seed=9" in args
    assert "--save_freq=17" in args
    assert "--log_freq=100" in args


def test_five_checkpoints_set_save_frequency_and_are_listed(tmp_path):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "fake_trainer.py"
    fake.write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(next(x for x in sys.argv if x.startswith('--output_dir=')).split('=', 1)[1])\n"
        "for step in (100, 200, 300, 400, 500):\n"
        " checkpoint = out / 'checkpoints' / f'{step:06d}'\n"
        " (checkpoint / 'pretrained_model').mkdir(parents=True)\n"
        " (checkpoint / 'pretrained_model/train_config.json').write_text('{}')\n"
        " (checkpoint / 'training_state').mkdir()\n"
        " (checkpoint / 'training_state/training_step.json').write_text('{}')\n"
        " last = out / 'checkpoints/last'\n"
        " last.unlink(missing_ok=True)\n"
        " last.symlink_to(checkpoint.name)\n"
        "print('step:100 loss:1.0 step_s:2.0 mem_gb:4.0')\n"
        "print('Training: 500/500 [done]')\n"
    )

    assert module.run_training(
        "frozen_100", dataset, out, steps=500, batch_size=32, checkpoints=5,
        trainer=[sys.executable, str(fake)]
    ) == 0
    row = json.loads((out / "frozen_100.json").read_text())
    assert "--save_checkpoint=true" in row["command"]
    assert "--save_freq=100" in row["command"]
    assert row["checkpoints"] == [
        {
            "step": step,
            "samples": step * 32,
            "checkpoint": f"frozen_100-train/checkpoints/{step:06d}/pretrained_model",
        }
        for step in (100, 200, 300, 400, 500)
    ]
    assert row["checkpoint"] == row["checkpoints"][-1]["checkpoint"]


def test_speed_continues_after_failure_and_recommends_fastest_batch(tmp_path, capsys):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "fake_speed.py"
    fake.write_text(
        "import sys\n"
        "batch = int(next(x for x in sys.argv if x.startswith('--batch_size=')).split('=')[1])\n"
        "print('step:10 loss:2 step_s:99 mem_gb:2')\n"
        "if batch == 32:\n"
        " print('CUDA out of memory'); raise SystemExit(7)\n"
        "print(f'step:20 loss:1 step_s:{2 if batch == 8 else 4} mem_gb:{3 if batch == 8 else 7}')\n"
        "print('Training: 25/25 [done]')\n"
    )

    assert module.run_speed(
        "frozen_100", dataset, out, batches=[8, 32, 64], steps=25, hours=1,
        trainer=[sys.executable, str(fake)]
    ) == 0
    speed = json.loads((out / "speed.json").read_text())
    assert [row["exit"] for row in speed["batches"]] == [0, 7, 0]
    assert speed["batches"][0]["step_s"] == 2.0  # first logged interval is warm-up
    assert speed["batches"][2]["samples_per_second"] == 16.0
    assert speed["recommendation"] == {"batch": 64, "steps": 765, "samples": 48960}
    assert (out / "speed-b8").is_dir()
    assert (out / "speed-b32").is_dir()
    assert (out / "speed-b64").is_dir()
    assert capsys.readouterr().out.splitlines()[-1] == "RECOMMEND: batch=64 steps=765 samples=48960"


def test_speed_rejects_an_incomplete_zero_exit_training(tmp_path, capsys):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "fake_incomplete.py"
    fake.write_text("print('step:10 loss:1 step_s:2 mem_gb:3')\nprint('Training: 10/25 [stopped]')\n")

    assert module.run_speed(
        "frozen_100", dataset, out, batches=[8], steps=25, hours=1,
        trainer=[sys.executable, str(fake)]
    ) == 1
    row = json.loads((out / "speed.json").read_text())["batches"][0]
    assert row["steps_done"] == 10
    assert row["samples_per_second"] is None
    assert "completed 10/25" in row["failure"]
    assert capsys.readouterr().out.splitlines()[-1] == "FAIL: no batch size completed successfully"


def test_resume_copies_last_complete_checkpoint_and_builds_native_resume_command(tmp_path):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    previous = tmp_path / "previous-train"
    for step in (100, 200):
        checkpoint = previous / "checkpoints" / f"{step:06d}"
        (checkpoint / "pretrained_model").mkdir(parents=True)
        (checkpoint / "pretrained_model/train_config.json").write_text(saved_train_config())
        (checkpoint / "training_state").mkdir()
        (checkpoint / "training_state/training_step.json").write_text(json.dumps({"step": step}))
    (previous / "checkpoints/last").symlink_to("000200")
    fake = tmp_path / "fake_resume.py"
    fake.write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(next(x for x in sys.argv if x.startswith('--output_dir=')).split('=', 1)[1])\n"
        "checkpoint = out / 'checkpoints/000300'\n"
        "(checkpoint / 'pretrained_model').mkdir(parents=True)\n"
        "(checkpoint / 'pretrained_model/train_config.json').write_text('{}')\n"
        "(checkpoint / 'training_state').mkdir()\n"
        "(checkpoint / 'training_state/training_step.json').write_text('{}')\n"
        "(out / 'checkpoints/last').unlink()\n"
        "(out / 'checkpoints/last').symlink_to('000300')\n"
        "print('step:300 loss:1 step_s:2 mem_gb:4')\n"
        # LeRobot 0.7.0's bar counts only the steps left after the resume point (seen on a real local resume: 4/4 for 4 to 8)
        "print('Training: 100%|##########| 100/100 [00:25<00:00,  6.37s/step]')\n"
    )

    assert module.run_training(
        "frozen_100", dataset, out, steps=300, checkpoints=1,
        resume_from=previous, trainer=[sys.executable, str(fake)]
    ) == 0
    copied = out / "frozen_100-train/checkpoints/000200"
    assert (copied / "pretrained_model/train_config.json").is_file()
    assert (copied / "training_state/training_step.json").is_file()
    row = json.loads((out / "frozen_100.json").read_text())
    assert row["steps_done"] == 300
    assert "--resume=true" in row["command"]
    assert f"--config_path={copied / 'pretrained_model'}" in row["command"]
    assert f"--dataset.root={dataset}" in row["command"]
    assert f"--output_dir={out / 'frozen_100-train'}" in row["command"]
    assert not any(part.startswith("--policy.path=") for part in row["command"])
    assert [saved["step"] for saved in row["checkpoints"]] == [100, 200, 300]


def test_resume_rejects_malformed_training_state_before_copying(tmp_path):
    module = load_module()
    previous = tmp_path / "previous-train"
    checkpoint = previous / "checkpoints/000200"
    (checkpoint / "pretrained_model").mkdir(parents=True)
    (checkpoint / "pretrained_model/train_config.json").write_text("{}")
    (checkpoint / "training_state").mkdir()
    (checkpoint / "training_state/training_step.json").write_text('{"step": 199}')
    (previous / "checkpoints/last").symlink_to("000200")
    train_dir = tmp_path / "new-train"

    with pytest.raises(module.Bad, match="does not match folder step 200"):
        module._copy_resume_checkpoint(previous, train_dir, target_steps=300, episodes=FULL_EPISODES)
    assert not train_dir.exists()


def test_result_omits_a_partially_written_checkpoint(tmp_path):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "fake_partial.py"
    fake.write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(next(x for x in sys.argv if x.startswith('--output_dir=')).split('=', 1)[1])\n"
        "(out / 'checkpoints/000100/pretrained_model').mkdir(parents=True)\n"
        "print('step:100 loss:1 step_s:2 mem_gb:3')\n"
        "print('Training: 100/100 [done]')\n"
    )

    module.run_training(
        "frozen_100", dataset, out, steps=100, trainer=[sys.executable, str(fake)]
    )
    assert json.loads((out / "frozen_100.json").read_text())["checkpoints"] == []


def test_bundle_contains_only_the_portable_runtime_layout(tmp_path):
    module = load_module()
    merge = tmp_path / "merge"
    (merge / "dataset/meta").mkdir(parents=True)
    (merge / "dataset/meta/info.json").write_text("{}")
    (merge / "merge.json").write_text("{}")
    out = tmp_path / "bundle.zip"

    assert module.bundle(merge, out, root=ROOT) == 0
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
    assert {"dataset/meta/info.json", "merge.json"} <= names
    assert {
        "tools/kaggle_smolvla.py", "tools/colab_train.py", "tools/smolvla_summary.py",
        "tools/frame_check.py", "tools/learning_bar.py", "tools/lerobot_policy_server.py",
        "src/rll/run_folder.py", "src/rll/policy_wire.py",
    } <= names
    with pytest.raises(module.Bad, match="already exists"):
        module.bundle(merge, out, root=ROOT)


def test_bundle_refuses_malformed_metadata_before_creating_zip(tmp_path):
    module = load_module()
    merge = tmp_path / "merge"
    (merge / "dataset/meta").mkdir(parents=True)
    (merge / "dataset/meta/info.json").write_text("{}")
    (merge / "merge.json").write_text("[not-an-object]")
    out = tmp_path / "bundle.zip"

    with pytest.raises(module.Bad, match="merge.json is not valid JSON"):
        module.bundle(merge, out, root=ROOT)
    assert not out.exists()


def test_parameter_counts_are_read_as_unrounded_integers():
    module = load_module()
    text = "INFO num_learnable_params=742656 (743K)\nINFO num_total_params=450788832 (451M)\n"
    assert module.parse_parameter_counts(text) == (742656, 450788832)


def make_dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    return dataset


def test_failing_fake_trainer_is_recorded_and_runner_returns_one(tmp_path):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "fake_trainer.py"
    fake.write_text(
        "import sys\n"
        "print('num_learnable_params=742656 (743K)')\n"
        "print('num_total_params=450788832 (451M)')\n"
        "print('step:2 loss:1.25 step_s:3.197 mem_gb:3.10')\n"
        "print('Training: 2/4 [done]')\n"
        "print('deliberate failure')\n"
        "raise SystemExit(7)\n"
    )

    assert module.run_training(
        "lora_25", dataset, out, steps=4, trainer=[sys.executable, str(fake)]
    ) == 1
    row = json.loads((out / "lora_25.json").read_text())
    assert row["exit"] == 7
    assert row["steps_done"] == 2
    assert row["final_loss"] == 1.25
    assert row["step_s"] == 3.197
    assert row["peak_vram_gb"] == 3.1
    assert row["learnable_params"] == 742656
    assert row["total_params"] == 450788832
    assert row["failure"]
    assert (out / "lora_25.log").is_file()


def test_trainer_that_exits_zero_short_of_its_steps_returns_one(tmp_path):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "short_trainer.py"
    fake.write_text("print('step:2 loss:1.25 step_s:3.197 mem_gb:3.10')\n")
    assert module.run_training(
        "lora_25", dataset, out, steps=4, trainer=[sys.executable, str(fake)]
    ) == 1
    row = json.loads((out / "lora_25.json").read_text())
    assert row["exit"] == 0
    assert row["steps_done"] == 2


@pytest.mark.parametrize("existing", ["lora_100.json", "lora_100.log", "lora_100-train"])
def test_existing_artifacts_are_never_overwritten(tmp_path, existing):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    path = out / existing
    path.mkdir() if existing.endswith("-train") else path.write_text("keep")
    with pytest.raises(SystemExit, match="never overwritten"):
        module.run_training("lora_100", dataset, out, trainer=["not-run"])
    assert path.read_text() == "keep" if path.is_file() else path.is_dir()


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--name", "unknown", "--data", "x", "--out", "y"],
        ["run", "--name", "lora_100", "--data", "x", "--out", "y", "--steps", "0"],
        ["run", "--name", "lora_100", "--data", "x", "--out", "y", "--batch-size", "-1"],
    ],
)
def test_cli_refuses_unknown_names_and_bad_numbers(args):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *args], check=False, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Traceback" not in result.stdout + result.stderr


def test_cli_refuses_non_divisible_checkpoint_count_with_one_fail_line(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "run", "--name", "frozen_100", "--data",
         str(make_dataset(tmp_path)), "--out", str(out), "--steps", "101", "--checkpoints", "5"],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "FAIL: checkpoints must be positive and steps must be a multiple of checkpoints"
    ]
    assert result.stderr == ""


def test_plan_prints_the_four_runs_in_order():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "plan"], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0
    assert result.stdout.splitlines() == ["lora_100", "lora_25", "frozen_100", "full_100"]


def test_kaggle_notebook_is_clean_and_every_code_cell_compiles():
    notebook_path = ROOT / "notebooks" / "s1_a6_kaggle_smolvla.ipynb"
    notebook = json.loads(notebook_path.read_text())
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert index > 0 and cells[index - 1]["cell_type"] == "markdown"
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
        compile("".join(cell["source"]), f"cell-{index}", "exec")
    text = notebook_path.read_text()
    assert "lerobot[training,smolvla,peft-dep]==0.7.0" in text
    assert 'MODE = \\"speed\\"' in text
    assert 'RUN_NAME = \\"sort_frozen_100\\"' in text
    assert "CUDA_VISIBLE_DEVICES" in text
    assert "huggingface.co" in text
    assert "token=" not in text.lower()
    code = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    for required in (
        "dataset/meta/info.json",
        "merge.json",
        "tools/kaggle_smolvla.py",
        "tools/colab_train.py",
        "tools/smolvla_summary.py",
        "tools/frame_check.py",
        "tools/learning_bar.py",
        "tools/lerobot_policy_server.py",
        "src/rll/run_folder.py",
        "src/rll/policy_wire.py",
    ):
        assert required in code
    assert '"--expect", RUN_NAME' in code
    assert '"--checkpoints", "5"' in code
    assert '"--device", "cuda"' in code
    assert '"--checkpoint"' in code
    assert "result.json" in code
    assert "error/hold" in code and '("lift", "place")' in code and '("left", "middle", "right")' in code
    assert "ZIP_DEFLATED" in code
    assert "model.safetensors" in code
    assert "adapter_model.safetensors" in code
    assert "push_to_hub" not in code
    assert "huggingface_hub" not in code
    assert "HF_TOKEN" not in code


def test_runner_imports_only_the_standard_library_and_bundled_parser():
    tree = ast.parse(SCRIPT.read_text())
    roots = {
        alias.name.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    roots.update(
        node.module.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module != "__future__"
    )
    assert roots <= sys.stdlib_module_names | {"colab_train"}


DEEP_JSON = "[" * 100_000 + "]" * 100_000


@pytest.mark.parametrize("mode", ["speed", "run", "bundle"])
def test_deeply_nested_json_fails_with_one_line_not_a_traceback(tmp_path, mode):
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    if mode == "bundle":
        merge = tmp_path / "merge"
        (merge / "dataset/meta").mkdir(parents=True)
        (merge / "dataset/meta/info.json").write_text("{}")
        (merge / "merge.json").write_text(DEEP_JSON)
        args = ["bundle", "--merge", str(merge), "--out", str(tmp_path / "bundle.zip")]
    else:
        (dataset / "meta/info.json").write_text(DEEP_JSON)
        args = [mode, "--name", "frozen_100", "--data", str(dataset), "--out", str(out)]
    result = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert result.stdout.strip().splitlines()[-1].startswith("FAIL:")
    assert "Traceback" not in result.stdout + result.stderr


@pytest.mark.parametrize("contents", [DEEP_JSON, '{"step": true}', '{"step": 1.0}'])
def test_resume_rejects_deep_or_non_integer_training_step(tmp_path, contents):
    module = load_module()
    previous = tmp_path / "previous-train"
    checkpoint = previous / "checkpoints/000001"
    (checkpoint / "pretrained_model").mkdir(parents=True)
    (checkpoint / "pretrained_model/train_config.json").write_text("{}")
    (checkpoint / "training_state").mkdir()
    (checkpoint / "training_state/training_step.json").write_text(contents)
    (previous / "checkpoints/last").symlink_to("000001")
    train_dir = tmp_path / "new-train"

    with pytest.raises(module.Bad):
        module._copy_resume_checkpoint(previous, train_dir, target_steps=5, episodes=FULL_EPISODES)
    assert not train_dir.exists()


FULL_EPISODES = [*range(200)]


def train_config(episodes=FULL_EPISODES, *, lr=1e-4, decay_lr=2.5e-6, warmup=1000, peft=None) -> dict:
    """The fields of a LeRobot 0.7.0 train_config.json that a resume reads; `peft` is None on a run without LoRA."""
    return {
        "dataset": {"episodes": list(episodes)},
        "optimizer": {"type": "adamw", "lr": lr},
        "scheduler": {"type": "cosine_decay_with_warmup", "num_warmup_steps": warmup, "decay_lr": decay_lr},
        "peft": peft,
    }


def saved_train_config(episodes=FULL_EPISODES) -> str:
    return json.dumps(train_config(episodes))


def save_like_lerobot(
    train_dir: Path, step: int, *, finished: bool = True, last: str = "link", episodes=FULL_EPISODES
) -> Path:
    """LeRobot 0.7.0 writes pretrained_model, then training_step.json, then the optimizer state, and
    moves checkpoints/last only after the whole save (lerobot/common/train_utils.py, scripts/lerobot_train.py)."""
    checkpoint = train_dir / "checkpoints" / f"{step:06d}"
    (checkpoint / "pretrained_model").mkdir(parents=True)
    (checkpoint / "pretrained_model/train_config.json").write_text(saved_train_config(episodes))
    (checkpoint / "pretrained_model/model.safetensors").write_bytes(b"weights")
    (checkpoint / "training_state").mkdir()
    (checkpoint / "training_state/training_step.json").write_text(json.dumps({"step": step}))
    if finished:
        (checkpoint / "training_state/optimizer_state.safetensors").write_bytes(b"optimizer")
        link = train_dir / "checkpoints/last"
        if link.is_symlink():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        if last == "link":
            link.symlink_to(checkpoint.name)
        elif last == "copy":  # an output copy that follows links
            shutil.copytree(checkpoint, link)
    return checkpoint


@pytest.mark.parametrize("last", ["link", "copy", "none"])
def test_resume_skips_a_checkpoint_whose_save_did_not_finish(tmp_path, last):
    module = load_module()
    previous = tmp_path / "previous-train"
    for step in (100, 200):
        save_like_lerobot(previous, step, last=last)
    save_like_lerobot(previous, 300, finished=False)  # killed between training_step.json and the optimizer state
    train_dir = tmp_path / "new-train"

    copied = module._copy_resume_checkpoint(previous, train_dir, target_steps=500, episodes=FULL_EPISODES)

    assert copied.name == "000200"
    assert (copied / "training_state/optimizer_state.safetensors").is_file()
    assert not (train_dir / "checkpoints/000300").exists()
    assert (train_dir / "checkpoints/last").resolve() == copied.resolve()


def test_resume_without_last_and_one_checkpoint_refuses_it(tmp_path):
    module = load_module()
    previous = tmp_path / "previous-train"
    save_like_lerobot(previous, 100, last="none")
    with pytest.raises(module.Bad, match="no complete saved checkpoint"):
        module._copy_resume_checkpoint(previous, tmp_path / "new-train", target_steps=500, episodes=FULL_EPISODES)


def test_result_omits_a_checkpoint_after_last(tmp_path):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    fake = tmp_path / "fake_killed.py"
    fake.write_text(
        "import pathlib, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from test_kaggle_smolvla import save_like_lerobot\n"
        "out = pathlib.Path(next(x for x in sys.argv if x.startswith('--output_dir=')).split('=', 1)[1])\n"
        "save_like_lerobot(out, 100)\n"
        "save_like_lerobot(out, 200, finished=False)\n"
        "print('step:200 loss:1 step_s:2 mem_gb:3')\n"
        "sys.exit(137)\n"
    )
    module.run_training(
        "frozen_100", dataset, out, steps=500, checkpoints=5, trainer=[sys.executable, str(fake)]
    )
    assert [saved["step"] for saved in json.loads((out / "frozen_100.json").read_text())["checkpoints"]] == [100]


def test_resume_carries_every_earlier_save_point_for_the_frame_check(tmp_path):
    module = load_module()
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    previous = tmp_path / "previous-train"
    for step in (100, 200, 300):
        save_like_lerobot(previous, step)
    save_like_lerobot(previous, 400, finished=False)
    fake = tmp_path / "fake_resumed.py"
    fake.write_text(
        "import pathlib, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from test_kaggle_smolvla import save_like_lerobot\n"
        "out = pathlib.Path(next(x for x in sys.argv if x.startswith('--output_dir=')).split('=', 1)[1])\n"
        "save_like_lerobot(out, 400)\n"
        "save_like_lerobot(out, 500)\n"
        "print('step:500 loss:1 step_s:2 mem_gb:4')\n"
        "print('Training: 100%|##########| 200/200 [00:25<00:00,  6.37s/step]')\n"
    )

    module.run_training(
        "frozen_100", dataset, out, steps=500, batch_size=4, checkpoints=5,
        resume_from=previous, trainer=[sys.executable, str(fake)],
    )

    row = json.loads((out / "frozen_100.json").read_text())
    assert [saved["step"] for saved in row["checkpoints"]] == [100, 200, 300, 400, 500]
    assert f"--config_path={out / 'frozen_100-train/checkpoints/000300/pretrained_model'}" in row["command"]
    checkpoints = out / "frozen_100-train/checkpoints"
    for step in (100, 200):  # weights only: the frame check needs no optimizer state (Kaggle keeps about 20 GB)
        assert (checkpoints / f"{step:06d}/pretrained_model/model.safetensors").is_file()
        assert not (checkpoints / f"{step:06d}/training_state").exists()
    assert (checkpoints / "000300/training_state/optimizer_state.safetensors").is_file()


def test_a_second_resume_starts_from_the_newest_full_checkpoint(tmp_path):
    module = load_module()
    first = tmp_path / "first-train"
    for step in (100, 200):
        save_like_lerobot(first, step)
    second = tmp_path / "second-train"
    module._copy_resume_checkpoint(first, second, target_steps=500, episodes=FULL_EPISODES)
    save_like_lerobot(second, 300)
    save_like_lerobot(second, 400, finished=False)

    copied = module._copy_resume_checkpoint(second, tmp_path / "third-train", target_steps=500, episodes=FULL_EPISODES)

    assert copied.name == "000300"
    assert sorted(path.name for path in copied.parent.iterdir()) == ["000100", "000200", "000300", "last"]


FAKE_FRAME_CHECK = '''
import json, pathlib, sys
args = sys.argv[1:]
runs = pathlib.Path(args[args.index("--runs-dir") + 1])
labels = [args[i + 1].split("=", 1)[0] for i, arg in enumerate(args) if arg == "--checkpoint"]
ratios = {"s40": (0.9, 0.8), "s80": (0.4, 0.6), "s120": (0.3, 0.45)}
def task(ratio):
    return {"real": {"mae": ratio / 10, "hold_ratio": ratio}, "hold": {"mae": 0.1}}
results = {label: {"tasks": {"lift": task(ratios[label][0]), "place": task(ratios[label][1])}} for label in labels}
folder = runs / "20261210T000000Z-frame-check"
folder.mkdir(parents=True)
(folder / "result.json").write_text(json.dumps({"results": results}))
'''


def run_notebook_cell(tmp_path: Path, heading: str, namespace: dict) -> None:
    notebook = json.loads((ROOT / "notebooks" / "s1_a6_kaggle_smolvla.ipynb").read_text())
    cells = notebook["cells"]
    index = next(i for i, cell in enumerate(cells) if heading in "".join(cell["source"]))
    source = "".join(cells[index + 1]["source"]).replace('"/kaggle/working"', repr(str(tmp_path)))
    exec(compile(source, heading, "exec"), namespace)  # noqa: S102 - the test runs the notebook's own cell


def frame_check_cell(tmp_path, frame_check, *, steps=(10, 20, 30), summary="print('PASS')\n", train_exit=0):
    """Run Cell 5 in train mode against fake tools; returns the evidence zip path."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "smolvla_summary.py").write_text(summary)
    (tools / "frame_check.py").write_text(frame_check)
    (tools / "learning_bar.py").write_text((ROOT / "tools/learning_bar.py").read_text())
    run_folder = tmp_path / "run"
    rows = []
    for step in steps:
        checkpoint = f"frozen_100-train/checkpoints/{step:06d}/pretrained_model"
        (run_folder / checkpoint).mkdir(parents=True)
        rows.append({"step": step, "samples": step * 4, "checkpoint": checkpoint})
    (run_folder / "frozen_100.json").write_text(json.dumps({"checkpoints": rows}))
    namespace = {"MODE": "train", "RUN_NAME": "frozen_100", "RUN_FOLDER": run_folder, "TOOLS": tools, "DATASET": tmp_path,
                 "train": subprocess.CompletedProcess([], train_exit)}
    run_notebook_cell(tmp_path, "## Cell 5", namespace)
    return tmp_path / "run-evidence.zip"


def test_frame_check_cell_prints_each_ratio_and_judges_the_learning_bar(tmp_path, capfd):
    frame_check_cell(tmp_path, FAKE_FRAME_CHECK)

    out = capfd.readouterr().out
    lines = {line.split()[0]: line for line in out.splitlines() if line.split() and line.split()[0] in {"40", "80", "120"}}
    assert "0.900" in lines["40"] and "0.800" in lines["40"] and "NOT MET" in lines["40"]
    assert "0.400" in lines["80"] and "0.600" in lines["80"] and "NOT MET" in lines["80"]
    assert "0.300" in lines["120"] and "0.450" in lines["120"] and "NOT MET" not in lines["120"] and "MET" in lines["120"]
    assert "LEARNING BAR MET at samples [120]" in out


NO_RATIOS = FAKE_FRAME_CHECK.replace('json.dumps({"results": results})', 'json.dumps({"results": {}})')
NOT_JSON = FAKE_FRAME_CHECK.replace('json.dumps({"results": results})', '"{"')


@pytest.mark.parametrize("frame_check", ["raise SystemExit(1)\n", NO_RATIOS, NOT_JSON])
def test_frame_check_cell_gives_no_verdict_and_fails_when_the_frame_check_is_unusable(tmp_path, capfd, frame_check):
    with pytest.raises(AssertionError, match="FAILED"):
        frame_check_cell(tmp_path, frame_check, steps=(10,))

    out = capfd.readouterr().out
    assert "FRAME CHECK FAILED, no verdict" in out
    assert "NOT MET" not in out
    assert (tmp_path / "run-evidence.zip").is_file()


@pytest.mark.parametrize("failure", [{"train_exit": 1}, {"summary": "raise SystemExit(1)\n"}])
def test_frame_check_cell_packages_the_evidence_and_then_fails_after_a_failed_training(tmp_path, capfd, failure):
    with pytest.raises(AssertionError, match="FAILED"):
        frame_check_cell(tmp_path, FAKE_FRAME_CHECK, **failure)

    assert "DOWNLOAD EVIDENCE ZIP" in capfd.readouterr().out
    assert (tmp_path / "run-evidence.zip").is_file()


LR_PREFIXES = ("--policy.optimizer_lr", "--policy.scheduler_", "--peft.lora_alpha")


def test_chosen_episodes_and_a_constant_learning_rate_reach_the_command(tmp_path):
    module = load_module()
    args = module.build_command(
        "frozen_100", tmp_path / "dataset", tmp_path / "out", episodes=[0, 1, 100, 101], lr=1e-4, constant_lr=True
    )
    assert [arg for arg in args if arg.startswith("--dataset.episodes=")] == ["--dataset.episodes=[0,1,100,101]"]
    assert [arg for arg in args if arg.startswith(LR_PREFIXES)] == [
        "--policy.optimizer_lr=0.0001",
        "--policy.scheduler_decay_lr=0.0001",
        "--policy.scheduler_warmup_steps=0",
    ]


def test_a_learning_rate_alone_leaves_the_schedule_as_it_was(tmp_path):
    module = load_module()
    args = module.build_command("frozen_100", tmp_path / "dataset", tmp_path / "out", lr=3e-4)
    assert [arg for arg in args if arg.startswith(LR_PREFIXES)] == ["--policy.optimizer_lr=0.0003"]


def test_lora_rank_and_alpha_replace_the_defaults(tmp_path):
    module = load_module()
    args = module.build_command("lora_100", tmp_path / "dataset", tmp_path / "out", peft_r=64, peft_alpha=64)
    assert [arg for arg in args if arg.startswith("--peft.")] == [
        "--peft.method_type=LORA", "--peft.r=64", "--peft.lora_alpha=64"
    ]


def test_the_new_options_unset_leave_every_command_as_it_was(tmp_path):
    module = load_module()
    for name in module.RUNS:
        plain = module.build_command(name, tmp_path / "dataset", tmp_path / "out")
        explicit = module.build_command(
            name, tmp_path / "dataset", tmp_path / "out",
            episodes=None, lr=None, constant_lr=False, peft_r=None, peft_alpha=None,
        )
        assert plain == explicit
        assert not any(arg.startswith(LR_PREFIXES) for arg in plain)


def run_main(module, monkeypatch, tmp_path, name: str, *extra: str):
    """The command-line path with a fake trainer that finishes its two steps."""
    fake = tmp_path / "fake_ok.py"
    fake.write_text("print('step:2 loss:1 step_s:2 mem_gb:3')\nprint('Training: 2/2 [done]')\n")
    monkeypatch.setattr(module, "TRAINER", [sys.executable, str(fake)])
    out = tmp_path / "out"
    out.mkdir()
    code = module.main(
        ["run", "--name", name, "--data", str(make_dataset(tmp_path)), "--out", str(out), "--steps", "2", *extra]
    )
    return code, out


def test_cli_passes_the_new_options_on_and_records_the_episodes_trained_on(tmp_path, monkeypatch):
    module = load_module()
    code, out = run_main(
        module, monkeypatch, tmp_path, "lora_100", "--episodes", "0,1,100,101", "--lr", "1e-3",
        "--constant-lr", "--peft-r", "64", "--peft-alpha", "64",
    )
    assert code == 0
    row = json.loads((out / "lora_100.json").read_text())
    assert row["episodes"] == [0, 1, 100, 101]
    assert row["demos_per_task"] == 2
    for flag in (
        "--dataset.episodes=[0,1,100,101]", "--policy.optimizer_lr=0.001", "--policy.scheduler_decay_lr=0.001",
        "--policy.scheduler_warmup_steps=0", "--peft.r=64", "--peft.lora_alpha=64",
    ):
        assert flag in row["command"]


def test_unequal_episode_counts_record_no_demos_per_task(tmp_path, monkeypatch):
    module = load_module()
    code, out = run_main(module, monkeypatch, tmp_path, "frozen_100", "--episodes", "0,1,100")
    assert code == 0
    assert json.loads((out / "frozen_100.json").read_text())["demos_per_task"] is None


@pytest.mark.parametrize(
    ("name", "extra", "message"),
    [
        ("frozen_100", ["--episodes", ""], "episodes must be"),
        ("frozen_100", ["--episodes", "0,,1"], "episodes must be"),
        ("frozen_100", ["--episodes", "0,one"], "episodes must be"),
        ("frozen_100", ["--episodes", "0,1.5"], "episodes must be"),
        ("frozen_100", ["--episodes", "-1,100"], "--episodes"),
        ("frozen_100", ["--episodes=-1,100"], "episodes must be"),
        ("frozen_100", ["--episodes", "0,0,100"], "more than once"),
        ("frozen_100", ["--episodes", "0,200"], "unknown episode 200"),
        ("frozen_100", ["--lr", "0"], "lr must be"),
        ("frozen_100", ["--lr", "nan"], "lr must be"),
        ("frozen_100", ["--lr", "fast"], "--lr"),
        ("frozen_100", ["--constant-lr"], "--constant-lr needs --lr"),
        ("lora_100", ["--peft-r", "0"], "must be positive"),
        ("lora_100", ["--peft-alpha", "-4"], "must be positive"),
        ("frozen_100", ["--peft-r", "64"], "LoRA runs only"),
        ("full_100", ["--peft-alpha", "64"], "LoRA runs only"),
    ],
)
def test_cli_refuses_a_bad_new_option_with_one_fail_line(tmp_path, monkeypatch, capsys, name, extra, message):
    module = load_module()
    code, out = run_main(module, monkeypatch, tmp_path, name, *extra)
    assert code == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("FAIL:") and message in lines[0], lines
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("extra", [["--lr", "1e-4"], ["--peft-r", "64"], ["--peft-alpha", "64"]])
def test_cli_refuses_an_option_a_resumed_trainer_would_ignore(tmp_path, monkeypatch, capsys, extra):
    module = load_module()
    previous = tmp_path / "previous-train"
    save_like_lerobot(previous, 1)
    code, out = run_main(module, monkeypatch, tmp_path, "lora_100", "--resume-from", str(previous), *extra)
    assert code == 1
    assert "cannot change on --resume-from" in capsys.readouterr().out
    assert list(out.iterdir()) == []


SUBSET = [0, 1, 100, 101]


@pytest.mark.parametrize(
    ("saved", "extra"),
    [(SUBSET, []), (FULL_EPISODES, ["--episodes", "0,1,100,101"]), (SUBSET, ["--episodes", "0,1,100,102"])],
    ids=["subset-then-no-flag", "full-then-subset", "other-subset"],
)
def test_resume_refuses_a_different_episode_list(tmp_path, monkeypatch, capsys, saved, extra):
    module = load_module()
    previous = tmp_path / "previous-train"
    save_like_lerobot(previous, 1, episodes=saved)
    code, out = run_main(module, monkeypatch, tmp_path, "frozen_100", "--resume-from", str(previous), *extra)
    assert code == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("FAIL:") and "episodes" in lines[0], lines
    assert list(out.iterdir()) == []


@pytest.mark.parametrize(
    "contents",
    [
        "{}",
        '{"dataset": null}',
        '{"dataset": []}',
        '{"dataset": {}}',
        '{"dataset": {"episodes": null}}',
        '{"dataset": {"episodes": "0,1"}}',
        '{"dataset": {"episodes": [false, true, 100, 101]}}',
        '{"dataset": {"episodes": [0.0, 1.0, 100.0, 101.0]}}',
        "[0, 1]",
        "{bad",
    ],
)
def test_resume_refuses_a_missing_or_malformed_saved_episode_list(tmp_path, monkeypatch, capsys, contents):
    module = load_module()
    previous = tmp_path / "previous-train"
    checkpoint = save_like_lerobot(previous, 1, episodes=SUBSET)
    (checkpoint / "pretrained_model/train_config.json").write_text(contents)
    code, out = run_main(
        module, monkeypatch, tmp_path, "frozen_100", "--resume-from", str(previous), "--episodes", "0,1,100,101"
    )
    assert code == 1
    result = capsys.readouterr()
    lines = result.out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("FAIL:") and "train_config.json" in lines[0], lines
    assert "Traceback" not in result.out + result.err
    assert list(out.iterdir()) == []


def test_resume_with_the_same_subset_goes_ahead(tmp_path, monkeypatch):
    module = load_module()
    previous = tmp_path / "previous-train"
    save_like_lerobot(previous, 1, episodes=SUBSET)
    fake = tmp_path / "fake_resume_ok.py"
    fake.write_text("print('step:2 loss:1 step_s:2 mem_gb:3')\nprint('Training: 1/1 [done]')\n")
    monkeypatch.setattr(module, "TRAINER", [sys.executable, str(fake)])
    out = tmp_path / "out"
    out.mkdir()
    assert module.main([
        "run", "--name", "frozen_100", "--data", str(make_dataset(tmp_path)), "--out", str(out), "--steps", "2",
        "--resume-from", str(previous), "--episodes", "0,1,100,101",
    ]) == 0
    assert "--dataset.episodes=[0,1,100,101]" in json.loads((out / "frozen_100.json").read_text())["command"]


def test_a_resumed_lora_command_leaves_rank_and_alpha_to_the_saved_adapter(tmp_path):
    module = load_module()
    args = module.build_command(
        "lora_100", tmp_path / "dataset", tmp_path / "out", resume_checkpoint=tmp_path / "checkpoints/000100"
    )
    assert "--resume=true" in args and "--peft.method_type=LORA" in args
    assert not any(arg.startswith(("--peft.r=", "--peft.lora_alpha=")) for arg in args)


@pytest.mark.parametrize(
    ("name", "extra", "expected"),
    [
        ("lora_100", [], (None, False, None, None)),
        ("lora_100", ["--lr", "1e-3", "--constant-lr", "--peft-r", "64", "--peft-alpha", "32"], (1e-3, True, 64, 32)),
        ("frozen_100", ["--lr", "3e-4"], (3e-4, False, None, None)),
    ],
)
def test_the_result_row_records_the_learning_rate_and_lora_options(tmp_path, monkeypatch, name, extra, expected):
    module = load_module()
    code, out = run_main(module, monkeypatch, tmp_path, name, *extra)
    assert code == 0
    row = json.loads((out / f"{name}.json").read_text())
    assert (row["lr"], row["constant_lr"], row["peft_r"], row["peft_alpha"]) == expected


def resume_from_saved(module, monkeypatch, tmp_path, name: str, saved: dict):
    """Resume a one-step checkpoint holding this train_config to two steps with a fake trainer."""
    previous = tmp_path / "previous-train"
    checkpoint = save_like_lerobot(previous, 1)
    (checkpoint / "pretrained_model/train_config.json").write_text(json.dumps(saved))
    fake = tmp_path / "fake_resumed_ok.py"
    fake.write_text("print('step:2 loss:1 step_s:2 mem_gb:3')\nprint('Training: 1/1 [done]')\n")
    monkeypatch.setattr(module, "TRAINER", [sys.executable, str(fake)])
    out = tmp_path / "out"
    out.mkdir()
    code = module.main([
        "run", "--name", name, "--data", str(make_dataset(tmp_path)), "--out", str(out), "--steps", "2",
        "--resume-from", str(previous),
    ])
    return code, out


def load_summary():
    spec = importlib.util.spec_from_file_location("smolvla_summary_for_resume", ROOT / "tools/smolvla_summary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LORA_16 = {"r": 16, "lora_alpha": None}


@pytest.mark.parametrize(
    ("name", "saved", "recorded", "on_plan"),
    [
        ("frozen_100", train_config(), (None, False, None, None), True),
        ("lora_100", train_config(peft=LORA_16), (None, False, 16, None), True),
        ("frozen_100", train_config(lr=3e-4, decay_lr=3e-4, warmup=0), (3e-4, True, None, None), False),
        ("frozen_100", train_config(lr=3e-4), (3e-4, False, None, None), False),
        ("frozen_100", train_config(warmup=0), (1e-4, False, None, None), False),
        ("frozen_100", train_config(decay_lr=1e-4), (1e-4, False, None, None), False),
        ("lora_100", train_config(peft={"r": 64, "lora_alpha": None}), (None, False, 64, None), False),
        ("lora_100", train_config(peft={"r": 16, "lora_alpha": 32}), (None, False, 16, 32), False),
        ("frozen_100", train_config(peft=LORA_16), (None, False, 16, None), False),
    ],
    ids=["default", "default-lora", "constant", "lr", "warmup", "decay", "rank", "alpha", "lora-saved-as-frozen"],
)
def test_a_resumed_row_records_what_the_saved_run_has_in_force(tmp_path, monkeypatch, name, saved, recorded, on_plan):
    module = load_module()
    code, out = resume_from_saved(module, monkeypatch, tmp_path, name, saved)
    assert code == 0
    row = json.loads((out / f"{name}.json").read_text())
    assert (row["lr"], row["constant_lr"], row["peft_r"], row["peft_alpha"]) == recorded
    summary = load_summary()
    config = module.RUNS[name]["config"]
    if on_plan:
        summary._check_training_options(f"{name}.json", row, config)
    else:
        with pytest.raises(summary.Bad, match="not the default plan"):
            summary._check_training_options(f"{name}.json", row, config)


def broken(section: str, key: str | None = None, value=..., peft=LORA_16) -> dict:
    """A saved LoRA config with one section or field removed (no value) or replaced."""
    saved = train_config(peft=None if peft is None else dict(peft))
    target, name = (saved, section) if key is None else (saved[section], key)
    if value is ...:
        del target[name]
    else:
        target[name] = value
    return saved


@pytest.mark.parametrize(
    "saved",
    [
        broken("optimizer"),
        broken("optimizer", value=None),
        broken("optimizer", "lr"),
        broken("optimizer", "lr", "1e-4"),
        broken("optimizer", "lr", True),
        broken("optimizer", "lr", float("nan")),
        broken("optimizer", "lr", 0),
        broken("scheduler"),
        broken("scheduler", value=[]),
        broken("scheduler", "decay_lr"),
        broken("scheduler", "decay_lr", None),
        broken("scheduler", "num_warmup_steps"),
        broken("scheduler", "num_warmup_steps", 0.5),
        broken("scheduler", "num_warmup_steps", False),
        broken("peft"),
        broken("peft", value=None),
        broken("peft", value=16),
        broken("peft", "r"),
        broken("peft", "r", "16"),
        broken("peft", "lora_alpha"),
        broken("peft", "lora_alpha", 8.0),
    ],
)
def test_resume_refuses_missing_or_malformed_saved_training_options(tmp_path, monkeypatch, capsys, saved):
    module = load_module()
    code, out = resume_from_saved(module, monkeypatch, tmp_path, "lora_100", saved)
    assert code == 1
    result = capsys.readouterr()
    lines = result.out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("FAIL:") and "train_config.json" in lines[0], lines
    assert "Traceback" not in result.out + result.err
    assert list(out.iterdir()) == []


def sort_cell(tmp_path: Path, heading: str, namespace: dict) -> None:
    """Run the code cell under `heading` with Kaggle's folders moved into tmp_path."""
    notebook = json.loads((ROOT / "notebooks" / "s1_a6_kaggle_smolvla.ipynb").read_text())
    cells = notebook["cells"]
    index = next(i for i, cell in enumerate(cells) if heading in "".join(cell["source"]))
    (tmp_path / "working").mkdir(exist_ok=True)
    source = "".join(cells[index + 1]["source"])
    for folder in ("input", "working", "temp"):
        source = source.replace(f'"/kaggle/{folder}', f'"{tmp_path}/{folder}')
    exec(compile(source, heading, "exec"), namespace)  # noqa: S102 - the test runs the notebook's own cell


def make_attached_bundle(tmp_path: Path, record: str) -> None:
    root = tmp_path / "input/datasets/owner/name"
    for item in ("dataset/meta/info.json", record, "tools/kaggle_smolvla.py", "tools/colab_train.py",
                 "tools/smolvla_summary.py", "tools/frame_check.py", "tools/learning_bar.py",
                 "tools/lerobot_policy_server.py", "src/rll/run_folder.py", "src/rll/policy_wire.py"):
        (root / item).parent.mkdir(parents=True, exist_ok=True)
        (root / item).write_text("{}")
    (root / "tools/learning_bar.py").write_text((ROOT / "tools/learning_bar.py").read_text())


def test_cell_3_accepts_a_sorting_bundle_and_copies_the_data_outside_the_saved_output(tmp_path):
    make_attached_bundle(tmp_path, "export.json")
    namespace: dict = {}

    sort_cell(tmp_path, "## Cell 3", namespace)

    assert namespace["DATASET"] == tmp_path / "temp/data/dataset"
    assert (namespace["DATASET"] / "meta/info.json").is_file()


@pytest.mark.parametrize("name", ["sort_frozen_100", "sort_memorize_2", "frozen_100"])
def test_cell_4_runs_the_chosen_run_and_keeps_the_speed_test_short(tmp_path, name):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "kaggle_smolvla.py").write_text(
        f"import json, sys\nopen({str(tmp_path / 'argv.json')!r}, 'w').write(json.dumps(sys.argv[1:]))\n")
    notebook = (ROOT / "notebooks" / "s1_a6_kaggle_smolvla.ipynb").read_text()
    assert 'RUN_NAME = \\"sort_frozen_100\\"' in notebook
    cells = json.loads(notebook)["cells"]
    index = next(i for i, cell in enumerate(cells) if "## Cell 4" in "".join(cell["source"]))
    source = "".join(cells[index + 1]["source"]).replace('RUN_NAME = "sort_frozen_100"', f'RUN_NAME = "{name}"')
    source = source.replace('"/kaggle/working', f'"{tmp_path}/working')

    exec(compile(source, "cell4", "exec"), {"TOOLS": tools, "DATASET": tmp_path})  # noqa: S102

    argv = json.loads((tmp_path / "argv.json").read_text())
    assert argv[:3] == ["speed", "--name", name]
    assert argv[argv.index("--batches") + 1] == "32"
    assert argv[argv.index("--steps") + 1] == "20"
    assert argv[argv.index("--hours") + 1] == "10"


@pytest.mark.parametrize("name, ratio, verdict", [
    ("sort_frozen_100", 0.4, "LEARNING BAR MET"),
    ("sort_memorize_2", 0.4, "LEARNING BAR NOT MET"),
    ("sort_memorize_2", 0.1, "LEARNING BAR MET"),
])
def test_cell_5_judges_a_sorting_run_per_tray(tmp_path, capfd, name, ratio, verdict):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "smolvla_summary.py").write_text("import sys\nsys.exit(0 if '--data' in sys.argv else 1)\n")
    # fails unless a memorize run is checked on exactly the episodes it trained on
    (tools / "frame_check.py").write_text(f'''
import json, pathlib, sys
argv = sys.argv[1:]
listed = argv[argv.index("--episodes") + 1] if "--episodes" in argv else None
if listed != ({"'0,1,100,101,200,201'" if name == "sort_memorize_2" else None}):
    sys.exit(1)
folder = pathlib.Path(argv[argv.index("--runs-dir") + 1]) / "x"
folder.mkdir(parents=True)
row = {{"real": {{"hold_ratio": {ratio}}}}}
(folder / "result.json").write_text(json.dumps({{"results": {{"s40": {{"tasks": {{t: row for t in ("left", "middle", "right")}}}}}}}}))
''')
    (tools / "learning_bar.py").write_text((ROOT / "tools/learning_bar.py").read_text())
    run_folder = tmp_path / "run"
    checkpoint = f"{name}-train/checkpoints/000005/pretrained_model"
    (run_folder / checkpoint).mkdir(parents=True)
    (run_folder / f"{name}.json").write_text(json.dumps({
        "episodes": [0, 1, 100, 101, 200, 201], "checkpoints": [{"step": 5, "samples": 40, "checkpoint": checkpoint}]}))
    sys.modules.pop("learning_bar", None)

    sort_cell(tmp_path, "## Cell 5", {"MODE": "train", "RUN_NAME": name, "RUN_FOLDER": run_folder, "TOOLS": tools,
                                       "DATASET": tmp_path, "train": subprocess.CompletedProcess([], 0)})

    out = capfd.readouterr().out
    assert verdict in out
    assert "left" in out and "middle" in out and "right" in out


def test_cell_3_refuses_a_bundle_with_the_old_learning_bar_before_any_training(tmp_path):
    make_attached_bundle(tmp_path, "export.json")
    old = tmp_path / "input/datasets/owner/name/tools/learning_bar.py"
    old.write_text("def judge(frame_exit, record, samples):\n    return [], ''\n")

    with pytest.raises(AssertionError, match="old tools/learning_bar.py"):
        sort_cell(tmp_path, "## Cell 3", {})


@pytest.mark.parametrize("content", [json.dumps({"batches": []}), None])
def test_cell_5_fails_in_words_when_the_speed_test_recommends_nothing(tmp_path, content):
    if content is not None:
        (tmp_path / "speed.json").write_text(content)

    with pytest.raises(AssertionError, match="no recommendation"):
        sort_cell(tmp_path, "## Cell 5", {"MODE": "speed", "RUN_FOLDER": tmp_path})


@pytest.mark.parametrize("name, content", [
    ("sort_frozen_100", None),                                    # no run record at all
    ("sort_frozen_100", "{not json"),                             # malformed
    ("sort_frozen_100", "[]"),                                    # a list, not an object
    ("sort_frozen_100", '{"checkpoints": 5}'),                    # checkpoints not a list
    ("sort_frozen_100", '{"checkpoints": [null]}'),               # an entry that is not an object
    ("sort_frozen_100", '{"checkpoints": [{"samples": 40}]}'),    # an entry without its checkpoint folder
    ("sort_memorize_2", '{"checkpoints": []}'),                   # memorize run without its episode list
    ("sort_memorize_2", '{"checkpoints": [], "episodes": "0,1"}'),  # episode list is not a list
])
def test_cell_5_prints_fail_not_a_traceback_on_a_bad_run_record(tmp_path, content, name):
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    if content is not None:
        (run_folder / f"{name}.json").write_text(content)

    with pytest.raises(AssertionError, match="^FAIL: .*sort_"):
        sort_cell(tmp_path, "## Cell 5", {"MODE": "train", "RUN_NAME": name, "RUN_FOLDER": run_folder,
                                           "TOOLS": tmp_path / "tools", "DATASET": tmp_path,
                                           "train": subprocess.CompletedProcess([], 0)})


@pytest.fixture
def intercept_trainer(monkeypatch, tmp_path):
    """Run a local stand-in at the subprocess boundary without loading LeRobot."""
    fake = tmp_path / "fake_trainer.py"
    fake.write_text(
        "print('step:2 loss:1 step_s:2 mem_gb:3')\n"
        "print('Training: 2/2 [done]')\n"
    )
    launched = []
    popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        launched.append(command)
        return popen([sys.executable, str(fake)], *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    return launched


@pytest.mark.parametrize("mode", ["run", "speed"])
def test_fp32_expert_only_changes_the_trainer_prefix(mode, tmp_path, intercept_trainer):
    module = load_module()
    name = "frozen_100"
    dataset = make_dataset(tmp_path)
    extra = ["--batches", "8"] if mode == "speed" else []
    commands = []
    for fp32 in (False, True):
        out = tmp_path / str(fp32)
        out.mkdir()
        flags = ["--fp32-expert"] if fp32 else []
        assert module.main([
            mode, "--name", name, "--data", str(dataset), "--out", str(out), "--steps", "2", *extra, *flags,
        ]) == 0
        record = out / ("speed.json" if mode == "speed" else f"{name}.json")
        row = json.loads(record.read_text())
        recorded = row["batches"][0] if mode == "speed" else row
        assert recorded["command"] == intercept_trainer[-1]
        commands.append(([arg.replace(str(out), "/output") for arg in recorded["command"]], row))

    (default, default_row), (fp32, fp32_row) = commands
    assert default[:3] == [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    assert fp32 == [sys.executable, str(SCRIPT.with_name("smolvla_fp32_expert.py")), *default[3:]]
    options = (
        {"save_checkpoint": False, "log_freq": 2, "train_dir": Path("/output/speed-b8/train")}
        if mode == "speed" else {}
    )
    assert default[3:] == module.build_command(name, dataset, Path("/output"), steps=2, **options)
    assert default_row["fp32_expert"] is False
    assert fp32_row["fp32_expert"] is True


@pytest.mark.parametrize(
    ("saved", "flag", "expected"),
    [(None, False, False), (None, True, True), (False, False, False), (True, True, True), (True, False, True)],
)
def test_resume_keeps_the_trainer(saved, flag, expected, tmp_path, intercept_trainer):
    module = load_module()
    previous = tmp_path / "frozen_100-train"
    save_like_lerobot(previous, 1)
    if saved is not None:
        (tmp_path / "frozen_100.json").write_text(json.dumps({"fp32_expert": saved}))
    dataset = make_dataset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    assert module.main([
        "run", "--name", "frozen_100", "--data", str(dataset), "--out", str(out), "--steps", "2",
        "--resume-from", str(previous), *(["--fp32-expert"] if flag else []),
    ]) == 0
    prefix = (
        [sys.executable, str(SCRIPT.with_name("smolvla_fp32_expert.py"))]
        if expected else [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    )
    row = json.loads((out / "frozen_100.json").read_text())
    assert row["fp32_expert"] is expected
    assert intercept_trainer == [[
        *prefix, *module.build_command(
            "frozen_100", dataset, out, steps=2,
            resume_checkpoint=out / "frozen_100-train/checkpoints/000001",
        ),
    ]]
    assert "--resume=true" in row["command"]


@pytest.mark.parametrize(
    ("record", "extra", "message"),
    [
        ('{"fp32_expert": false}', ["--fp32-expert"], "cannot change on --resume-from"),
        ('{"fp32_expert": "true"}', [], "fp32_expert must be a boolean"),
        ("{bad json", [], "not valid JSON"),
    ],
)
def test_invalid_resume_trainer_record_fails_before_copying(
    record, extra, message, tmp_path, intercept_trainer, capsys,
):
    module = load_module()
    previous = tmp_path / "frozen_100-train"
    save_like_lerobot(previous, 1)
    (tmp_path / "frozen_100.json").write_text(record)
    out = tmp_path / "out"
    out.mkdir()
    assert module.main([
        "run", "--name", "frozen_100", "--data", str(make_dataset(tmp_path)), "--out", str(out),
        "--steps", "2", "--resume-from", str(previous), *extra,
    ]) == 1
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1 and captured.out.startswith("FAIL:")
    assert message in captured.out
    assert captured.err == ""
    assert intercept_trainer == [] and list(out.iterdir()) == []


FP32_BUNDLE_FILES = (
    "tools/smolvla_fp32_expert.py",
    "scripts/expert_unchanged_share.py",
    "scripts/check_trainable_dtypes.py",
)


def test_bundle_includes_fp32_expert_and_diagnostic_scripts(tmp_path):
    merge = tmp_path / "merge"
    merge.mkdir()
    make_dataset(merge)
    (merge / "merge.json").write_text("{}")
    out = tmp_path / "bundle.zip"
    assert load_module().bundle(merge, out, root=ROOT) == 0
    with zipfile.ZipFile(out) as archive:
        for path in FP32_BUNDLE_FILES:
            assert archive.read(path) == (ROOT / path).read_bytes()


@pytest.mark.parametrize("missing", FP32_BUNDLE_FILES)
def test_bundle_refuses_a_missing_fp32_runtime_file(tmp_path, missing):
    merge = tmp_path / "merge"
    merge.mkdir()
    make_dataset(merge)
    (merge / "merge.json").write_text("{}")
    root = tmp_path / "checkout"
    for path in (
        "tools/kaggle_smolvla.py", "tools/colab_train.py", "tools/smolvla_summary.py",
        "tools/frame_check.py", "tools/learning_bar.py", "tools/lerobot_policy_server.py",
        "src/rll/run_folder.py", "src/rll/policy_wire.py", *FP32_BUNDLE_FILES,
    ):
        if path != missing:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
    out = tmp_path / "bundle.zip"
    module = load_module()
    with pytest.raises(module.Bad, match="required bundle file is missing") as error:
        module.bundle(merge, out, root=root)
    assert str(error.value).endswith(missing)
    assert not out.exists()
