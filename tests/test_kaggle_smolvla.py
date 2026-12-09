from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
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


def test_parameter_counts_are_read_as_unrounded_integers():
    module = load_module()
    text = "INFO num_learnable_params=742656 (743K)\nINFO num_total_params=450788832 (451M)\n"
    assert module.parse_parameter_counts(text) == (742656, 450788832)


def make_dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    return dataset


def test_failing_fake_trainer_is_recorded_and_runner_succeeds(tmp_path):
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
    ) == 0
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
    assert 'RUN_NAME = \\"lora_100\\"' in text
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
    ):
        assert required in code
    assert '"--expect", RUN_NAME' in code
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
