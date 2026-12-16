import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
C2 = ROOT / "notebooks/s1_c2_kaggle_smolvla.ipynb"


@pytest.fixture
def notebook():
    return json.loads(C2.read_text())


def cell_code(notebook, number):
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "markdown" and "".join(cell["source"]).startswith(f"## Cell {number}:"):
            cell = notebook["cells"][index + 1]
            assert cell["cell_type"] == "code"
            return "".join(cell["source"])
    pytest.fail(f"Cell {number} is missing")


def run_cell(notebook, number, namespace):
    exec(cell_code(notebook, number), namespace)  # noqa: S102


def test_c2_notebook_is_clean_and_every_code_cell_compiles(notebook):
    assert notebook["nbformat"] == 4
    title = "".join(notebook["cells"][0]["source"]).splitlines()[0]
    assert title == "# S1/C2: SmolVLA fine-tuning on Kaggle with an fp32 action expert"
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None
            assert cell["outputs"] == []
            source = "\n".join(line for line in "".join(cell["source"]).splitlines() if not line.startswith(("!", "%")))
            compile(source, f"{C2.name}:cell-{index}", "exec")


def test_c2_settings_default_to_the_fp32_speed_test(notebook):
    source = cell_code(notebook, 4)
    for snippet in (
        'MODE = "speed"', 'RUN_NAME = "sort_frozen_100"', "BATCH_SIZE = 8", "STEPS = 10000",
        "SPEED_STEPS = 20", "HOURS = 10", "FP32_EXPERT = True", "CHECKPOINTS = 10", '"--checkpoints", str(CHECKPOINTS)', "--fp32-expert",
    ):
        assert snippet in source


def test_c2_frame_check_runs_with_the_fp32_expert_flag(notebook):
    source = cell_code(notebook, 5)
    assert '"LEROBOT_FP32_EXPERT": "1"' in source and "if FP32_EXPERT" in source
    assert "env=frame_env" in source


def test_c2_cell_3_refuses_a_stale_bundle_and_prints_counts(notebook):
    source = cell_code(notebook, 3)
    assert 'assert "fp32_expert_from_env" in' in source and "STALE BUNDLE" in source
    assert "total_episodes" in source and "total_frames" in source


def test_c2_cell_7_zips_only_the_last_pretrained_model(notebook):
    source = cell_code(notebook, 7)
    assert "pretrained_model" in source and "step{int(last.name)}" in source and "ZIP_STORED" in source
    assert "optimizer" not in source and "training_state" not in source


def test_c2_bundle_requires_the_fp32_files(notebook):
    required = next(line for line in cell_code(notebook, 3).splitlines() if line.startswith("required ="))
    for path in (
        "tools/smolvla_fp32_expert.py", "scripts/expert_unchanged_share.py", "scripts/check_trainable_dtypes.py",
    ):
        assert f'"{path}"' in required


def test_a6_notebook_matches_head():
    path = "notebooks/s1_a6_kaggle_smolvla.ipynb"
    original = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT)
    assert (ROOT / path).read_bytes() == original


@pytest.mark.parametrize("mode", ["speed", "train"])
def test_c2_weights_check_uses_newest_snapshot_and_highest_step(notebook, mode, tmp_path, monkeypatch, capsys):
    snapshots = tmp_path / ".cache/huggingface/hub/models--lerobot--smolvla_base/snapshots"
    newest = snapshots / "aaa"
    for path, modified in ((snapshots / "zzz", 100), (newest, 200)):
        path.mkdir(parents=True)
        os.utime(path, (modified, modified))
    run_folder = tmp_path / "run"
    checkpoints = run_folder / "sort_frozen_100-train/checkpoints"
    for step in ("99", "100", "last"):
        (checkpoints / step / "pretrained_model").mkdir(parents=True)
    (checkpoints / "999").touch()
    commands = []

    def compare(command, *, capture_output, text, check):
        assert capture_output and text and check is False
        commands.append(command)
        return subprocess.CompletedProcess(command, 1, stdout="37.00% unchanged\n", stderr="diagnostic\n")

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(subprocess, "run", compare)
    run_cell(notebook, 6, {
        "MODE": mode, "RUN_FOLDER": run_folder, "RUN_NAME": "sort_frozen_100", "BUNDLE_ROOT": tmp_path,
    })
    output = capsys.readouterr().out
    if mode == "train":
        assert commands == [[
            sys.executable, str(tmp_path / "scripts/expert_unchanged_share.py"),
            str(newest), str(checkpoints / "100/pretrained_model"),
        ]]
        assert "37.00% unchanged" in output and "diagnostic" in output and "exit code: 1" in output
    else:
        assert commands == [] and output == ""


@pytest.mark.parametrize("payload", ["{bad json", "[]", '{"recommendation": "invalid"}'])
def test_c2_speed_check_fails_once_on_malformed_record(notebook, payload, tmp_path, capsys):
    (tmp_path / "speed.json").write_text(payload)
    with pytest.raises(SystemExit) as error:
        run_cell(notebook, 5, {"MODE": "speed", "RUN_FOLDER": tmp_path})
    assert error.value.code == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("FAIL:") and len(captured.out.splitlines()) == 1
    assert captured.err == ""
