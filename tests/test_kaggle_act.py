from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "kaggle_act_bundle.py"
NOTEBOOK = ROOT / "notebooks" / "s1_a4_kaggle_act.ipynb"


def load_module():
    spec = importlib.util.spec_from_file_location("kaggle_act_bundle", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def add_bytes(archive: tarfile.TarFile, name: str, contents: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(contents)
    archive.addfile(info, io.BytesIO(contents))


def make_source_bundle(path: Path, *, include_place: bool = True, total_episodes: object = 100) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for task in ("lift", "place"):
            if task == "place" and not include_place:
                continue
            metadata = json.dumps({"total_episodes": total_episodes}).encode()
            add_bytes(archive, f"{task}/dataset/meta/info.json", metadata)
            add_bytes(archive, f"{task}/dataset/data/chunk-000/file-000.parquet", task.encode())
        add_bytes(archive, "tools/colab_train.py", b"old runner")
        add_bytes(archive, "tools/train_summary.py", b"old checker")


def test_bundle_copies_both_datasets_and_current_tools(tmp_path):
    module = load_module()
    source = tmp_path / "old.tar.gz"
    out = tmp_path / "kaggle.zip"
    make_source_bundle(source)

    assert module.bundle(source, out, root=ROOT) == 0

    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        assert {
            "lift/dataset/meta/info.json",
            "lift/dataset/data/chunk-000/file-000.parquet",
            "place/dataset/meta/info.json",
            "place/dataset/data/chunk-000/file-000.parquet",
            "tools/colab_train.py",
            "tools/train_summary.py",
        } <= names
        assert archive.read("tools/colab_train.py") == (ROOT / "tools/colab_train.py").read_bytes()
        assert archive.read("tools/train_summary.py") == (ROOT / "tools/train_summary.py").read_bytes()


def test_bundle_refuses_to_overwrite(tmp_path):
    module = load_module()
    source = tmp_path / "old.tar.gz"
    out = tmp_path / "kaggle.zip"
    make_source_bundle(source)
    out.write_bytes(b"keep")

    with pytest.raises(module.Bad, match="already exists"):
        module.bundle(source, out, root=ROOT)
    assert out.read_bytes() == b"keep"


def test_bundle_refuses_an_incomplete_source_before_creating_output(tmp_path):
    module = load_module()
    source = tmp_path / "old.tar.gz"
    out = tmp_path / "kaggle.zip"
    make_source_bundle(source, include_place=False)

    with pytest.raises(module.Bad, match="place/dataset/meta/info.json"):
        module.bundle(source, out, root=ROOT)
    assert not out.exists()


def test_bundle_cli_malformed_input_fails_once_without_traceback(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--source", str(tmp_path / "missing.tar.gz"), "--out", str(tmp_path / "out.zip")],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert result.stdout.splitlines() == [f"FAIL: source bundle {tmp_path / 'missing.tar.gz'} does not exist"]
    assert result.stderr == ""


def test_bundle_cli_malformed_metadata_fails_once_without_traceback(tmp_path):
    source = tmp_path / "old.tar.gz"
    make_source_bundle(source, total_episodes="ten")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--source", str(source), "--out", str(tmp_path / "out.zip")],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "FAIL: source bundle lift/dataset/meta/info.json does not describe at least 10 episodes"
    ]
    assert result.stderr == ""


def test_kaggle_notebook_is_clean_compiles_and_has_the_complete_workflow():
    notebook = json.loads(NOTEBOOK.read_text())
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert index > 0 and cells[index - 1]["cell_type"] == "markdown"
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
        compile("".join(cell["source"]), f"cell-{index}", "exec")

    code = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    for required in (
        "lift/dataset/meta/info.json",
        "place/dataset/meta/info.json",
        "tools/colab_train.py",
        "tools/train_summary.py",
    ):
        assert required in code
    assert 'followlinks=True' in code
    # lerobot-train imports every policy's config, so transformers must be the version LeRobot pins, not Kaggle's own,
    # and the import check must load what training loads.
    assert 'lerobot[training,transformers-dep]==0.7.0' in code
    assert '"lerobot.scripts.lerobot_train", "--help"' in code
    assert '"torchao"' in code
    assert "RESTART NEEDED" in code
    assert "if not DATA_ROOT.exists()" in code
    assert '(("lift", 10), ("place", 10))' in code
    assert '"--steps", "20000"' in code
    assert '"--batch-size", "8"' in code
    assert '"--seed", "0"' in code
    assert '"--expect", f"{task}:10"' in code
    assert "ZIP_DEFLATED" in code
    assert "model.safetensors" in code
    assert "optimizer_state.safetensors" in code
    assert "archive.write(checkpoint_file" in code
