"""C1 seam S5: the training command of a design: a new folder with policy.pt, policy.onnx and run.json that the scorer
can load, with the provenance of the run."""
import hashlib
import json
from pathlib import Path

import pytest

from rll.policy_scores import load_policy
from rll.train_design import main

DEMOS = "vendor/teleop-il/datasets/human_demos_100"


def _args(tmp_path, design):
    return ["--design", design, "--data", DEMOS, "--seed", "3", "--epochs", "1", "--train-episodes", "2",
            "--runs-dir", str(tmp_path / "runs")]


@pytest.mark.parametrize("design", ["mlp", "act"])
def test_each_run_writes_a_new_folder_the_scorer_can_load(tmp_path, design):
    assert main(_args(tmp_path, design)) == 0 and main(_args(tmp_path, design)) == 0
    first, second = sorted((tmp_path / "runs").iterdir())
    assert first != second and first.name.endswith(f"-{design}-policy")
    assert (first / "policy.pt").exists() and (first / "policy.onnx").exists()
    run = json.loads((first / "run.json").read_text())
    assert run["design"] == design and run["seed"] == 3 and run["epochs"] == 1 and run["chunk"] == 20
    assert run["m"] == 0.01 and run["execute"] == "ensemble" and run["seconds"] > 0
    assert run["train_episodes"] == 2 and run["parameters"] > 0 and len(run["losses"]) == 2
    assert load_policy(first) is not None


def test_run_json_names_the_data_by_the_hash_of_its_manifest(tmp_path):
    main(_args(tmp_path, "mlp"))
    (folder,) = (tmp_path / "runs").iterdir()
    run = json.loads((folder / "run.json").read_text())
    assert run["data"] == DEMOS
    assert run["data_manifest_sha256"] == hashlib.sha256((Path(DEMOS) / "manifest.json").read_bytes()).hexdigest()


def test_training_leaves_the_data_untouched(tmp_path):
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(DEMOS).iterdir()}
    main(_args(tmp_path, "mlp"))
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(DEMOS).iterdir()} == before


def test_training_prints_a_progress_line_every_10_epochs(tmp_path, capsys):
    args = _args(tmp_path, "mlp")
    args[args.index("--epochs") + 1] = "20"
    main(args)
    lines = [l for l in capsys.readouterr().err.splitlines() if l.startswith("epoch ")]
    assert [l.split()[1] for l in lines] == ["10/20", "20/20"] and all("loss" in l and " s" in l for l in lines)


@pytest.mark.parametrize(("value", "expected"), [("2", 2), ("", 4), ("lots", 4), ("0", 4)])
def test_the_thread_count_comes_from_omp_num_threads_when_usable_and_is_recorded(tmp_path, monkeypatch, value, expected):
    monkeypatch.setenv("OMP_NUM_THREADS", value)
    assert main(_args(tmp_path, "mlp")) == 0
    (folder,) = (tmp_path / "runs").iterdir()
    assert json.loads((folder / "run.json").read_text())["threads"] == expected
