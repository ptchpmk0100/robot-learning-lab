"""The B2 training set and command: demos, old copies, condition copies and recovery copies; no row inside a
disturbance; no copy of a validation demo; copies only from these demos."""
import json
from pathlib import Path

import numpy as np
import pytest
from teleop_il.dataset import read_dataset, split

from rll.train_b2 import build_training_set, main

DEMOS = "vendor/teleop-il/datasets/human_demos_100"
OLD = "vendor/teleop-il/datasets/transformed_copies_798"


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    from rll.condition import HEAVY_SLIPPERY, TURNED
    from rll.copies import generate, generate_recovery
    from rll.seeds import CONDITION_COPY_SEEDS, RECOVERY_COPY_SEEDS
    root = tmp_path_factory.mktemp("b2")
    generate(DEMOS, root / "condition", (TURNED, HEAVY_SLIPPERY), CONDITION_COPY_SEEDS[:16])
    generate_recovery(DEMOS, root / "recovery", RECOVERY_COPY_SEEDS[:24])
    return root / "condition", root / "recovery"


@pytest.fixture(scope="module")
def small(folders):
    return build_training_set(DEMOS, OLD, *folders, limit=3)


def _steps(folder, files):
    ds = read_dataset(folder)
    return sum(e.steps for e, entry in zip(ds.episodes, ds.manifest["episodes"]) if entry["file"] in set(files))


def test_no_row_inside_a_disturbance_reaches_the_training_set(small, folders):
    condition, recovery = folders
    rec = read_dataset(recovery).manifest["transform"]["copies"]
    used = small.report["recovery_files"]
    assert len(used) == 3
    masked = sum(rec[f]["disturbance"]["settled_step"] - rec[f]["disturbance"]["push_step"] for f in used)
    ds = read_dataset(DEMOS)
    train_files, _ = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    expected = (_steps(DEMOS, train_files) + _steps(OLD, small.report["old_files"])
                + _steps(condition, small.report["condition_files"]) + _steps(recovery, used) - masked)
    assert masked >= 3 and small.report["masked_rows"] == masked
    assert small.report["rows"] == expected == small.x.shape[0] == small.y.shape[0]


def test_only_copies_of_training_demos_are_used(small, folders):
    CONDITION, RECOVERY = folders
    ds = read_dataset(DEMOS)
    train_files, _ = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    for key, folder in (("old_files", OLD), ("condition_files", CONDITION), ("recovery_files", RECOVERY)):
        copies = read_dataset(folder).manifest["transform"]["copies"]
        assert small.report[key] and all(copies[f]["source_file"] in set(train_files) for f in small.report[key])
    assert small.report["train_demos"] == 80


def test_copies_made_from_other_demos_are_refused(folders):
    with pytest.raises(ValueError, match="not made from"):
        build_training_set(OLD, OLD, *folders, limit=1)       # the old copies stand in for "some other demo folder"


def test_the_command_writes_a_new_policy_folder_that_the_scorer_can_load(folders, tmp_path):
    from rll.condition import STANDARD
    from rll.policy_scores import main as score
    from rll.seeds import DEV_V2
    args = ["--old-copies", OLD, "--condition-copies", str(folders[0]), "--recovery-copies", str(folders[1]),
            "--seed", "0", "--epochs", "1", "--limit", "2", "--runs-dir", str(tmp_path / "runs")]
    assert main(args) == 0 and main(args) == 0
    first, second = sorted((tmp_path / "runs").iterdir())
    assert first.name.endswith("-b2-policy") and first != second
    run = json.loads((first / "run.json").read_text())
    assert (first / "policy.onnx").exists() and (first / "policy.pt").exists()
    assert run["seed"] == 0 and run["m"] == 0.01 and run["training_set"]["masked_rows"] >= 1
    import torch
    weights = torch.load(first / "policy.pt")
    assert run["hidden"] == weights["net.0.weight"].shape[0]      # run.json reports the width of the saved network
    assert score(["--policy", str(first), "--runs-dir", str(tmp_path / "scores")], seeds=DEV_V2[:1],
                 conditions=(STANDARD,)) == 0
