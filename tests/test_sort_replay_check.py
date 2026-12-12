import hashlib
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from teleop_il.dataset import MANIFEST, DatasetWriter, read_dataset

from rll.seeds import HUMAN_SORT_SEEDS
from rll.sort_replay_check import main
from rll.sort_scene import SortEnv, sentence_for


@pytest.fixture(scope="module")
def dry_run_dataset(tmp_path_factory):
    work = tmp_path_factory.mktemp("sort_teleop")
    recorded = subprocess.run(
        [sys.executable, "-m", "rll.sort_teleop", "record", "--attempt-secs", "20", "--tray", "left", "--dry-run"],
        cwd=work, capture_output=True, text=True, timeout=60, check=False,
    )
    assert recorded.returncode == 0, recorded.stderr
    (run,) = (work / "runs").iterdir()
    dataset = run / "dataset"
    assert len(read_dataset(dataset).episodes) > 1, recorded.stdout
    return dataset


def _check(tmp_path, dataset, *args):
    runs = tmp_path / "runs"
    before = set(runs.glob("*-sort-replay-check"))
    completed = subprocess.run(
        [sys.executable, "-m", "rll.sort_replay_check", str(dataset), *args],
        cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False,
    )
    (run,) = set(runs.glob("*-sort-replay-check")) - before
    assert (run / "output.txt").read_text() == completed.stdout + completed.stderr
    return completed, json.loads((run / "result.json").read_text())


def test_dry_run_demonstrations_replay(tmp_path, dry_run_dataset):
    dataset = read_dataset(dry_run_dataset)
    cmd, result = _check(tmp_path, dry_run_dataset)
    assert cmd.returncode == 0, cmd.stderr
    count = len(dataset.episodes)
    assert result["replayed"] == result["total"] == count
    assert result["fraction"] == 1 and result["passed"]
    assert cmd.stdout.splitlines() == [
        *(f"episode {i} seed {entry['seed']} ({entry['file']}): replayed ok"
          for i, entry in enumerate(dataset.manifest["episodes"])),
        f"replayed {count} of {count}",
    ]


def test_tampered_targets_fail_and_are_listed(tmp_path, dry_run_dataset):
    original, clean, *_ = read_dataset(dry_run_dataset).episodes
    hold = np.broadcast_to(original.initial_state["ctrl"], original.joint_targets.shape)
    dataset = tmp_path / "tampered"
    writer = DatasetWriter(dataset)
    path = writer.add(replace(original, joint_targets=hold))
    writer.add(clean)
    writer.close({"tray": "left"})

    cmd, result = _check(tmp_path, dataset)
    assert cmd.returncode == 1
    assert f"episode 0 seed {original.seed} ({path.name}): replayed not ok" in cmd.stdout
    assert "replayed 1 of 2" in cmd.stdout
    assert f"did not replay: {path.name} (seed {original.seed})" in cmd.stdout
    assert result["fraction"] == 0.5 and not result["passed"]

    cmd, result = _check(tmp_path, dataset, "--min-fraction", "0.5")
    assert cmd.returncode == 0 and result["passed"]


def test_scripted_tray_label_overrides_seed_and_preserves_the_snapshot(tmp_path, dry_run_dataset):
    original = read_dataset(dry_run_dataset).episodes[0]
    env = SortEnv()
    seed = next(seed for seed in HUMAN_SORT_SEEDS if env.reset(seed)["target_tray"] != "left")
    dataset = tmp_path / "dataset"
    writer = DatasetWriter(dataset)
    path = writer.add(replace(original, seed=seed))
    writer.close({"task": "sort"})
    (tmp_path / "tasks.json").write_text(json.dumps({
        "episodes": [{"file": path.name, "seed": seed, "sentence": sentence_for("left")}],
    }))

    cmd, result = _check(tmp_path, dataset)
    assert cmd.returncode == 0, cmd.stdout + cmd.stderr
    assert result["episodes"][0]["tray"] == "left"


@pytest.mark.parametrize("problem", ["missing manifest", "bad json", "missing array", "list seed", "null seed",
                                     "array seed", "object seed", "missing episode", "missing initial state",
                                     "empty manifest", "wrong executed shape", "nonfinite executed targets"])
def test_malformed_dataset_prints_one_fail_line(tmp_path, dry_run_dataset, problem, monkeypatch, capsys):
    dataset = tmp_path / "malformed"
    dataset.mkdir()
    original = json.loads((dry_run_dataset / MANIFEST).read_text())
    entry = original["episodes"][0]
    manifest = {**original, "episodes": [] if problem == "empty manifest" else [entry]}
    if problem == "list seed":
        entry["seed"] = [entry["seed"]]
    if problem == "null seed":
        entry["seed"] = None
    if problem != "missing episode":
        file = dataset / entry["file"]
        with np.load(dry_run_dataset / file.name, allow_pickle=False) as archive:
            missing = {"missing array": "joint_targets", "missing initial state": "init_qpos"}.get(problem)
            arrays = {key: archive[key] for key in archive.files if key != missing}
            if problem == "array seed":
                arrays["seed"] = np.array([entry["seed"]])
            if problem == "object seed":
                arrays["seed"] = np.array(None)
            if problem == "wrong executed shape":
                arrays["executed_targets"] = arrays["joint_targets"][:-1]
            if problem == "nonfinite executed targets":
                arrays["executed_targets"] = np.full_like(arrays["joint_targets"], np.nan)
            np.savez_compressed(file, **arrays)
        entry["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    if problem != "missing manifest":
        (dataset / MANIFEST).write_text("{" if problem == "bad json" else json.dumps(manifest))

    monkeypatch.chdir(tmp_path)
    assert main([str(dataset)]) == 1
    output = capsys.readouterr()
    assert not output.out
    (line,) = output.err.splitlines()
    assert line.startswith(f"FAIL: {dataset}:")
    (run,) = (tmp_path / "runs").glob("*-sort-replay-check")
    assert (run / "output.txt").read_text() == output.err
    result = json.loads((run / "result.json").read_text())
    assert result["error"] == line and not result["passed"]
