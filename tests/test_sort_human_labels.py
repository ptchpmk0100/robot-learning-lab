"""Contracts for the human sorting labeller, merger, and export handoff."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from teleop_il.dataset import DatasetWriter, read_dataset
from test_sort_demos import FakeEnv, FakeExpert

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ and tools/ import as packages

from rll import sort_demos
from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEMO_SEEDS
from rll.sort_scene import TRAYS, SortEnv, sentence_for
from rll.task_sentences import check
from scripts.sort_human_labels import main
from tools.colab_train import read_sort_trays

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sort_human_labels.py"


def _command(*args):
    result = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def _json(path):
    return json.loads(path.read_text())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _one_run(parent):
    (folder,) = parent.iterdir()
    return folder


@pytest.fixture(scope="module")
def human_episodes(tmp_path_factory):
    runs = tmp_path_factory.mktemp("recorded") / "runs"
    _command("-m", "rll.sort_teleop", "record", "--dry-run", "--tray", "left", "--attempt-secs", 20,
             "--episodes", 5, "--out", runs)
    episodes = read_dataset(_one_run(runs) / "dataset").episodes[:2]
    assert len(episodes) == 2
    # Retain the recorded final pose and pre-action states while keeping rendering small.
    return [
        replace(episode, **{key: getattr(episode, key)[-2:] for key in
                            ("time", "qpos", "qvel", "joint_targets", "cube_pose", "tracking_lost", "assist_active")})
        for episode in episodes
    ]


def _human_dataset(runs, episodes):
    folder = new_run_folder(runs, "tiny-human")
    writer = DatasetWriter(folder / "dataset")
    for episode in episodes:
        writer.add(episode)
    writer.close({"task": "sort", "tray": "left", "dry_run": True,
                  "attempted_seeds": [episode.seed for episode in episodes]})
    return folder / "dataset"


@pytest.fixture
def sources(tmp_path, monkeypatch, human_episodes):
    class ScriptedFixtureEnv(FakeEnv):
        def reset(self, seed, tray=None):
            obs = super().reset(seed, tray)
            env = SortEnv()
            env.reset(seed, tray=tray)
            self.data.qpos = env.data.qpos.copy()
            self.data.qvel = env.data.qvel.copy()
            return obs

    runs = tmp_path / "runs"
    scripted_runs = runs / "scripted"
    with monkeypatch.context() as patch:
        patch.setattr(sort_demos, "TRAYS", ("left", "middle"))
        assert sort_demos.main(["--per-tray", "1", "--runs-dir", str(scripted_runs)],
                               seeds=SORT_DEMO_SEEDS[:4:2], env_factory=ScriptedFixtureEnv,
                               expert_factory=FakeExpert, max_steps=1) == 0

    dataset = _human_dataset(runs, human_episodes)
    labelled_runs = runs / "labels"
    _command(SCRIPT, "label", dataset, "--runs-dir", labelled_runs)
    return _one_run(scripted_runs), _one_run(labelled_runs), dataset


def test_merge_exports_and_is_indexed_for_colab(tmp_path, monkeypatch, sources):
    scripted, human, dataset = sources
    assert check(human / "tasks.json") == 0
    human_labels = _json(human / "tasks.json")["episodes"]
    assert [row["sentence"] for row in human_labels] == [sentence_for("left")] * 2
    assert not (dataset / "tasks.json").exists()

    runs = tmp_path / "runs"
    combined = runs / "combined"
    _command(SCRIPT, "merge", combined, "--scripted", scripted / "dataset", "--human", human)
    merged = _one_run(combined)
    assert check(merged / "tasks.json") == 0
    expected = _json(scripted / "tasks.json")["episodes"] + human_labels
    merged_labels = _json(merged / "tasks.json")["episodes"]
    assert len(merged_labels) == 4
    for actual, original in zip(merged_labels, expected, strict=True):
        assert actual == {**original, "file": actual["file"]}
        assert _sha(merged / "dataset" / actual["file"]) == original["sha256"]

    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    exports = runs / "exports"
    _command("-m", "rll.lerobot_export", "export", merged / "dataset", merged / "tasks.json", "--runs-dir", exports)
    exported = _one_run(exports) / "dataset"
    assert read_sort_trays(exported) == {"left": [0, 2, 3], "middle": [1], "right": []}
    index = _json(exported / "meta" / "rll_episodes.json")["episodes"]
    assert [row["seed"] for row in index] == [row["seed"] for row in expected]


def test_repeated_episodes_are_independent_byte_copies(tmp_path, sources):
    scripted, human, dataset = sources
    out = tmp_path / "runs" / "repeat"
    assert main(["merge", str(out), "--scripted", str(scripted), "--human", str(human), "--human-repeat", "3"]) == 0
    merged = _one_run(out)
    assert check(merged / "tasks.json") == 0
    rows = _json(merged / "tasks.json")["episodes"]
    human_rows = _json(human / "tasks.json")["episodes"]
    assert len(rows) == 8
    for actual, original in zip(rows[2:], human_rows * 3, strict=True):
        target, source = merged / "dataset" / actual["file"], dataset / original["file"]
        assert target.read_bytes() == source.read_bytes()
        assert target.stat().st_nlink == 1
        assert target.stat().st_ino != source.stat().st_ino
    assert len({row["file"] for row in rows}) == len(rows)


def _assert_failed(capsys, out, *mentions):
    captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = captured.err.splitlines()
    assert line.startswith("FAIL: ")
    assert all(str(mention) in line for mention in mentions)
    assert not out.exists()


def test_label_reports_all_seed_pose_disagreements(tmp_path, capsys, human_episodes):
    runs = tmp_path / "runs"
    wrong = []
    for episode in human_episodes:
        pose = episode.cube_pose.copy()
        pose[-1, :2] = TRAYS["right"].center_xy
        wrong.append(replace(episode, cube_pose=pose, success=True))
    dataset = _human_dataset(runs, wrong)
    out = runs / "labelled"
    assert main(["label", str(dataset), "--runs-dir", str(out)]) == 1
    _assert_failed(capsys, out, dataset, "final cube pose", *(episode.seed for episode in wrong))


@pytest.mark.parametrize("bad", ["null seed", "list seed", "missing seed", "null entry", "missing file", "sha256",
                                 "archive missing key", "archive list seed", "archive null seed"])
def test_label_rejects_malformed_dataset(tmp_path, capsys, human_episodes, bad):
    runs = tmp_path / "runs"
    original = _human_dataset(runs, human_episodes)
    broken = new_run_folder(runs, "broken-human") / "dataset"
    broken.mkdir()
    manifest = _json(original / "manifest.json")
    entry = manifest["episodes"][0]
    episode_file = broken / entry["file"]
    if bad == "null seed":
        entry["seed"] = None
    elif bad == "list seed":
        entry["seed"] = [entry["seed"]]
    elif bad == "missing seed":
        del entry["seed"]
    elif bad == "null entry":
        manifest["episodes"][0] = None
    elif bad == "missing file":
        entry["file"] = "missing.npz"
    elif bad == "sha256":
        entry["sha256"] = "0" * 64
    for source in original.glob("*.npz"):
        target = broken / source.name
        if bad.startswith("archive") and target == episode_file:
            with np.load(source, allow_pickle=False) as archive:
                arrays = dict(archive)
            if bad == "archive missing key":
                del arrays["cube_pose"]
            elif bad == "archive list seed":
                arrays["seed"] = [entry["seed"]]
            else:
                arrays["seed"] = None
            np.savez_compressed(target, **arrays)
            entry["sha256"] = _sha(target)
        else:
            target.write_bytes(source.read_bytes())
    manifest_path = broken / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    out = runs / "labelled"
    assert main(["label", str(broken), "--runs-dir", str(out)]) == 1
    _assert_failed(capsys, out, manifest_path)


@pytest.mark.parametrize("role", ["scripted", "human"])
@pytest.mark.parametrize("bad", ["null seed", "list seed", "missing seed", "null entry", "missing file", "sha256",
                                 "missing sidecar", "manifest sha256"])
def test_merge_validates_both_sidecars(tmp_path, capsys, sources, role, bad):
    capsys.readouterr()
    scripted, human, _ = sources
    source = scripted if role == "scripted" else human
    replacement = new_run_folder(tmp_path / "runs", "broken-labels")
    tasks = _json(source / "tasks.json")
    entry = tasks["episodes"][0]
    if bad == "null seed":
        entry["seed"] = None
    elif bad == "list seed":
        entry["seed"] = [entry["seed"]]
    elif bad == "missing seed":
        del entry["seed"]
    elif bad == "null entry":
        tasks["episodes"][0] = None
    elif bad == "missing file":
        entry["file"] = "missing.npz"
    elif bad == "sha256":
        entry["sha256"] = "0" * 64
    elif bad == "manifest sha256":
        tasks["source"]["manifest_sha256"] = "0" * 64
    sidecar = replacement / "tasks.json"
    if bad != "missing sidecar":
        sidecar.write_text(json.dumps(tasks))

    out = tmp_path / "runs" / "combined"
    inputs = {"scripted": scripted, "human": human, role: replacement}
    assert main(["merge", str(out), "--scripted", str(inputs["scripted"]), "--human", str(inputs["human"])]) == 1
    compared = []
    if bad in ("missing file", "sha256", "manifest sha256"):
        compared.append(Path(tasks["source"]["folder"]) / "manifest.json")
    _assert_failed(capsys, out, sidecar, *compared)
