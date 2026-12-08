"""N1, T3 (seam S2): the `export` command. It refuses a source that does not hold, writes a new folder each run, and leaves
the source alone. Sources are hand-made datasets labelled with the K1 command, so every refusal here is a real K1 sidecar
that was then broken."""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image
from synthetic_episodes import lift_episode, write_dataset
from teleop_il.dataset import DatasetWriter

from rll import lerobot_export, task_sentences


def tree_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        h.update(str(p.relative_to(folder)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture
def labelled(tmp_path):
    """(dataset folder, tasks.json) for six synthetic lift episodes, labelled by the K1 command."""
    data = tmp_path / "lift_data"
    write_dataset(data, [lift_episode(s) for s in range(6)])
    runs = tmp_path / "k1"
    assert task_sentences.main(["label", str(data), "--task", "lift", "--runs-dir", str(runs)]) == 0
    return data, next(runs.glob("*-task-sentences")) / "tasks.json"


def export(data, tasks, tmp_path, *extra) -> int:
    return lerobot_export.main(["export", str(data), str(tasks), "--runs-dir", str(tmp_path / "runs"), *extra])


def made(tmp_path) -> list[Path]:
    return sorted((tmp_path / "runs").glob("*-lerobot-export")) if (tmp_path / "runs").exists() else []


def test_export_writes_a_lerobot_dataset_in_a_new_run_folder(labelled, tmp_path):
    data, tasks = labelled
    assert export(data, tasks, tmp_path) == 0
    (folder,) = made(tmp_path)
    root = folder / "dataset"
    assert pq.read_table(root / "data/chunk-000/file-000.parquet").num_rows == 6 * 40
    info = json.loads((root / "meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["fps"]) == (6, 240, 20)
    run = json.loads((folder / "run.json").read_text())
    assert run["passed"] is True and run["n_episodes"] == 6 and "export" in run["command"]


def test_the_sentences_come_from_tasks_json_one_per_episode(labelled, tmp_path):
    data, tasks = labelled
    assert export(data, tasks, tmp_path) == 0
    root = made(tmp_path)[0] / "dataset"
    sidecar = json.loads(tasks.read_text())
    rows = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    assert [r["tasks"] for r in rows] == [[e["sentence"]] for e in sidecar["episodes"]]


def test_the_rll_sidecar_records_seed_source_success_file_and_hash(labelled, tmp_path):
    data, tasks = labelled
    assert export(data, tasks, tmp_path) == 0
    side = json.loads((made(tmp_path)[0] / "dataset/meta/rll_episodes.json").read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    assert side["source"]["folder"] == str(data.resolve())
    assert side["source"]["manifest_sha256"] == hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
    assert side["source"]["tasks_json_sha256"] == hashlib.sha256(tasks.read_bytes()).hexdigest()
    assert side["lerobot_codebase_version"] == "v3.0"
    for i, (entry, m, t) in enumerate(zip(side["episodes"], manifest["episodes"], json.loads(tasks.read_text())["episodes"],
                                          strict=True)):
        assert entry == {"episode_index": i, "file": m["file"], "sha256": m["sha256"], "seed": m["seed"],
                         "source": m["source"], "success": True, "task": "lift", "sentence": t["sentence"]}


def test_export_new_folder_each_run(labelled, tmp_path):
    data, tasks = labelled
    assert export(data, tasks, tmp_path) == 0
    assert export(data, tasks, tmp_path) == 0
    first, second = made(tmp_path)
    assert first != second
    assert (first / "dataset/meta/info.json").read_bytes() == (second / "dataset/meta/info.json").read_bytes()


def test_export_leaves_source_bytes_unchanged(labelled, tmp_path):
    data, tasks = labelled
    before = (tree_hash(data), tasks.read_bytes())
    assert export(data, tasks, tmp_path) == 0
    assert (tree_hash(data), tasks.read_bytes()) == before


def test_export_with_images_writes_png_column(labelled, tmp_path):
    data, tasks = labelled
    images = tmp_path / "images"
    images.mkdir()
    manifest = json.loads((data / "manifest.json").read_text())
    (images / "images_manifest.json").write_text(json.dumps({"camera": "policy", "source_manifest_sha256": hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()}))
    expected = []
    for i, episode in enumerate(manifest["episodes"]):
        with np.load(data / episode["file"], allow_pickle=False) as z:
            arr = np.random.default_rng(i).integers(0, 256, (len(z["time"]), 96, 128, 3), dtype=np.uint8)
        np.savez_compressed(images / f"images_episode_{i:05d}.npz", images=arr)
        expected.extend(arr)
    assert export(data, tasks, tmp_path, "--images", str(images)) == 0
    root = made(tmp_path)[0] / "dataset"
    table = pq.read_table(root / "data/chunk-000/file-000.parquet")
    rows = table.column("observation.images.policy").to_pylist()
    assert len(rows) == len(expected)
    for row, src in zip(rows, expected, strict=True):
        assert row["path"] is None
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(row["bytes"]))), src)
    info = json.loads((root / "meta/info.json").read_text())
    assert info["features"]["observation.images.policy"] == {"dtype": "image", "shape": [96, 128, 3], "names": ["height", "width", "channels"]}


@pytest.mark.parametrize("bad", ["missing", "malformed", "camera", "hash", "episode", "count"])
def test_export_refuses_bad_image_inputs(labelled, tmp_path, capsys, bad):
    data, tasks = labelled
    images = tmp_path / "images"
    images.mkdir()
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if bad == "missing":
        pass
    else:
        payload = {"camera": "policy", "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
        if bad == "camera": payload["camera"] = "wrist"
        if bad == "hash": payload["source_manifest_sha256"] = "0" * 64
        (images / "images_manifest.json").write_text("no json" if bad == "malformed" else json.dumps(payload))
        for i, episode in enumerate(manifest["episodes"]):
            with np.load(data / episode["file"], allow_pickle=False) as z: n = len(z["time"])
            if bad == "episode" and i == 2: continue
            np.savez_compressed(images / f"images_episode_{i:05d}.npz", images=np.zeros((n - (bad == "count" and i == 1), 96, 128, 3), np.uint8))
    capsys.readouterr()
    assert export(data, tasks, tmp_path, "--images", str(images)) == 1
    out = capsys.readouterr()
    assert "FAIL" in out.out and "Traceback" not in out.out
    assert made(tmp_path) == []


# ---- refusals: nothing is written ---------------------------------------------------------------------------------------

def refused(data, tasks, tmp_path, capsys, needle: str) -> None:
    capsys.readouterr()
    assert export(data, tasks, tmp_path) == 1
    out = capsys.readouterr()
    assert "FAIL" in out.out + out.err and needle in out.out + out.err
    assert made(tmp_path) == []                # no run folder, not even an empty one


def test_export_refuses_a_failed_tasks_check(labelled, tmp_path, capsys):
    data, tasks = labelled
    side = json.loads(tasks.read_text())
    side["episodes"][2]["sentence"] = "Put the cube on the marked spot."          # the place task's sentence
    tasks.write_text(json.dumps(side))
    refused(data, tasks, tmp_path, capsys, "sentence")


def test_export_refuses_a_changed_source_manifest(labelled, tmp_path, capsys):
    data, tasks = labelled
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["note"] = "edited after labelling"
    (data / "manifest.json").write_text(json.dumps(manifest, indent=1))
    refused(data, tasks, tmp_path, capsys, "manifest changed")


def test_export_refuses_a_changed_source_episode(labelled, tmp_path, capsys):
    data, tasks = labelled
    path = data / "episode_00003.npz"
    path.write_bytes(path.read_bytes() + b"x")
    refused(data, tasks, tmp_path, capsys, "episode_00003.npz")


def test_export_refuses_an_unsuccessful_episode(tmp_path, capsys):
    # the arrays lift the cube (K1 passes) but the recorded success flag is false: the export carries only successes
    data = tmp_path / "mixed"
    writer = DatasetWriter(data)
    for s in range(4):
        e = lift_episode(s)
        writer.add(dataclasses.replace(e, success=False) if s == 1 else e)
    writer.close({"task": "synthetic"})
    runs = tmp_path / "k1"
    assert task_sentences.main(["label", str(data), "--task", "lift", "--runs-dir", str(runs)]) == 0
    refused(data, next(runs.glob("*-task-sentences")) / "tasks.json", tmp_path, capsys, "episode_00001.npz")


def test_export_refuses_a_dataset_that_is_not_the_one_the_sidecar_labelled(labelled, tmp_path, capsys):
    _, tasks = labelled
    other = tmp_path / "other"
    write_dataset(other, [lift_episode(s) for s in range(6)])
    refused(other, tasks, tmp_path, capsys, "labelled")


@pytest.mark.parametrize("content", ["not json {", "null", "[]", '{"episodes": null}'])
def test_export_prints_fail_not_a_traceback_on_a_malformed_tasks_json(labelled, tmp_path, capsys, content):
    data, tasks = labelled
    tasks.write_text(content)
    refused(data, tasks, tmp_path, capsys, "")


def test_export_prints_fail_when_tasks_json_or_dataset_is_missing(labelled, tmp_path, capsys):
    data, tasks = labelled
    refused(data, tmp_path / "nope.json", tmp_path, capsys, "nope.json")
    refused(tmp_path / "nowhere", tasks, tmp_path, capsys, "")
