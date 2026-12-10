"""Public-interface tests for the two-task LeRobot export merger."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SPEC = importlib.util.spec_from_file_location("merge_exports", Path(__file__).parents[1] / "tools/merge_exports.py")
assert SPEC is not None and SPEC.loader is not None
merge_exports = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = merge_exports
SPEC.loader.exec_module(merge_exports)


FEATURES = {
    "observation.state": {"dtype": "float32", "shape": [6]},
    "observation.environment_state": {"dtype": "float32", "shape": [7]},
    "action": {"dtype": "float32", "shape": [6]},
    "timestamp": {"dtype": "float32", "shape": [1]},
    "frame_index": {"dtype": "int64", "shape": [1]},
    "episode_index": {"dtype": "int64", "shape": [1]},
    "index": {"dtype": "int64", "shape": [1]},
    "task_index": {"dtype": "int64", "shape": [1]},
    "observation.images.policy": {"dtype": "image", "shape": [96, 128, 3]},
}


class FakeHFDataset:
    def __init__(self, table: pa.Table):
        self.data = table

    def select_columns(self, columns):
        return FakeHFDataset(self.data.select(columns))

    def with_format(self, _format):
        return self

    def __getitem__(self, item):
        table = self.data[item]
        return {name: table.column(name).to_numpy() for name in table.column_names}


class FakeLeRobotDataset:
    def __init__(self, root: Path):
        data = pq.read_table(root / "data/chunk-000/file-000.parquet")
        episodes = pd.read_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
        self.hf_dataset = FakeHFDataset(data)
        self.meta = type("Meta", (), {
            "tasks": pd.read_parquet(root / "meta/tasks.parquet"),
            "episodes": {
                int(row.episode_index): row.to_dict() for _, row in episodes.iterrows()
            },
        })()


@pytest.fixture(autouse=True)
def fake_lerobot_loader(monkeypatch):
    monkeypatch.setattr(merge_exports, "_loader", lambda _repo_id, root: FakeLeRobotDataset(root))


def write_info(export: Path, *, fps=20, features=FEATURES, episodes=1, frames=2) -> Path:
    meta = export / "dataset" / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": fps, "features": features,
        "total_episodes": episodes, "total_frames": frames,
    }))
    return export


def _write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def write_fake_export(
    root: Path, task: str, sentence: str, held_out: str, episodes: int,
) -> tuple[Path, dict[str, Path]]:
    export = root / f"{task}-export"
    write_info(export, episodes=episodes, frames=episodes)
    dataset = export / "dataset"
    meta = dataset / "meta"
    tasks_json = root / f"{task}-tasks.json"
    tasks_json.write_text(json.dumps({
        "task": task, "held_out": held_out,
        "episodes": [
            {"file": f"episode_{index:05d}.npz", "sentence": sentence}
            for index in range(episodes)
        ],
    }))
    source_folder = root / f"{task}-source"
    source_folder.mkdir()
    source_manifest = source_folder / "manifest.json"
    source_manifest.write_text(json.dumps({
        "task": task,
        "episodes": [
            {"file": f"episode_{index:05d}.npz", "seed": index, "source": "human+assist"}
            for index in range(episodes)
        ],
    }))
    (meta / "rll_episodes.json").write_text(json.dumps({
        "source": {
            "folder": str(source_folder),
            "manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
            "tasks_json": str(tasks_json),
            "tasks_json_sha256": hashlib.sha256(tasks_json.read_bytes()).hexdigest(),
        },
        "episodes": [
            {"episode_index": index, "file": f"episode_{index:05d}.npz", "seed": index,
             "source": "human+assist", "task": task, "sentence": sentence}
            for index in range(episodes)
        ],
    }))
    pd.DataFrame({"task_index": [0]}, index=pd.Index([sentence], name="task")).to_parquet(meta / "tasks.parquet")
    (meta / "stats.json").write_text("{}")
    _write_parquet(dataset / "data/chunk-000/file-000.parquet", pa.table({
        "episode_index": pa.array(range(episodes), pa.int64()),
        "task_index": pa.array([0] * episodes, pa.int64()),
        "observation.state": pa.array([[0.0] * 6] * episodes),
        "action": pa.array([[0.0] * 6] * episodes),
        "observation.environment_state": pa.array([[0.0] * 7] * episodes),
        "observation.images.policy": pa.array([
            {"bytes": f"{task}-{index}".encode(), "path": None}
            for index in range(episodes)
        ]),
    }))
    _write_parquet(meta / "episodes/chunk-000/file-000.parquet", pa.table({
        "episode_index": pa.array(range(episodes), pa.int64()),
        "dataset_from_index": pa.array(range(episodes), pa.int64()),
        "dataset_to_index": pa.array(range(1, episodes + 1), pa.int64()),
        "tasks": [[sentence]] * episodes,
    }))
    return export, {
        f"{task} info.json": meta / "info.json", f"{task} stats.json": meta / "stats.json",
        f"{task} tasks.parquet": meta / "tasks.parquet", f"{task} sidecar": meta / "rll_episodes.json",
        f"{task} tasks.json": tasks_json, f"{task} data parquet": dataset / "data/chunk-000/file-000.parquet",
        f"{task} episodes parquet": meta / "episodes/chunk-000/file-000.parquet",
        f"{task} source manifest": source_manifest,
    }


def write_fake_merge(root: Path, episodes_per_source: int = 100) -> tuple[Path, dict[str, Path]]:
    lift, lift_files = write_fake_export(
        root, "lift", "Lift it.", "Do not lift it.", episodes_per_source,
    )
    place, place_files = write_fake_export(
        root, "place", "Place it.", "Do not place it.", episodes_per_source,
    )
    run = root / "merge-run"
    dataset = run / "dataset"
    meta = dataset / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v3.0", "fps": 20, "features": FEATURES,
        "total_episodes": episodes_per_source * 2, "total_frames": episodes_per_source * 2,
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "stats.json").write_text(json.dumps({
        name: {"min": [0.0] * size, "max": [0.0] * size, "mean": [0.0] * size,
               "std": [0.0] * size, "count": [episodes_per_source * 2]}
        for name, size in (("observation.state", 6), ("action", 6), ("observation.environment_state", 7))
    }))
    pd.DataFrame({"task_index": [0, 1]}, index=pd.Index(["Lift it.", "Place it."], name="task")).to_parquet(
        meta / "tasks.parquet")
    _write_parquet(dataset / "data/chunk-000/file-000.parquet", pa.table({
        "episode_index": pa.array(range(episodes_per_source * 2), pa.int64()),
        "task_index": pa.array(
            [0] * episodes_per_source + [1] * episodes_per_source, pa.int64(),
        ),
        "observation.state": pa.array([[0.0] * 6] * (episodes_per_source * 2)),
        "action": pa.array([[0.0] * 6] * (episodes_per_source * 2)),
        "observation.environment_state": pa.array([[0.0] * 7] * (episodes_per_source * 2)),
        "observation.images.policy": pa.array([
            {"bytes": f"{task}-{index}".encode(), "path": None}
            for task in ("lift", "place")
            for index in range(episodes_per_source)
        ]),
    }))
    _write_parquet(meta / "episodes/chunk-000/file-000.parquet", pa.table({
        "episode_index": pa.array(range(episodes_per_source * 2), pa.int64()),
        "dataset_from_index": pa.array(range(episodes_per_source * 2), pa.int64()),
        "dataset_to_index": pa.array(range(1, episodes_per_source * 2 + 1), pa.int64()),
        "tasks": (
            [["Lift it."]] * episodes_per_source + [["Place it."]] * episodes_per_source
        ),
    }))
    manifest = {
        "format_version": 1, "repo_id": "local/s1_both_images",
        "sources": {
            "lift": {"folder": str(lift.resolve()), "repo_id": "local/s1_lift_images"},
            "place": {"folder": str(place.resolve()), "repo_id": "local/s1_place_images"},
        },
        "tasks": {
            "lift": {"episodes": [0, episodes_per_source - 1], "frames": episodes_per_source,
                     "sentences_used": ["Lift it."], "held_out": "Do not lift it."},
            "place": {"episodes": [episodes_per_source, episodes_per_source * 2 - 1],
                      "frames": episodes_per_source, "sentences_used": ["Place it."],
                      "held_out": "Do not place it."},
        },
        "total_episodes": episodes_per_source * 2, "total_frames": episodes_per_source * 2,
        "fps": 20,
        "features": {name: value["shape"] for name, value in FEATURES.items()},
    }
    (run / "merge.json").write_text(json.dumps(manifest))
    files = {
        "merge.json": run / "merge.json", "merged info.json": meta / "info.json",
        "merged stats.json": meta / "stats.json", "merged tasks.parquet": meta / "tasks.parquet",
        "merged data parquet": dataset / "data/chunk-000/file-000.parquet",
        "merged episodes parquet": meta / "episodes/chunk-000/file-000.parquet",
        **lift_files, **place_files,
    }
    return run, files


def test_missing_command_fails_loudly(capsys):
    assert merge_exports.main([]) == 1
    assert capsys.readouterr().out.startswith("FAIL: usage:")


def test_merge_refuses_exports_with_different_fps(tmp_path, capsys):
    lift = write_info(tmp_path / "lift")
    place = write_info(tmp_path / "place", fps=30)

    assert merge_exports.main(["merge", "--lift", str(lift), "--place", str(place)]) == 1
    output = capsys.readouterr().out
    assert output == "FAIL: source fps differ: lift 20, place 30\n"


def test_merge_refuses_exports_with_different_feature_shapes(tmp_path, capsys):
    lift = write_info(tmp_path / "lift")
    changed = json.loads(json.dumps(FEATURES))
    changed["action"]["shape"] = [7]
    place = write_info(tmp_path / "place", features=changed)

    assert merge_exports.main(["merge", "--lift", str(lift), "--place", str(place)]) == 1
    assert capsys.readouterr().out == "FAIL: source features or shapes differ\n"


def test_merge_refuses_a_missing_source_folder(tmp_path, capsys):
    assert merge_exports.main([
        "merge", "--lift", str(tmp_path / "missing-lift"), "--place", str(tmp_path / "missing-place"),
    ]) == 1
    output = capsys.readouterr().out
    assert output == "FAIL: both source folders must contain dataset/\n"


def test_check_rejects_a_valid_manifest_with_the_wrong_source_repo_id(tmp_path, capsys):
    run, files = write_fake_merge(tmp_path)
    manifest = json.loads(files["merge.json"].read_text())
    manifest["sources"]["lift"]["repo_id"] = "local/wrong"
    files["merge.json"].write_text(json.dumps(manifest))

    assert merge_exports.main(["check", str(run)]) == 1
    assert capsys.readouterr().out == "FAIL: merge.json source lift has the wrong repo_id\n"


def test_check_compares_source_tasks_json_episode_sentences(tmp_path, capsys):
    run, files = write_fake_merge(tmp_path)
    registry = json.loads(files["lift tasks.json"].read_text())
    registry["episodes"][0]["sentence"] = "A swapped sentence."
    files["lift tasks.json"].write_text(json.dumps(registry))
    sidecar = json.loads(files["lift sidecar"].read_text())
    sidecar["source"]["tasks_json_sha256"] = hashlib.sha256(files["lift tasks.json"].read_bytes()).hexdigest()
    files["lift sidecar"].write_text(json.dumps(sidecar))

    assert merge_exports.main(["check", str(run)]) == 1
    output = capsys.readouterr().out
    assert output == "FAIL: source lift tasks.json episode 0 sentence differs from its sidecar\n"


def test_check_independently_requires_100_episodes_per_source(tmp_path, capsys):
    run, _ = write_fake_merge(tmp_path, episodes_per_source=1)

    assert merge_exports.main(["check", str(run)]) == 1
    assert "expected 100 episodes per source" in capsys.readouterr().out


def test_check_accepts_an_untouched_merge(tmp_path, capsys):
    run, _ = write_fake_merge(tmp_path)

    assert merge_exports.main(["check", str(run)]) == 0
    assert "PASS: 200 episodes and 200 frames" in capsys.readouterr().out


@pytest.mark.parametrize("feature", ["observation.state", "action", "observation.environment_state"])
def test_check_compares_every_numeric_row_with_the_source_exports(tmp_path, capsys, feature):
    run, files = write_fake_merge(tmp_path)
    path = files["merged data parquet"]
    table = pq.read_table(path)
    index = table.schema.get_field_index(feature)
    values = table.column(index).to_pylist()
    values[1] = [value + 1.0 for value in values[1]]
    pq.write_table(table.set_column(index, table.schema.field(index), pa.array(values, type=table.schema.field(index).type)), path)
    assert merge_exports.main(["check", str(run)]) == 1
    output = capsys.readouterr().out
    assert f"{feature}: lift row 1 differs between source and merged data" in output


def test_check_compares_every_image_row_with_the_source_exports(tmp_path, capsys):
    run, files = write_fake_merge(tmp_path)
    path = files["merged data parquet"]
    table = pq.read_table(path)
    index = table.schema.get_field_index("observation.images.policy")
    values = table.column(index).to_pylist()
    values[50], values[51] = values[51], values[50]
    pq.write_table(
        table.set_column(index, table.schema.field(index), pa.array(values, type=table.schema.field(index).type)),
        path,
    )

    assert merge_exports.main(["check", str(run)]) == 1
    assert "observation.images.policy: lift row 50 differs" in capsys.readouterr().out


def test_check_compares_frames_per_episode(tmp_path, capsys):
    run, files = write_fake_merge(tmp_path)
    path = files["merged data parquet"]
    table = pq.read_table(path)
    index = table.schema.get_field_index("episode_index")
    changed = table.column(index).to_pylist()
    changed[0] = 1
    pq.write_table(
        table.set_column(index, table.schema.field(index), pa.array(changed, type=table.schema.field(index).type)),
        path,
    )
    assert merge_exports.main(["check", str(run)]) == 1
    assert "lift episode 0 has 1 source frames and 0 merged frames" in capsys.readouterr().out


@pytest.mark.parametrize("stat", ["min", "max", "mean", "std", "count"])
def test_check_recomputes_training_stats_from_merged_data(tmp_path, capsys, stat):
    run, files = write_fake_merge(tmp_path)
    stats = json.loads(files["merged stats.json"].read_text())
    stats["action"][stat] = [9] if stat == "count" else [9.0] * 6
    files["merged stats.json"].write_text(json.dumps(stats))
    assert merge_exports.main(["check", str(run)]) == 1
    output = capsys.readouterr().out
    assert f"action {stat} in merged stats.json differs from the merged data" in output


@pytest.mark.parametrize("label", ["lift tasks.json", "lift source manifest"])
def test_check_validates_stored_source_hashes(tmp_path, capsys, label):
    run, files = write_fake_merge(tmp_path)
    files[label].write_text(files[label].read_text() + "\n")
    assert merge_exports.main(["check", str(run)]) == 1
    assert "SHA-256 differs from the source sidecar" in capsys.readouterr().out


def test_check_rejects_a_hash_consistent_but_malformed_source_manifest(tmp_path, capsys):
    run, files = write_fake_merge(tmp_path)
    files["lift source manifest"].write_text("{}")
    sidecar = json.loads(files["lift sidecar"].read_text())
    sidecar["source"]["manifest_sha256"] = hashlib.sha256(files["lift source manifest"].read_bytes()).hexdigest()
    files["lift sidecar"].write_text(json.dumps(sidecar))
    assert merge_exports.main(["check", str(run)]) == 1
    assert "manifest.json needs a non-empty episodes list of objects" in capsys.readouterr().out


@pytest.mark.parametrize("label", [
    "merge.json", "merged info.json", "merged stats.json", "merged tasks.parquet",
    "merged data parquet", "merged episodes parquet",
    "lift info.json", "lift stats.json", "lift tasks.parquet", "lift sidecar", "lift tasks.json",
    "lift data parquet", "lift episodes parquet",
    "lift source manifest",
    "place info.json", "place stats.json", "place tasks.parquet", "place sidecar", "place tasks.json",
    "place data parquet", "place episodes parquet",
    "place source manifest",
])
def test_every_file_the_checker_reads_fails_cleanly_when_malformed(tmp_path, capsys, label):
    run, files = write_fake_merge(tmp_path)
    files[label].write_bytes(b"not a valid file")

    assert merge_exports.main(["check", str(run)]) == 1
    output = capsys.readouterr().out
    assert output.startswith("FAIL:")
    assert "Traceback" not in output
    assert files[label].name in output or label == "merge.json"


@pytest.mark.slow
def test_real_exports_merge_and_sentence_corruption_is_detected(tmp_path):
    repo = Path(__file__).parents[1]
    lift = repo / "runs/20261209T135325Z-lerobot-export"
    place = repo / "runs/20261209T140721Z-lerobot-export"
    if not lift.is_dir() or not place.is_dir():
        pytest.skip("real exports are not present in this worktree")
    tool = repo / "tools/merge_exports.py"
    project = repo / "tools/lerobot_check"
    command = ["uv", "run", "--project", str(project), "python", str(tool)]
    env = {**os.environ, "UV_CACHE_DIR": "/tmp/rll-uv-cache"}
    env.pop("PYTHONPATH", None)
    merged = subprocess.run(command + [
        "merge", "--lift", str(lift),
        "--place", str(place),
        "--runs-dir", str(tmp_path / "runs"),
    ], cwd=repo, env=env, text=True, capture_output=True, check=False)
    assert merged.returncode == 0, merged.stdout + merged.stderr
    run = next((tmp_path / "runs").glob("*-lerobot-merge"))
    checked = subprocess.run(command + ["check", str(run)], cwd=repo, env=env, text=True, capture_output=True, check=False)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "PASS" in checked.stdout

    tasks_path = run / "dataset/meta/tasks.parquet"
    tasks = pd.read_parquet(tasks_path)
    labels = list(tasks.index)
    labels[0], labels[1] = labels[1], labels[0]
    tasks.index = pd.Index(labels, name="task")
    tasks.to_parquet(tasks_path)
    corrupted = subprocess.run(command + ["check", str(run)], cwd=repo, env=env, text=True, capture_output=True, check=False)
    assert corrupted.returncode == 1
    assert "sentence" in corrupted.stdout.lower()
