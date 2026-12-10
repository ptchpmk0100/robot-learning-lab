"""Merge lift/place LeRobot v3 exports and independently verify the result.

The checker compares every state, action, environment-state and camera-image row with the two source exports, checks frames
per episode, and recomputes the min, max, mean, standard deviation and count used for training normalization. It does not
recompute the q01..q99 fields because LeRobot stores bounds aggregated from per-episode quantiles rather than global
quantiles. Scalar index-feature statistics are copied by the merger and are not training inputs, so they are parsed but not
recomputed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", "/tmp/rll-hf-cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/rll-hf-cache/datasets")

USAGE = (
    "merge_exports.py merge --lift EXPORT_RUN --place EXPORT_RUN [--runs-dir runs] | "
    "merge_exports.py check MERGE_RUN"
)
REPO_IDS = {
    "lift": "local/s1_lift_images",
    "place": "local/s1_place_images",
    "merged": "local/s1_both_images",
}
EXPECTED_EPISODES = 100
IMAGE = "observation.images.policy"
SPOT_FEATURES = ("observation.state", "action", IMAGE)
TRAINING_STATS = ("observation.state", "action", "observation.environment_state")


class Fail(Exception):
    """An expected input or verification failure."""


@dataclass
class Source:
    run: Path
    root: Path
    info: dict
    held_out: str
    sentences: list[str]
    frames: int


def _json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise Fail(f"cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise Fail(f"{label} {path} is not a JSON object")
    return value


def _sha256(path: Path, label: str) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise Fail(f"cannot read {label} {path}: {error}") from error


def _stored_hash(source: dict, key: str, path: Path, label: str) -> None:
    expected = source.get(key)
    if not isinstance(expected, str) or len(expected) != 64:
        raise Fail(f"source sidecar has no valid {key}")
    if _sha256(path, label) != expected:
        raise Fail(f"{label} {path}: SHA-256 differs from the source sidecar")


def _parquet(path: Path, label: str, columns: list[str] | None = None) -> pa.Table:
    try:
        return pq.read_table(path, columns=columns)
    except Exception as error:
        raise Fail(f"cannot read {label} {path}: {type(error).__name__}: {error}") from error


def _parquet_files(root: Path, relative: str, label: str) -> list[Path]:
    files = sorted((root / relative).rglob("*.parquet"))
    if not files:
        raise Fail(f"no parquet file under {root / relative} ({label})")
    return files


def _tables(files: list[Path], label: str, columns: list[str] | None = None) -> pa.Table:
    tables = [_parquet(path, label, columns) for path in files]
    try:
        return pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    except Exception as error:
        raise Fail(f"cannot combine {label}: {type(error).__name__}: {error}") from error


def _tasks(path: Path, label: str) -> pd.DataFrame:
    _parquet(path, label)
    try:
        tasks = pd.read_parquet(path)
    except Exception as error:
        raise Fail(f"cannot read {label} {path}: {type(error).__name__}: {error}") from error
    if "task_index" not in tasks.columns or tasks.index.name != "task" or not tasks.index.is_unique:
        raise Fail(f"{label} {path} needs a unique task index and a task_index column")
    if not all(isinstance(value, str) for value in tasks.index):
        raise Fail(f"{label} {path} has a non-text task sentence")
    return tasks


def _info_file(root: Path, label: str) -> dict:
    info = _json(root / "meta/info.json", f"{label} info.json")
    if type(info.get("fps")) is not int or not isinstance(info.get("features"), dict):
        raise Fail(f"{root / 'meta/info.json'} needs an integer fps and a features object")
    for key in ("total_episodes", "total_frames"):
        if type(info.get(key)) is not int:
            raise Fail(f"{root / 'meta/info.json'}: {key} is not an integer")
    for name, feature in info["features"].items():
        shape = feature.get("shape") if isinstance(feature, dict) else None
        if not isinstance(name, str) or not isinstance(shape, list) or not all(type(v) is int for v in shape):
            raise Fail(f"{root / 'meta/info.json'} has a malformed feature {name!r}")
    return info


def _feature_shapes(info: dict) -> dict[str, list[int]]:
    return {name: feature["shape"] for name, feature in info["features"].items()}


def _source_for_merge(run: Path, task: str) -> Source:
    """Read and validate a source before aggregation (not used by check)."""
    run = Path(run).resolve()
    root = run / "dataset"
    if not root.is_dir():
        raise Fail(f"source folder {run} has no dataset/ folder")
    info = _info_file(root, task)
    _json(root / "meta/stats.json", f"{task} stats.json")
    tasks = _tasks(root / "meta/tasks.parquet", f"{task} tasks.parquet")
    sidecar = _json(root / "meta/rll_episodes.json", f"{task} sidecar")
    entries = sidecar.get("episodes")
    source_meta = sidecar.get("source")
    if not isinstance(entries, list) or not isinstance(source_meta, dict):
        raise Fail(f"{task} rll_episodes.json needs source and episodes objects")
    if len(entries) != info["total_episodes"]:
        raise Fail(f"{task} sidecar has {len(entries)} episodes, info.json has {info['total_episodes']}")
    path = source_meta.get("tasks_json")
    if not isinstance(path, str):
        raise Fail(f"{task} sidecar source.tasks_json is missing or not text")
    registry = _json(Path(path), f"{task} tasks.json")
    if registry.get("task") != task or not isinstance(registry.get("held_out"), str):
        raise Fail(f"{path} is not a {task} tasks.json with a held_out sentence")
    sentences = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.get("episode_index") != index or entry.get("task") != task:
            raise Fail(f"{task} sidecar episode {index} is malformed, out of order, or has the wrong task")
        sentence = entry.get("sentence")
        if not isinstance(sentence, str):
            raise Fail(f"{task} sidecar episode {index} has no text sentence")
        sentences.append(sentence)
    if registry["held_out"] in sentences:
        raise Fail(f"{task} held-out sentence is used by a source episode")
    data = _tables(
        _parquet_files(root, "data", f"{task} data"),
        f"{task} data parquet",
        ["episode_index", "task_index"],
    ).to_pandas()
    episodes = _tables(
        _parquet_files(root, "meta/episodes", f"{task} episode metadata"),
        f"{task} episodes parquet",
        ["episode_index", "dataset_from_index", "dataset_to_index", "tasks"],
    ).to_pandas()
    if len(data) != info["total_frames"] or len(episodes) != info["total_episodes"]:
        raise Fail(f"{task} parquet counts disagree with info.json")
    index_to_sentence = {int(row.task_index): str(index) for index, row in tasks.iterrows()}
    for index, sentence in enumerate(sentences):
        rows = data[data["episode_index"] == index]
        try:
            found = {index_to_sentence[int(value)] for value in rows["task_index"].unique()}
        except (KeyError, ValueError, TypeError) as error:
            raise Fail(f"{task} data parquet has an invalid task_index: {error}") from error
        if found != {sentence}:
            raise Fail(f"{task} episode {index} sentence differs between its sidecar and data parquet")
    return Source(run, root, info, registry["held_out"], sentences, len(data))


def _new_run_folder(runs_dir: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    runs_dir.mkdir(parents=True, exist_ok=True)
    for number in range(1, 1000):
        name = f"{stamp}-lerobot-merge" if number == 1 else f"{stamp}-{number}-lerobot-merge"
        folder = runs_dir / name
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise Fail(f"could not create a new run folder under {runs_dir}")


def merge(lift_run: Path, place_run: Path, runs_dir: Path) -> int:
    lift_root, place_root = Path(lift_run).resolve() / "dataset", Path(place_run).resolve() / "dataset"
    if not lift_root.is_dir() or not place_root.is_dir():
        raise Fail("both source folders must contain dataset/")
    lift_meta, place_meta = _info_file(lift_root, "lift"), _info_file(place_root, "place")
    if lift_meta["fps"] != place_meta["fps"]:
        raise Fail(f"source fps differ: lift {lift_meta['fps']}, place {place_meta['fps']}")
    if _feature_shapes(lift_meta) != _feature_shapes(place_meta):
        raise Fail("source features or shapes differ")
    lift = _source_for_merge(lift_run, "lift")
    place = _source_for_merge(place_run, "place")
    lift_features = _feature_shapes(lift.info)
    if len(lift.sentences) != EXPECTED_EPISODES or len(place.sentences) != EXPECTED_EPISODES:
        raise Fail(
            f"expected {EXPECTED_EPISODES} episodes per source, got lift {len(lift.sentences)} and "
            f"place {len(place.sentences)}"
        )
    try:
        from lerobot.datasets.aggregate import aggregate_datasets
    except Exception as error:
        raise Fail(f"LeRobot 0.7.0 aggregate_datasets is unavailable: {type(error).__name__}: {error}") from error
    folder = _new_run_folder(Path(runs_dir))
    aggregate_datasets(
        [REPO_IDS["lift"], REPO_IDS["place"]],
        REPO_IDS["merged"],
        roots=[lift.root, place.root],
        aggr_root=folder / "dataset",
    )
    manifest = {
        "format_version": 1,
        "repo_id": REPO_IDS["merged"],
        "sources": {
            "lift": {"folder": str(lift.run), "repo_id": REPO_IDS["lift"]},
            "place": {"folder": str(place.run), "repo_id": REPO_IDS["place"]},
        },
        "tasks": {
            "lift": {
                "episodes": [0, EXPECTED_EPISODES - 1], "frames": lift.frames,
                "sentences_used": sorted(set(lift.sentences)), "held_out": lift.held_out,
            },
            "place": {
                "episodes": [EXPECTED_EPISODES, EXPECTED_EPISODES * 2 - 1], "frames": place.frames,
                "sentences_used": sorted(set(place.sentences)), "held_out": place.held_out,
            },
        },
        "total_episodes": EXPECTED_EPISODES * 2,
        "total_frames": lift.frames + place.frames,
        "fps": lift.info["fps"],
        "features": lift_features,
    }
    (folder / "merge.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("task   episodes   frames   sentences")
    print(f"lift   0-99       {lift.frames:<7} {len(set(lift.sentences))}")
    print(f"place  100-199    {place.frames:<7} {len(set(place.sentences))}")
    print(f"written to {folder}")
    return 0


def _check_source(run: Path, task: str) -> Source:
    """Independently read a source for check; deliberately separate from merge validation."""
    run = Path(run)
    root = run / "dataset"
    if not root.is_dir():
        raise Fail(f"source folder {run} has no dataset/ folder")
    info = _info_file(root, f"source {task}")
    _json(root / "meta/stats.json", f"source {task} stats.json")
    _tasks(root / "meta/tasks.parquet", f"source {task} tasks.parquet")
    sidecar = _json(root / "meta/rll_episodes.json", f"source {task} sidecar")
    entries = sidecar.get("episodes")
    source = sidecar.get("source")
    if not isinstance(entries, list) or not isinstance(source, dict):
        raise Fail(f"source {task} sidecar needs source and episodes")
    tasks_path = source.get("tasks_json")
    if not isinstance(tasks_path, str):
        raise Fail(f"source {task} sidecar has no source.tasks_json")
    tasks_path = Path(tasks_path)
    source_folder = source.get("folder")
    if not isinstance(source_folder, str):
        raise Fail(f"source {task} sidecar has no source.folder")
    source_manifest = Path(source_folder) / "manifest.json"
    _stored_hash(source, "tasks_json_sha256", tasks_path, f"source {task} tasks.json")
    _stored_hash(source, "manifest_sha256", source_manifest, f"source {task} manifest.json")
    original = _json(source_manifest, f"source {task} manifest.json")
    original_entries = original.get("episodes")
    if (not isinstance(original_entries, list) or not original_entries
            or not all(isinstance(entry, dict) for entry in original_entries)):
        raise Fail(f"source {task} manifest.json needs a non-empty episodes list of objects")
    original_task = original.get("task")
    if original_task is not None and (not isinstance(original_task, str) or original_task != task):
        raise Fail(f"source {task} manifest.json has invalid task {original_task!r}")
    registry = _json(tasks_path, f"source {task} tasks.json")
    held_out = registry.get("held_out")
    registry_entries = registry.get("episodes")
    if (
        registry.get("task") != task
        or not isinstance(held_out, str)
        or not isinstance(registry_entries, list)
    ):
        raise Fail(f"{tasks_path} is not a {task} tasks.json with held_out text")
    sentences = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.get("episode_index") != index or entry.get("task") != task:
            raise Fail(f"source {task} sidecar episode {index} is malformed")
        sentence = entry.get("sentence")
        if not isinstance(sentence, str):
            raise Fail(f"source {task} sidecar episode {index} has no sentence")
        sentences.append(sentence)
    sidecar_by_file = {entry.get("file"): entry for entry in entries if isinstance(entry.get("file"), str)}
    original_by_file = {
        entry.get("file"): entry for entry in original_entries if isinstance(entry.get("file"), str)
    }
    if (len(sidecar_by_file) != len(entries) or len(original_by_file) != len(original_entries)
            or set(sidecar_by_file) != set(original_by_file)):
        raise Fail(f"source {task} manifest.json and sidecar list different or invalid episode files")
    for file, entry in sidecar_by_file.items():
        for field in ("seed", "source"):
            if entry.get(field) != original_by_file[file].get(field):
                raise Fail(f"source {task} episode {file} {field} differs from manifest.json")
    if len(registry_entries) != len(sentences):
        raise Fail(f"source {task} tasks.json and sidecar episode counts differ")
    for index, (entry, sentence) in enumerate(zip(registry_entries, sentences, strict=True)):
        if not isinstance(entry, dict) or entry.get("sentence") != sentence:
            raise Fail(f"source {task} tasks.json episode {index} sentence differs from its sidecar")
    data = _tables(
        _parquet_files(root, "data", f"source {task} data"),
        f"source {task} data parquet", ["episode_index", "task_index"],
    ).to_pandas()
    episodes = _tables(
        _parquet_files(root, "meta/episodes", f"source {task} episodes"),
        f"source {task} episodes parquet",
        ["episode_index", "dataset_from_index", "dataset_to_index", "tasks"],
    ).to_pandas()
    if len(data) != info["total_frames"] or len(episodes) != info["total_episodes"]:
        raise Fail(f"source {task} parquet counts disagree with info.json")
    if len(entries) != len(episodes):
        raise Fail(f"source {task} sidecar and episode parquet counts differ")
    return Source(run, root, info, held_out, sentences, len(data))


def _manifest(path: Path) -> dict:
    data = _json(path, "merge.json")
    if data.get("format_version") != 1 or data.get("repo_id") != REPO_IDS["merged"]:
        raise Fail(f"merge.json {path} has the wrong format_version or repo_id")
    if not isinstance(data.get("sources"), dict) or not isinstance(data.get("tasks"), dict):
        raise Fail(f"merge.json {path} needs sources and tasks objects")
    for task in ("lift", "place"):
        source = data["sources"].get(task)
        summary = data["tasks"].get(task)
        if not isinstance(source, dict) or not isinstance(source.get("folder"), str):
            raise Fail(f"merge.json source {task} is malformed")
        if source.get("repo_id") != REPO_IDS[task]:
            raise Fail(f"merge.json source {task} has the wrong repo_id")
        if not isinstance(summary, dict):
            raise Fail(f"merge.json task {task} is malformed")
        if not isinstance(summary.get("episodes"), list) or len(summary["episodes"]) != 2:
            raise Fail(f"merge.json task {task} has a malformed episode range")
        if type(summary.get("frames")) is not int or not isinstance(summary.get("sentences_used"), list):
            raise Fail(f"merge.json task {task} has malformed frames or sentences_used")
        if not isinstance(summary.get("held_out"), str):
            raise Fail(f"merge.json task {task} has no held_out sentence")
    if any(type(data.get(key)) is not int for key in ("total_episodes", "total_frames", "fps")):
        raise Fail("merge.json totals and fps must be integers")
    if not isinstance(data.get("features"), dict):
        raise Fail("merge.json features must be an object")
    return data


def _preflight_merged(root: Path):
    info = _info_file(root, "merged")
    stats = _json(root / "meta/stats.json", "merged stats.json")
    tasks = _tasks(root / "meta/tasks.parquet", "merged tasks.parquet")
    data = _tables(
        _parquet_files(root, "data", "merged data"),
        "merged data parquet", ["episode_index", "task_index"],
    ).to_pandas()
    episodes = _tables(
        _parquet_files(root, "meta/episodes", "merged episodes"),
        "merged episodes parquet", ["episode_index", "dataset_from_index", "dataset_to_index", "tasks"],
    ).to_pandas()
    return info, stats, tasks, data, episodes


def _numeric_table(root: Path, label: str) -> pa.Table:
    return _tables(
        _parquet_files(root, "data", label),
        f"{label} parquet",
        ["episode_index", *TRAINING_STATS],
    )


def _image_rows(root: Path, label: str):
    """Yield stored image records in dataset order without decoding or retaining the full image column."""
    row = 0
    for path in _parquet_files(root, "data", label):
        try:
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=64, columns=[IMAGE]):
                for value in batch.column(0):
                    yield row, value.as_py()
                    row += 1
        except Exception as error:
            raise Fail(f"cannot read {label} image row {row} from {path}: {type(error).__name__}: {error}") from error


def _stored_image(record: object, root: Path, label: str, row: int) -> bytes:
    if not isinstance(record, dict):
        raise Fail(f"{label} image row {row} is not a bytes/path record")
    stored = record.get("bytes")
    if isinstance(stored, bytes):
        return stored
    relative = record.get("path")
    if not isinstance(relative, str):
        raise Fail(f"{label} image row {row} has neither stored bytes nor a file path")
    path = Path(relative)
    if not path.is_absolute():
        path = root / path
    try:
        return path.read_bytes()
    except OSError as error:
        raise Fail(f"cannot read {label} image row {row} file {path}: {error}") from error


def _direct_data_problems(root: Path, sources: dict[str, Source], stats: dict) -> list[str]:
    """Compare all training-input rows and training stats without trusting merger metadata or LeRobot."""
    problems: list[str] = []
    merged = _numeric_table(root, "merged data")
    source_tables = {task: _numeric_table(source.root, f"source {task} data") for task, source in sources.items()}
    expected_rows = sum(table.num_rows for table in source_tables.values())
    if merged.num_rows != expected_rows:
        problems.append(f"merged data has {merged.num_rows} rows, source exports have {expected_rows}")
    row_offset = 0
    episode_offset = 0
    merged_images = iter(_image_rows(root, "merged data"))
    for task in ("lift", "place"):
        source = source_tables[task]
        source_episodes = np.asarray(source.column("episode_index").to_pylist())
        merged_slice = merged.slice(row_offset, source.num_rows)
        merged_episodes = np.asarray(merged_slice.column("episode_index").to_pylist())
        for episode in sorted(set(source_episodes.tolist())):
            source_count = int(np.count_nonzero(source_episodes == episode))
            merged_count = int(np.count_nonzero(merged_episodes == episode + episode_offset))
            if source_count != merged_count:
                problems.append(
                    f"{task} episode {episode} has {source_count} source frames and {merged_count} merged frames"
                )
        for feature in TRAINING_STATS:
            source_values = np.asarray(source.column(feature).to_pylist())
            merged_values = np.asarray(merged_slice.column(feature).to_pylist())
            if source_values.shape != merged_values.shape:
                problems.append(
                    f"{feature}: {task} source shape {source_values.shape} differs from merged {merged_values.shape}"
                )
                continue
            unequal = np.flatnonzero(np.any(source_values != merged_values, axis=1))
            if len(unequal):
                row = int(unequal[0])
                problems.append(
                    f"{feature}: {task} row {row} differs between source and merged data"
                )
        image_problem = False
        for source_row, source_image in _image_rows(sources[task].root, f"source {task} data"):
            try:
                merged_row, merged_image = next(merged_images)
            except StopIteration:
                problems.append(f"{IMAGE}: merged data ends before {task} row {source_row}")
                break
            if not image_problem and _stored_image(
                source_image, sources[task].root, f"source {task}", source_row
            ) != _stored_image(merged_image, root, "merged", merged_row):
                problems.append(f"{IMAGE}: {task} row {source_row} differs between source and merged data")
                image_problem = True
        row_offset += source.num_rows
        episode_offset += len(set(source_episodes.tolist()))

    for feature in TRAINING_STATS:
        values = np.asarray(merged.column(feature).to_pylist(), dtype=np.float64)
        stored = stats.get(feature)
        if not isinstance(stored, dict):
            problems.append(f"merged stats.json has no {feature} object")
            continue
        recomputed = {
            "min": values.min(axis=0),
            "max": values.max(axis=0),
            "mean": values.mean(axis=0),
            "std": values.std(axis=0),
            "count": np.asarray([len(values)]),
        }
        for name, expected in recomputed.items():
            try:
                actual = np.asarray(stored[name])
            except (KeyError, TypeError, ValueError):
                problems.append(f"{feature} {name} is missing or malformed in merged stats.json")
                continue
            equal = np.array_equal(actual, expected) if name == "count" else np.allclose(
                actual, expected, rtol=1e-12, atol=1e-12
            )
            if actual.shape != expected.shape or not equal:
                problems.append(f"{feature} {name} in merged stats.json differs from the merged data")
    return problems


def _loader(repo_id: str, root: Path):
    try:
        from lerobot.datasets import LeRobotDataset

        return LeRobotDataset(repo_id, root=root)
    except Exception as error:
        raise Fail(f"LeRobot could not open {root}: {type(error).__name__}: {error}") from error


def _sentences_by_episode(dataset) -> tuple[dict[int, str], dict[int, int]]:
    try:
        columns = dataset.hf_dataset.select_columns(["episode_index", "task_index"]).with_format("numpy")[:]
        task_names = {int(row.task_index): str(index) for index, row in dataset.meta.tasks.iterrows()}
        result: dict[int, str] = {}
        counts: dict[int, int] = {}
        for episode, task_index in zip(columns["episode_index"], columns["task_index"], strict=True):
            episode, sentence = int(episode), task_names[int(task_index)]
            if episode in result and result[episode] != sentence:
                raise Fail(f"episode {episode} uses more than one sentence")
            result[episode] = sentence
            counts[episode] = counts.get(episode, 0) + 1
        return result, counts
    except Fail:
        raise
    except Exception as error:
        raise Fail(f"cannot read episode sentences with LeRobot: {type(error).__name__}: {error}") from error


def _raw_record(dataset, index: int) -> dict[str, object]:
    try:
        table = dataset.hf_dataset.data
        record = {}
        for feature in SPOT_FEATURES:
            value = table.column(feature)[index].as_py()
            record[feature] = value["bytes"] if feature == IMAGE else np.asarray(value).tobytes()
        return record
    except Exception as error:
        raise Fail(f"cannot read raw spot-check frame {index}: {type(error).__name__}: {error}") from error


def _bounds(dataset, episode: int) -> tuple[int, int]:
    try:
        row = dataset.meta.episodes[episode]
        return int(row["dataset_from_index"]), int(row["dataset_to_index"])
    except Exception as error:
        raise Fail(f"cannot read bounds for episode {episode}: {type(error).__name__}: {error}") from error


def check(run: Path) -> int:
    run = Path(run)
    manifest = _manifest(run / "merge.json")
    root = run / "dataset"
    if not root.is_dir():
        raise Fail(f"{run} has no dataset/ folder")
    info, stats, tasks, data, episodes = _preflight_merged(root)
    sources = {
        task: _check_source(Path(manifest["sources"][task]["folder"]), task)
        for task in ("lift", "place")
    }
    direct_problems = _direct_data_problems(root, sources, stats)
    if any(len(source.sentences) != EXPECTED_EPISODES for source in sources.values()):
        direct_problems.insert(
            0,
            f"expected 100 episodes per source, got lift {len(sources['lift'].sentences)} and "
            f"place {len(sources['place'].sentences)}",
        )
        print(f"FAIL: {len(direct_problems)} problem(s)")
        for problem in direct_problems:
            print(f"  {problem}")
        return 1
    merged_ds = _loader(REPO_IDS["merged"], root)
    source_ds = {task: _loader(REPO_IDS[task], source.root) for task, source in sources.items()}
    merged_sentences, merged_counts = _sentences_by_episode(merged_ds)
    source_sentences = {}
    for task, dataset in source_ds.items():
        source_sentences[task], _ = _sentences_by_episode(dataset)

    problems: list[str] = list(direct_problems)
    expected_ranges = {"lift": [0, 99], "place": [100, 199]}
    if manifest["total_episodes"] != 200 or info["total_episodes"] != 200 or len(episodes) != 200:
        problems.append(
            f"episode count is merge.json {manifest['total_episodes']}, info.json {info['total_episodes']}, "
            f"episode parquet {len(episodes)}; expected 200"
        )
    if list(episodes["episode_index"]) != list(range(len(episodes))):
        problems.append("episode metadata is not ordered 0 through 199")
    if manifest["total_frames"] != len(data) or info["total_frames"] != len(data):
        problems.append("merged frame totals differ between merge.json, info.json, and data parquet")
    if manifest["fps"] != info["fps"]:
        problems.append("fps differs between merge.json and merged info.json")
    if manifest["features"] != _feature_shapes(info):
        problems.append("feature names or shapes differ between merge.json and merged info.json")
    if list(tasks.index) != list(merged_ds.meta.tasks.index):
        problems.append("merged tasks.parquet differs from the task table returned by LeRobot")

    table_rows = []
    for task in ("lift", "place"):
        offset = 0 if task == "lift" else EXPECTED_EPISODES
        source = sources[task]
        summary = manifest["tasks"][task]
        if summary["episodes"] != expected_ranges[task]:
            problems.append(f"{task} episode range is {summary['episodes']}, expected {expected_ranges[task]}")
        if _feature_shapes(source.info) != _feature_shapes(info):
            problems.append(f"{task} feature names or shapes differ from the merged dataset")
        if source.info["fps"] != info["fps"]:
            problems.append(f"{task} fps differs from the merged dataset")
        if summary["frames"] != source.frames:
            problems.append(f"{task} merge.json frames {summary['frames']} differ from source {source.frames}")
        actual_frames = sum(merged_counts.get(offset + index, 0) for index in range(len(source.sentences)))
        if actual_frames != source.frames:
            problems.append(f"{task} merged frame count {actual_frames} differs from source {source.frames}")
        used = sorted(set(source.sentences))
        if summary["sentences_used"] != used or summary["held_out"] != source.held_out:
            problems.append(f"{task} sentence summary in merge.json differs from its source files")
        if source.held_out in merged_sentences.values():
            problems.append(f"{task} held-out sentence is used by a merged episode")
        for index, sidecar_sentence in enumerate(source.sentences):
            from_source = source_sentences[task].get(index)
            from_merged = merged_sentences.get(offset + index)
            if from_source != sidecar_sentence:
                problems.append(f"{task} source episode {index} loader sentence differs from its sidecar")
            if from_merged != from_source:
                problems.append(
                    f"{task} merged episode {offset + index} sentence {from_merged!r} differs from "
                    f"source episode {index} {from_source!r}"
                )
        if len(source_ds[task].meta.episodes) != len(source.sentences):
            problems.append(f"{task} loader episode count differs from its sidecar")
        table_rows.append((task, expected_ranges[task], source.frames, len(used)))

    for task, merged_offset in (("lift", 0), ("place", 100)):
        dataset = source_ds[task]
        last_episode = len(sources[task].sentences) - 1
        for source_episode, merged_episode in ((0, merged_offset), (last_episode, merged_offset + last_episode)):
            source_lo, source_hi = _bounds(dataset, source_episode)
            merged_lo, merged_hi = _bounds(merged_ds, merged_episode)
            for source_frame, merged_frame in ((source_lo, merged_lo), (source_hi - 1, merged_hi - 1)):
                if _raw_record(dataset, source_frame) != _raw_record(merged_ds, merged_frame):
                    problems.append(
                        f"{task} episode {source_episode} spot-check state/action/image bytes differ at "
                        f"source frame {source_frame} and merged frame {merged_frame}"
                    )

    print("task   episodes   frames   sentences")
    for task, episode_range, frames, sentence_count in table_rows:
        print(f"{task:<6} {episode_range[0]}-{episode_range[1]:<7} {frames:<8} {sentence_count}")
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for problem in problems[:20]:
            print(f"  {problem}")
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
        return 1
    print(
        f"PASS: 200 episodes and {len(data)} frames; every training-input row, frames per episode, training stats, "
        "sentences, held-outs, features, order, and stored image bytes match"
    )
    return 0


def _parse(argv: list[str]):
    parser = argparse.ArgumentParser(prog="merge_exports.py", add_help=False)
    sub = parser.add_subparsers(dest="command", required=True)
    merge_parser = sub.add_parser("merge", add_help=False)
    merge_parser.add_argument("--lift", type=Path, required=True)
    merge_parser.add_argument("--place", type=Path, required=True)
    merge_parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    check_parser = sub.add_parser("check", add_help=False)
    check_parser.add_argument("merge_run", type=Path)
    try:
        return parser.parse_args(argv)
    except SystemExit as error:
        raise Fail(f"usage: {USAGE}") from error


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(f"FAIL: usage: {USAGE}")
        return 1
    try:
        args = _parse(argv)
        if args.command == "merge":
            return merge(args.lift, args.place, args.runs_dir)
        return check(args.merge_run)
    except Fail as error:
        print(f"FAIL: {error}")
        return 1
    except Exception as error:  # noqa: BLE001 - a check that cannot finish has not passed
        print(f"FAIL: the command could not finish: {type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
