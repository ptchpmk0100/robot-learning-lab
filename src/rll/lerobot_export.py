"""Export a teleop-il dataset as a LeRobot v3.0 dataset (N1).

  python -m rll.lerobot_export export DATASET TASKS_JSON [--runs-dir runs]

`export` reads a dataset folder and the K1 `tasks.json` that labelled it (both only read) and writes a NEW folder
`<stamp>-lerobot-export` under runs/: `dataset/` (the LeRobot root, with `meta/rll_episodes.json` beside LeRobot's files:
per episode its seed, source, success, source file and SHA-256, task and sentence) and `run.json`. It writes nothing, and
exits 1, unless `tasks.json` passes the K1 `check` against this very dataset (so a changed source, a wrong sentence or a
sidecar that labels another folder is refused) and every episode's recorded success flag is true. The round trip through
LeRobot's loader is a separate command in its own environment: tools/lerobot_check/check_roundtrip.py.

The layout is what LeRobot 0.7.0's own writer produces for a state-only dataset (tests/test_lerobot_env.py pins it):

  meta/info.json                         format version, fps, features, totals
  meta/stats.json                        aggregate stats per feature
  meta/tasks.parquet                     task sentence -> task_index (pandas index `task`)
  meta/episodes/chunk-000/file-000.parquet   one row per episode: frame range, task, and its stats
  data/chunk-000/file-000.parquet        one row per frame

Features: `observation.state` is the six joints (qpos[:, :6]: shoulder_pan ... gripper), `action` the recorded joint targets,
`observation.environment_state` the cube pose (x, y, z, quaternion w x y z). Not exported: velocities, the tracking and assist
flags, and the initial simulator state, so an export cannot be replayed. This module does not import LeRobot (it needs
numpy<2.3, see tools/lerobot_check); LeRobot's loader is the judge of what is written here.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from teleop_il.dataset import MANIFEST, read_dataset

from rll import task_sentences
from rll.run_folder import new_run_folder

CODEBASE_VERSION = "v3.0"
FPS = 20
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CUBE_NAMES = ["x", "y", "z", "qw", "qx", "qy", "qz"]
STATE, ENV_STATE, ACTION = "observation.state", "observation.environment_state", "action"
SCALARS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
STAT_FEATURES = (STATE, ENV_STATE, ACTION, *SCALARS)
_QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
_STAT_KEYS = ("min", "max", "mean", "std", "count", *_QUANTILES)
DATA_FILE = "data/chunk-000/file-000.parquet"
EPISODES_FILE = "meta/episodes/chunk-000/file-000.parquet"
TASKS_FILE = "meta/tasks.parquet"
INFO_FILE = "meta/info.json"
STATS_FILE = "meta/stats.json"
_DTYPE = {STATE: "float32", ENV_STATE: "float32", ACTION: "float32", "timestamp": "float32", "frame_index": "int64",
          "episode_index": "int64", "index": "int64", "task_index": "int64"}
_WIDTH = {STATE: 6, ENV_STATE: 7, ACTION: 6}
IMAGES = "observation.images.policy"


def _image_features(images) -> dict[str, list[np.ndarray]]:
    if images is None:
        return {}
    if not isinstance(images, dict):
        return {IMAGES: images}
    return {(name if name.startswith("observation.images.") else f"observation.images.{name}"): value
            for name, value in images.items()}


def _validate_images(folder: Path, dataset: Path, entries, episodes) -> list[np.ndarray]:
    try:
        manifest_path = folder / "images_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, dict):
            raise TypeError("images manifest must be an object")
        if manifest.get("camera") != "policy":
            raise ValueError("camera must be 'policy'")
        if manifest.get("source_manifest_sha256") != _sha256(dataset / MANIFEST):
            raise ValueError("source_manifest_sha256 does not match the dataset manifest")
        out = []
        for i, (entry, episode) in enumerate(zip(entries, episodes, strict=True)):
            path = folder / f"images_episode_{i:05d}.npz"
            with np.load(path, allow_pickle=False) as archive:
                images = np.asarray(archive["images"])
            if images.shape != (episode.steps, 96, 128, 3) or images.dtype != np.uint8:
                raise ValueError(f"{path} must contain {episode.steps} images shaped (96, 128, 3) uint8")
            out.append(images)
        return out
    except Exception as err:
        raise ValueError(f"invalid images input: {err}") from err


def _sort_renderer(episodes):
    """A function of the episode index that renders both sorting cameras from its stored pre-action states."""
    from rll.sort_scene import CAMERAS, SortEnv

    env = SortEnv()

    def render(i: int) -> dict[str, np.ndarray]:
        frames = {camera: [] for camera in CAMERAS}
        for qpos, qvel in zip(episodes[i].qpos, episodes[i].qvel, strict=True):
            env.data.qpos[:] = qpos
            env.data.qvel[:] = qvel
            for camera in CAMERAS:
                frames[camera].append(env.render(camera))
        return {camera: np.asarray(frames[camera], dtype=np.uint8) for camera in CAMERAS}

    return render


def task_indices(sentences: list[str]) -> dict[str, int]:
    """Sentence -> task_index, numbered in order of first appearance."""
    out: dict[str, int] = {}
    for s in sentences:
        out.setdefault(s, len(out))
    return out


def _check_pairing(episodes, sentences) -> None:
    if len(episodes) != len(sentences):
        raise ValueError(f"{len(episodes)} episodes but {len(sentences)} sentences")
    if not episodes:
        raise ValueError("no episodes to export")


def episode_arrays(e, episode_index: int, start: int, task_index: int) -> dict[str, np.ndarray]:
    """The stored columns of one episode: float32 features and int64 indices, `start` being its first row in the dataset."""
    n = e.steps
    return {
        STATE: np.asarray(e.qpos)[:, :6].astype(np.float32),
        ENV_STATE: np.asarray(e.cube_pose).astype(np.float32),
        ACTION: np.asarray(e.joint_targets).astype(np.float32),
        "timestamp": np.asarray(e.time).astype(np.float32),
        "frame_index": np.arange(n, dtype=np.int64),
        "episode_index": np.full(n, episode_index, dtype=np.int64),
        "index": np.arange(start, start + n, dtype=np.int64),
        "task_index": np.full(n, task_index, dtype=np.int64),
    }


def _all_arrays(episodes, sentences) -> list[dict[str, np.ndarray]]:
    _check_pairing(episodes, sentences)
    tasks, out, start = task_indices(sentences), [], 0
    for i, (e, s) in enumerate(zip(episodes, sentences, strict=True)):
        out.append(episode_arrays(e, i, start, tasks[s]))
        start += e.steps
    return out


def _hf_features(images=None) -> dict:
    feats = {}
    for name in STAT_FEATURES:
        value = {"dtype": _DTYPE[name], "_type": "Value"}
        feats[name] = {"feature": value, "length": _WIDTH[name], "_type": "List"} if name in _WIDTH else value
    for name in _image_features(images):
        feats[name] = {"_type": "Image"}
    return feats


def frame_table(episodes, sentences, images=None) -> pa.Table:
    """One row per frame, all episodes in order. Carries the `huggingface` schema metadata LeRobot's loader reads."""
    return _table(_all_arrays(episodes, sentences), _image_features(images))


def _table(parts, images) -> pa.Table:
    """The frame table of `parts` (per-episode arrays); `images` maps a feature name to one array per part."""
    columns, fields = [], []
    for name in STAT_FEATURES:
        data = np.concatenate([p[name] for p in parts])
        if name in _WIDTH:
            typ = pa.list_(pa.float32(), _WIDTH[name])
            col = pa.FixedSizeListArray.from_arrays(pa.array(data.reshape(-1), type=pa.float32()), _WIDTH[name])
        else:
            typ = pa.float32() if name == "timestamp" else pa.int64()
            col = pa.array(data, type=typ)
        columns.append(col)
        fields.append(pa.field(name, typ))
    for name, camera_images in _image_features(images).items():
        encoded = []
        for episode_images in camera_images:
            for frame in episode_images:
                buf = io.BytesIO()
                Image.fromarray(frame).save(buf, format="PNG")
                encoded.append({"bytes": buf.getvalue(), "path": None})
        image_type = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
        columns.append(pa.array(encoded, type=image_type))
        fields.append(pa.field(name, image_type))
    schema = pa.schema(fields, metadata={"huggingface": json.dumps({"info": {"features": _hf_features(images)}})})
    return pa.Table.from_arrays(columns, schema=schema)


def tasks_table(sentences: list[str]) -> pa.Table:
    index = task_indices(sentences)
    frame = pd.DataFrame({"task_index": list(index.values())}, index=pd.Index(list(index), name="task"))
    return pa.Table.from_pandas(frame, preserve_index=True)


def episode_stats(arrays: dict[str, np.ndarray], image_array: np.ndarray | None = None,
                  image_name: str = IMAGES) -> dict[str, dict[str, np.ndarray]]:
    """LeRobot's per-episode stats: min, max, mean, population std, count and exact quantiles, per feature.

    Scalar features keep a length-1 axis, as in LeRobot."""
    out = {}
    for name in STAT_FEATURES:
        x = arrays[name].astype(np.float64)
        x = x[:, None] if x.ndim == 1 else x
        stats = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)])}
        for key, q in _QUANTILES.items():
            stats[key] = np.quantile(x, q, axis=0)
        out[name] = stats
    if image_array is not None:
        x = image_array.astype(np.float64) / 255.0
        x = np.moveaxis(x, -1, 1)
        x = x.transpose(0, 1, 2, 3)
        reduced = x.transpose(1, 0, 2, 3).reshape(3, -1)
        stats = {"min": reduced.min(1).reshape(3, 1, 1), "max": reduced.max(1).reshape(3, 1, 1),
                 "mean": reduced.mean(1).reshape(3, 1, 1), "std": reduced.std(1).reshape(3, 1, 1),
                 "count": np.array([len(image_array)])}
        for key, q in _QUANTILES.items():
            stats[key] = np.quantile(reduced, q, axis=1).reshape(3, 1, 1)
        out[image_name] = stats
    return out


def aggregate_stats(per_episode: list[dict[str, dict[str, np.ndarray]]]) -> dict[str, dict[str, np.ndarray]]:
    """LeRobot's aggregation: count-weighted mean, pooled variance, min of mins, max of maxes. Its aggregate quantiles are an
    envelope of the per-episode ones (the minimum for q <= 50, the maximum above), not global quantiles."""
    out = {}
    for name in STAT_FEATURES:
        rows = [s[name] for s in per_episode]
        means = np.stack([r["mean"] for r in rows])
        counts = np.stack([r["count"] for r in rows])
        total = counts.sum(axis=0)
        weight = counts.reshape(len(rows), *([1] * (means.ndim - 1)))
        mean = (means * weight).sum(axis=0) / total
        variance = ((np.stack([r["std"] ** 2 for r in rows]) + (means - mean) ** 2) * weight).sum(axis=0) / total
        agg = {"min": np.min([r["min"] for r in rows], axis=0), "max": np.max([r["max"] for r in rows], axis=0),
               "mean": mean, "std": np.sqrt(variance), "count": total}
        for key in _QUANTILES:
            values = np.stack([r[key] for r in rows])
            agg[key] = values.min(axis=0) if int(key[1:]) <= 50 else values.max(axis=0)
        out[name] = agg
    return out


def _stat_columns(stats: dict[str, dict[str, np.ndarray]]) -> dict[str, list]:
    return {f"stats/{name}/{key}": stats[name][key].tolist() for name in stats for key in _STAT_KEYS}


def _image_stats(arrays, images) -> dict:
    """Stats of one episode's images; `images` maps a feature name to that episode's frames."""
    return {name: episode_stats(arrays, frames, name)[name] for name, frames in images.items()}


def episodes_table(episodes, sentences, images=None, image_stats=None) -> pa.Table:
    parts = _all_arrays(episodes, sentences)
    rows = []
    for i, (e, s, arrays) in enumerate(zip(episodes, sentences, parts, strict=True)):
        start = int(arrays["index"][0])
        stats = episode_stats(arrays)
        stats.update(image_stats[i] if image_stats is not None
                     else _image_stats(arrays, {name: frames[i] for name, frames in _image_features(images).items()}))
        rows.append({"episode_index": i, "tasks": [s], "length": e.steps, "data/chunk_index": 0, "data/file_index": 0,
                     "dataset_from_index": start, "dataset_to_index": start + e.steps,
                     **_stat_columns(stats), "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0})
    return pa.Table.from_pylist(rows)


def info_json(episodes, sentences, images=None) -> dict:
    _check_pairing(episodes, sentences)
    features = {STATE: {"dtype": "float32", "shape": [6], "names": JOINT_NAMES},
                ENV_STATE: {"dtype": "float32", "shape": [7], "names": CUBE_NAMES},
                ACTION: {"dtype": "float32", "shape": [6], "names": JOINT_NAMES}}
    for name in SCALARS:
        features[name] = {"dtype": _DTYPE[name], "shape": [1], "names": None}
    for name, camera_images in _image_features(images).items():
        shape = list(np.asarray(camera_images[0]).shape[1:])
        features[name] = {"dtype": "image", "shape": shape, "names": ["height", "width", "channels"]}
    return {"codebase_version": CODEBASE_VERSION, "fps": FPS, "features": features, "total_episodes": len(episodes),
            "total_frames": sum(e.steps for e in episodes), "total_tasks": len(task_indices(sentences)),
            "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 200,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": None,
            "robot_type": "so101_sim", "splits": {"train": f"0:{len(episodes)}"}}


def write_dataset(root, episodes, sentences, images=None, render=None) -> Path:
    """Write the LeRobot dataset into `root`, which must not exist (a stage never writes twice).

    Give `images` (all episodes at once) or `render` (episode index -> {camera: frames}), which holds only one episode's
    pixels in memory and writes one parquet row group per episode."""
    root = Path(root)
    parts = _all_arrays(episodes, sentences)
    root.mkdir(parents=True, exist_ok=False)
    for rel in (DATA_FILE, EPISODES_FILE, TASKS_FILE, INFO_FILE, STATS_FILE):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
    image_stats = None
    if render is None:
        pq.write_table(frame_table(episodes, sentences, images), root / DATA_FILE)
        sample = images
    else:
        image_stats, writer, sample = [], None, None
        for i, arrays in enumerate(parts):
            frames = _image_features(render(i))
            table = _table([arrays], {name: [value] for name, value in frames.items()})
            if writer is None:
                writer = pq.ParquetWriter(root / DATA_FILE, table.schema)
                sample = {name: [value[:1].copy()] for name, value in frames.items()}      # only its shape is used
            writer.write_table(table)
            image_stats.append(_image_stats(arrays, frames))
        writer.close()
    pq.write_table(episodes_table(episodes, sentences, images, image_stats), root / EPISODES_FILE)
    pq.write_table(tasks_table(sentences), root / TASKS_FILE)
    (root / INFO_FILE).write_text(json.dumps(info_json(episodes, sentences, sample), indent=4) + "\n")
    stats = aggregate_stats([episode_stats(a) for a in parts])
    (root / STATS_FILE).write_text(json.dumps({n: {k: v.tolist() for k, v in s.items()} for n, s in stats.items()}, indent=4) + "\n")
    return root


SIDECAR_FILE = "meta/rll_episodes.json"
SIDECAR_VERSION = 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fail(message: str) -> int:
    print(f"FAIL: {message}")
    return 1


def export(dataset: Path, tasks_json: Path, runs_dir: Path, argv: list[str], images_dir: Path | None = None) -> int:
    started, dataset, tasks_json = time.time(), Path(dataset), Path(tasks_json)
    if not tasks_json.is_file():
        return _fail(f"cannot read {tasks_json}")
    if task_sentences.check(tasks_json) != 0:                    # prints its own FAIL lines
        return 1
    labels = json.loads(tasks_json.read_text())                  # the check passed, so this is the K1 format
    if Path(labels["source"]["folder"]).resolve() != dataset.resolve():
        return _fail(f"{tasks_json} labelled {labels['source']['folder']}, not {dataset}")
    source = read_dataset(dataset)
    entries = source.manifest["episodes"]
    images, render = None, None
    if labels["task"] == "sort":
        if images_dir is not None:
            return _fail("sorting images are rendered from stored states; do not pass --images")
        render = _sort_renderer(source.episodes)
    elif images_dir is not None:
        try:
            images = _validate_images(Path(images_dir), dataset, entries, source.episodes)
        except ValueError as err:
            return _fail(str(err))
    unsuccessful = [m["file"] for m in entries if not m["success"]]
    if unsuccessful:
        return _fail(f"{len(unsuccessful)} episode(s) did not succeed ({', '.join(unsuccessful[:5])}); the export carries successes only")
    sentence = {e["file"]: e["sentence"] for e in labels["episodes"]}
    sentences = [sentence[m["file"]] for m in entries]
    folder = new_run_folder(Path(runs_dir), "lerobot-export")
    root = write_dataset(folder / "dataset", source.episodes, sentences, images, render=render)
    sidecar = {"format_version": SIDECAR_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "lerobot_codebase_version": CODEBASE_VERSION,
               "source": {"folder": str(dataset.resolve()), "manifest_sha256": _sha256(dataset / MANIFEST),
                          "tasks_json": str(tasks_json.resolve()), "tasks_json_sha256": _sha256(tasks_json)},
               "episodes": [{"episode_index": i, "file": m["file"], "sha256": m["sha256"], "seed": m["seed"],
                             "source": m["source"], "success": bool(m["success"]), "task": labels["task"],
                             "sentence": sentences[i]} for i, m in enumerate(entries)]}
    if labels["task"] == "sort":
        sidecar["images"] = {"rendered_from_states": True, "cameras": ["front", "wrist"]}
    elif images_dir is not None:
        sidecar["images"] = {"folder": str(Path(images_dir).resolve())}
    (root / SIDECAR_FILE).write_text(json.dumps(sidecar, indent=1) + "\n")
    (folder / "run.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.lerobot_export", *argv],
         "dataset": str(dataset.resolve()), "tasks_json": str(tasks_json.resolve()), "n_episodes": len(entries),
         "n_frames": sum(m["steps"] for m in entries), "seconds": time.time() - started, "passed": True}, indent=2) + "\n")
    print(f"written to {folder}\nround trip: env -u PYTHONPATH uv run --project tools/lerobot_check python "
          f"tools/lerobot_check/check_roundtrip.py {folder}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="rll.lerobot_export", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="write a LeRobot dataset into a new run folder")
    exp.add_argument("dataset", type=Path)
    exp.add_argument("tasks_json", type=Path)
    exp.add_argument("--runs-dir", type=Path, default=Path("runs"), help="parent of the new run folder (default: runs)")
    exp.add_argument("--images", type=Path, help="directory of pre-rendered policy camera images")
    args = parser.parse_args(argv)
    return export(args.dataset, args.tasks_json, args.runs_dir, argv, args.images)


if __name__ == "__main__":
    raise SystemExit(main())
