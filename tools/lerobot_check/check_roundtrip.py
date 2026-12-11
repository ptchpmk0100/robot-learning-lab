"""N1: round-trip check of a LeRobot export, run in its own environment (LeRobot 0.7.0 needs numpy<2.3).

  env -u PYTHONPATH uv run --project tools/lerobot_check python tools/lerobot_check/check_roundtrip.py EXPORT_FOLDER

EXPORT_FOLDER is the `<stamp>-lerobot-export` run folder written by `python -m rll.lerobot_export export` (or its `dataset/`).
The check opens the export with LeRobot's own loader (offline) and compares what the loader returns with the SOURCE dataset's
`.npz` files, read here with numpy only: no teleop_il or rll import, so it shares no code with the exporter. Exit 0 only if:

  (a) LeRobot's `LeRobotDataset` opens the folder offline;
  (b) the episode count and order equal the source's (sidecar, loader and source manifest agree);
  (c) every episode has the source's number of frames, and `frame_index`, `episode_index`, `index` are the expected counters;
  (d) `observation.state` (qpos[:, :6]), `action` (joint_targets) and `observation.environment_state` (cube_pose) equal the
      source within 1e-6 per value (they are stored as float32; the bound is absolute, so a value above about 16, where a
      float32 step is 1.9e-6, would fail on rounding alone: the joints here stay under 2 and the cube pose under 1);
  (e) each timestamp equals the source time within one float32 step;
  (f) each episode's task sentence, as the loader returns it, equals its entry in `tasks.json`;
  (g) the sidecar's seed, source, success, task, file and SHA-256 equal the source manifest and the source file itself, and the
      source, its manifest and `tasks.json` have not changed since the export;
  stats: each episode's stored stats equal a numpy recomputation from the source (quantiles too), min, max, mean, std and
      count equal LeRobot's own `compute_episode_stats` on the loaded arrays, and `stats.json` equals LeRobot's
      `aggregate_stats` of the stored per-episode stats.

Any problem prints FAIL and exits 1 (a malformed file as well: never a traceback). A usage error exits 2.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")       # the export is local; never ask the Hub
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/rll-hf-datasets-cache")

import numpy as np

TOLERANCE = 1e-6
SHOWN = 10
FEATURES = {"observation.state": "state", "action": "action", "observation.environment_state": "environment state"}
SORT_IMAGES = ("observation.images.front", "observation.images.wrist")
STAT_FEATURES = (*FEATURES, "timestamp", "frame_index", "episode_index", "index", "task_index")
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
ENTRY_KEYS = ("episode_index", "file", "sha256", "seed", "source", "success", "task", "sentence")


class Fail(Exception):
    """A problem that ends the check at once (nothing more can be compared)."""


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path, what: str):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as err:
        raise Fail(f"cannot read {what} {path}: {err}") from err


def load_sidecar(root: Path) -> dict:
    side = read_json(root / "meta/rll_episodes.json", "the sidecar")
    if not isinstance(side, dict) or not isinstance(side.get("source"), dict) or not isinstance(side.get("episodes"), list):
        raise Fail("meta/rll_episodes.json is not a sidecar (needs a `source` object and an `episodes` list)")
    for key in ("folder", "manifest_sha256", "tasks_json", "tasks_json_sha256"):
        if not isinstance(side["source"].get(key), str):
            raise Fail(f"meta/rll_episodes.json: source.{key} is missing or not a string")
    for i, entry in enumerate(side["episodes"]):
        if not isinstance(entry, dict) or any(k not in entry for k in ENTRY_KEYS):
            raise Fail(f"meta/rll_episodes.json: episode entry {i} is not an object with {', '.join(ENTRY_KEYS)}")
    return side


def load_source(side: dict, problems: list[str]) -> tuple[list[dict], list[dict]]:
    """(manifest entries, source arrays per entry); records every way the source differs from what the sidecar says."""
    folder = Path(side["source"]["folder"])
    manifest = read_json(folder / "manifest.json", "the source manifest")
    entries = manifest.get("episodes") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not all(isinstance(e, dict) and "file" in e for e in entries):
        raise Fail(f"{folder / 'manifest.json'} has no episodes list")
    if sha256(folder / "manifest.json") != side["source"]["manifest_sha256"]:
        problems.append("the source manifest changed since the export (SHA-256 differs)")
    arrays = []
    for e in entries:
        path = folder / e["file"]
        if not path.is_file():
            raise Fail(f"source episode {path} is missing")
        if sha256(path) != e.get("sha256"):
            problems.append(f"{e['file']}: the source file changed since the export (SHA-256 differs from the manifest)")
        with np.load(path, allow_pickle=False) as z:
            arrays.append({"state": z["qpos"][:, :6].astype(np.float64), "action": z["joint_targets"].astype(np.float64),
                           "environment state": z["cube_pose"].astype(np.float64), "time": z["time"].astype(np.float64),
                           "seed": int(z["seed"]), "source": str(z["source"]), "success": bool(z["success"])})
    return entries, arrays


def load_source_images(side: dict, entries: list[dict], arrays: list[dict], problems: list[str]) -> list[np.ndarray]:
    image_folder = Path(side["source"]["folder"]).parent / "images"
    # Export sidecar does not contain the source image directory; store it with the export metadata.
    configured = side.get("images", {}).get("folder") if isinstance(side.get("images"), dict) else None
    if configured:
        image_folder = Path(configured)
    manifest = read_json(image_folder / "images_manifest.json", "the source images manifest")
    if not isinstance(manifest, dict) or manifest.get("camera") != "policy":
        raise Fail("the source images manifest is malformed or camera is not policy")
    if manifest.get("source_manifest_sha256") != side["source"]["manifest_sha256"]:
        raise Fail("the source images manifest does not match the source manifest SHA-256")
    out = []
    for i, (entry, arr) in enumerate(zip(entries, arrays, strict=True)):
        path = image_folder / f"images_episode_{i:05d}.npz"
        try:
            with np.load(path, allow_pickle=False) as archive:
                images = np.asarray(archive["images"])
        except Exception as err:
            raise Fail(f"cannot read source images {path}: {type(err).__name__}: {err}") from err
        if images.dtype != np.uint8 or images.shape != (len(arr["time"]), 96, 128, 3):
            raise Fail(f"source images for episode {i} have malformed shape or dtype")
        out.append(images)
    return out


def check_sidecar(side: dict, entries: list[dict], arrays: list[dict], task: str, sentences: dict, problems: list[str]) -> None:
    if len(side["episodes"]) != len(entries):
        problems.append(f"the sidecar lists {len(side['episodes'])} episodes, the source has {len(entries)}")
    for i, (entry, src, arr) in enumerate(zip(side["episodes"], entries, arrays, strict=False)):
        if entry["file"] != src["file"]:
            problems.append(f"episode {i}: the sidecar has {entry['file']}, the source manifest has {src['file']} there")
            continue
        if entry["episode_index"] != i:
            problems.append(f"episode {i}: the sidecar numbers it {entry['episode_index']}")
        if entry["sha256"] != src.get("sha256"):
            problems.append(f"episode {i}: sha256 {entry['sha256']!r} in the sidecar, {src.get('sha256')!r} in the source manifest")
        for key in ("seed", "source", "success"):
            for name, truth in (("source manifest", src.get(key)), ("source file", arr[key])):
                if entry[key] != truth:
                    problems.append(f"episode {i}: {key} {entry[key]!r} in the sidecar, {truth!r} in the {name}")
        if entry["task"] != task:
            problems.append(f"episode {i}: task {entry['task']!r} in the sidecar, {task!r} in tasks.json")
        if entry["sentence"] != sentences.get(src["file"]):
            problems.append(f"episode {i}: sentence {entry['sentence']!r} in the sidecar, {sentences.get(src['file'])!r} in tasks.json")
        if not arr["success"]:
            problems.append(f"episode {i}: the source episode did not succeed")


def load_labels(side: dict, problems: list[str]) -> tuple[str, dict]:
    """(the task name, file -> sentence) of the K1 tasks.json the export was made from."""
    path = Path(side["source"]["tasks_json"])
    data = read_json(path, "tasks.json")
    if not isinstance(data, dict) or not isinstance(data.get("task"), str) or not isinstance(data.get("episodes"), list) or not all(
            isinstance(e, dict) and "file" in e and "sentence" in e for e in data["episodes"]):
        raise Fail(f"{path} is not a tasks.json")
    if sha256(path) != side["source"]["tasks_json_sha256"]:
        problems.append("tasks.json changed since the export (SHA-256 differs)")
    return data["task"], {e["file"]: e["sentence"] for e in data["episodes"]}


def expected_stats(a: dict) -> dict:
    """Independent numpy recomputation of the per-episode stats of the stored (float32) columns."""
    out = {}
    for name, x in a.items():
        x = x.astype(np.float64)
        x = x[:, None] if x.ndim == 1 else x
        stats = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)])}
        stats.update({key: np.quantile(x, q, axis=0) for key, q in QUANTILES.items()})
        out[name] = stats
    return out


def close(got, want) -> bool:
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    return got.shape == want.shape and bool(np.all(np.abs(got - want) <= TOLERANCE + TOLERANCE * np.abs(want)))


def read_episode_stats(root: Path) -> dict:
    import pyarrow.parquet as pq
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not files:
        raise Fail("no meta/episodes/*.parquet")
    rows = {}
    for f in files:
        for row in pq.read_table(f).to_pylist():
            rows[row["episode_index"]] = row
    return rows


def run(folder: Path) -> int:
    root = folder / "dataset" if (folder / "dataset").is_dir() else folder
    if not (root / "meta").is_dir():
        raise Fail(f"{folder} is not a folder holding a LeRobot dataset (no meta/)")
    for rel in ("meta/info.json", "meta/stats.json", "meta/tasks.parquet"):
        if not (root / rel).is_file():
            raise Fail(f"{rel} is missing from {root}")
    for rel in ("data", "meta/episodes"):
        if not list((root / rel).rglob("*.parquet")):
            raise Fail(f"no parquet file under {rel}/ in {root}")
    problems: list[str] = []
    side = load_sidecar(root)
    entries, arrays = load_source(side, problems)
    task, sentences = load_labels(side, problems)
    check_sidecar(side, entries, arrays, task, sentences, problems)
    info = read_json(root / "meta/info.json", "info.json")
    info_features = info.get("features", {}) if isinstance(info, dict) else {}
    image_features = [name for name, value in info_features.items()
                      if isinstance(value, dict) and value.get("dtype") == "image"]
    rendered = isinstance(side.get("images"), dict) and side["images"].get("rendered_from_states") is True
    if rendered and set(image_features) != set(SORT_IMAGES):
        problems.append(f"rendered sorting images are {sorted(image_features)}, expected {sorted(SORT_IMAGES)}")
    if rendered and side["images"].get("cameras") != ["front", "wrist"]:
        problems.append(f"rendered sorting sidecar cameras are {side['images'].get('cameras')!r}, expected front and wrist")
    source_images = load_source_images(side, entries, arrays, problems) if image_features and not rendered else None

    from lerobot.datasets import LeRobotDataset  # (a)
    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
    try:
        ds = LeRobotDataset("local/rll-export", root=root)
        # Numbers only: a full slice with the image columns decodes every picture at once (about 40 GB at 300 demos).
        table = ds.hf_dataset.remove_columns(image_features).with_format("numpy")[:]
        frames = ds.hf_dataset.with_format("numpy")                  # images are read one episode at a time
        tasks = ds.meta.tasks
        episodes = [ds.meta.episodes[i] for i in range(len(ds.meta.episodes))]
    except Exception as err:
        raise Fail(f"LeRobot could not open {root}: {type(err).__name__}: {err}") from err

    n_src = len(entries)                                                                # (b)
    if ds.meta.total_episodes != n_src or len(episodes) != n_src:
        problems.append(f"the export has {len(episodes)} episodes (info.json says {ds.meta.total_episodes}), the source has {n_src}")
    n_frames = sum(len(a["time"]) for a in arrays)
    if len(table["index"]) != n_frames:
        problems.append(f"the data file has {len(table['index'])} frames, the source has {n_frames}")
    if ds.num_frames != len(table["index"]):
        problems.append(f"info.json says {ds.num_frames} frames, the data file has {len(table['index'])}")
    if ds.fps != 20:
        problems.append(f"fps is {ds.fps}, expected 20")

    worst = dict.fromkeys(FEATURES.values(), 0.0)
    stored = read_episode_stats(root)
    per_episode_stats = []
    for i, (src, arr) in enumerate(zip(entries, arrays, strict=False)):
        if i >= len(episodes):
            break
        ep = episodes[i]
        lo, hi, n = int(ep["dataset_from_index"]), int(ep["dataset_to_index"]), len(arr["time"])
        if hi - lo != n or int(ep["length"]) != n:                                      # (c)
            problems.append(f"episode {i}: {hi - lo} frames in the export (length {ep['length']}), {n} frames in the source")
            continue
        sl = slice(lo, hi)
        for image_feature in image_features:
            try:
                got_images = frames[sl][image_feature]
                src_images = source_images[i] if source_images is not None else None
                if len(got_images) != n:
                    problems.append(f"episode {i}: {image_feature} frame count differs")
                else:
                    decoded = np.asarray(got_images)
                    expected_shape = src_images.shape if src_images is not None else (n, 240, 320, 3)
                    if decoded.dtype != np.uint8 or decoded.shape != expected_shape:
                        problems.append(f"episode {i}: {image_feature} dtype {decoded.dtype} shape {decoded.shape}, "
                                        f"expected uint8 {expected_shape}")
                    elif src_images is not None and not np.array_equal(decoded, src_images):
                        bad = np.argwhere((decoded != src_images).reshape(n, -1).any(axis=1))[0]
                        problems.append(f"episode {i}: {image_feature} differs from source at frame {int(bad[0])}")
                    else:
                        for k in sorted({0, n // 2, n - 1}):
                            item = ds[lo + k][image_feature].numpy().transpose(1, 2, 0)
                            if not np.array_equal(np.rint(item * 255).astype(np.uint8), decoded[k]):
                                problems.append(f"episode {i}: loader {image_feature} at frame {k} differs from parquet")
            except Exception as err:
                raise Fail(f"episode {i}: cannot decode {image_feature}: {type(err).__name__}: {err}") from err
        for name, label in FEATURES.items():                                            # (d)
            got = np.asarray(table[name][sl], dtype=np.float64)
            if got.shape != arr[label].shape:
                problems.append(f"episode {i}: {name} has shape {got.shape}, the source {arr[label].shape}")
                continue
            diff = np.abs(got - arr[label])
            worst[label] = max(worst[label], float(diff.max()))
            if diff.max() > TOLERANCE:
                frame = int(np.argwhere(diff > TOLERANCE)[0][0])
                problems.append(f"episode {i}: {name} differs from the source by up to {diff.max():.1e} (first at frame {frame})")
        ts = np.asarray(table["timestamp"][sl], dtype=np.float64)                       # (e)
        step = np.spacing(arr["time"].astype(np.float32)).astype(np.float64)
        if np.any(np.abs(ts - arr["time"]) > step):
            problems.append(f"episode {i}: timestamp differs from the source time by up to {np.abs(ts - arr['time']).max():.1e}")
        counters = {"frame_index": np.arange(n), "episode_index": np.full(n, i), "index": np.arange(lo, hi)}
        for name, want in counters.items():
            if not np.array_equal(np.asarray(table[name][sl]), want):
                problems.append(f"episode {i}: {name} is not the expected counter")
        want_sentence = sentences.get(src["file"])                                      # (f)
        got = {tasks.index[int(t)] for t in np.asarray(table["task_index"][sl])}
        if got != {want_sentence}:
            problems.append(f"episode {i}: the tasks table gives {sorted(got)} for its frames, tasks.json says {want_sentence!r}")
        if list(ep["tasks"]) != [want_sentence]:
            problems.append(f"episode {i}: the episodes table says {list(ep['tasks'])}, tasks.json says {want_sentence!r}")
        if ds[lo]["task"] != want_sentence:
            problems.append(f"episode {i}: the loader returns {ds[lo]['task']!r} for its first frame, tasks.json says {want_sentence!r}")
        if want_sentence in tasks.index:                                                # stats
            columns = {"observation.state": arr["state"].astype(np.float32), "action": arr["action"].astype(np.float32),
                       "observation.environment_state": arr["environment state"].astype(np.float32),
                       "timestamp": arr["time"].astype(np.float32), **{k: v.astype(np.int64) for k, v in counters.items()},
                       "task_index": np.full(n, int(tasks.loc[want_sentence, "task_index"]), dtype=np.int64)}
            row = stored.get(i, {})
            want = expected_stats(columns)
            have = {name: {k: np.asarray(row[f"stats/{name}/{k}"]) for k in (*QUANTILES, "min", "max", "mean", "std", "count")}
                    if f"stats/{name}/count" in row else None for name in STAT_FEATURES}
            for name in STAT_FEATURES:
                if have[name] is None:
                    problems.append(f"episode {i}: stats for {name} are missing")
                    continue
                for key, value in want[name].items():
                    if not close(have[name][key], value):
                        problems.append(f"episode {i}: stats {name}/{key} differ from a numpy recomputation of the source")
            if all(have.values()):
                per_episode_stats.append(have)
                lerobot = compute_episode_stats(columns, ds.meta.features)
                for name in STAT_FEATURES:
                    for key in ("min", "max", "mean", "std", "count"):
                        if not close(have[name][key], lerobot[name][key]):
                            problems.append(f"episode {i}: stats {name}/{key} differ from LeRobot's compute_episode_stats")
    if len(per_episode_stats) == n_src and n_src:                                       # stats.json
        agg = aggregate_stats(per_episode_stats)
        for name in STAT_FEATURES:
            for key, value in agg[name].items():
                if name not in ds.meta.stats or key not in ds.meta.stats[name] or not close(ds.meta.stats[name][key], value):
                    problems.append(f"stats.json: {name}/{key} differs from LeRobot's aggregate_stats of the per-episode stats")

    if problems:
        print(f"FAIL: {len(problems)} problem(s) in {folder}:")
        for line in problems[:SHOWN]:
            print(f"  {line}")
        if len(problems) > SHOWN:
            print(f"  ... and {len(problems) - SHOWN} more")
        return 1
    diffs = ", ".join(f"max abs diff {name} {worst[label]:.1e}" for name, label in FEATURES.items())
    print(f"PASS: {n_src} episodes, {ds.num_frames} frames in {folder}: LeRobot {ds.meta.info.codebase_version} loader opened "
          f"it offline; {diffs}; timestamps within one float32 step; sentences equal tasks.json; per-episode stats equal a "
          f"numpy recomputation and LeRobot's compute_episode_stats; stats.json equals aggregate_stats"
          + (f"; {ds.num_frames * len(image_features)} images decode identically through the loader"
             if image_features else ""))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: check_roundtrip.py EXPORT_FOLDER", file=sys.stderr)
        return 2
    try:
        return run(Path(argv[0]))
    except Fail as err:
        print(f"FAIL: {err}")
    except Exception as err:  # noqa: BLE001  a check that cannot finish has not passed: say so, do not traceback
        print(f"FAIL: the check could not finish: {type(err).__name__}: {err}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
