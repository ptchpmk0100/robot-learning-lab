"""Label human sorting demonstrations and merge labelled sorting runs.

  label DATASET_DIR [--runs-dir runs]
      Write tasks.json in a new sort-human-labels run. DATASET_DIR is the
      recorder's dataset directory (the directory with manifest.json).
  merge OUT --scripted DIR --human DIR [--human-repeat N] [--scripted-tray {left,middle,right}]
      OUT is the parent for a new sort-combined run. Pass the scripted run and
      the run printed by label, or pass dataset directories with tasks.json
      beside them. A second labelled scripted run also works as the second
      source for the scripted control. Copies are ordered scripted first,
      followed by N full passes through the second source. With --scripted-tray,
      only first-source episodes labelled for that tray are copied.

With MERGED set to the path printed by merge, export using:

  memgate run 3000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.lerobot_export export "$MERGED/dataset" "$MERGED/tasks.json" --runs-dir runs

The raw dataset index is dataset/manifest.json. Export creates
meta/rll_episodes.json alongside the LeRobot tables used for training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from teleop_il.dataset import FORMAT_VERSION as DATASET_VERSION
from teleop_il.dataset import MANIFEST, _check_episode, _load_episode

from rll.run_folder import new_run_folder
from rll.seeds import HUMAN_SORT_MORE_SEEDS
from rll.seeds import HUMAN_SORT_SEEDS as _FIRST_HUMAN_SEEDS
from rll.sort_scene import TRAYS, SortEnv, sentence_for
from rll.task_sentences import FORMAT_VERSION, SIDECAR
from rll.tasks import TASKS, performs

HUMAN_SORT_SEEDS = _FIRST_HUMAN_SEEDS + HUMAN_SORT_MORE_SEEDS   # the first block is used first


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_index(path: Path) -> tuple[dict, str]:
    try:
        raw = path.read_bytes()
        index = json.loads(raw)
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(index, dict) or not isinstance(index.get("episodes"), list) or not index["episodes"]:
        raise ValueError(f"{path}: expected an object with a nonempty episodes list")
    return index, hashlib.sha256(raw).hexdigest()


def _write_index(path: Path, index: dict) -> None:
    with path.open("x") as stream:
        stream.write(json.dumps(index, indent=1) + "\n")


def _episode_entries(path: Path, index: dict) -> dict[str, dict]:
    entries = {}
    for number, entry in enumerate(index["episodes"]):
        if not isinstance(entry, dict):
            raise TypeError(f"{path}: episode entry {number} is not an object")
        name, seed = entry.get("file"), entry.get("seed")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".npz"):
            raise ValueError(f"{path}: episode entry {number} has an invalid file name")
        if name in entries:
            raise ValueError(f"{path}: {name} is listed twice")
        if type(seed) is not int or not 0 <= seed < 10000:
            raise ValueError(f"{path}: {name} requires an integer training seed")
        entries[name] = entry
    return entries


def _read_episode(path: Path, manifest_path: Path, entry: dict):
    try:
        if _sha256(path) != entry["sha256"]:
            raise ValueError("sha256 differs from the manifest")
        with np.load(path, allow_pickle=False) as archive:
            seed = archive["seed"]
            if seed.shape != () or not np.issubdtype(seed.dtype, np.integer):
                raise ValueError("expected a scalar integer seed")
        episode = _load_episode(path)
        _check_episode(episode)
        for key in ("seed", "source", "success", "flagged", "assist_fired", "steps"):
            actual = getattr(episode, key)
            if type(entry[key]) is not type(actual) or entry[key] != actual:
                raise ValueError(f"{key} differs from the manifest")
    except Exception as error:  # Malformed archives must fail in one line.
        raise ValueError(f"{path} checked against {manifest_path}: {error}") from error
    return episode


def _read_dataset(dataset: Path):
    path = dataset / MANIFEST
    manifest, digest = _read_index(path)
    if (type(manifest.get("format_version")) is not int or manifest["format_version"] != DATASET_VERSION
            or type(manifest.get("control_hz")) is not int or manifest["control_hz"] != 20
            or not isinstance(manifest.get("created"), str) or not isinstance(manifest.get("mujoco"), str)):
        raise ValueError(f"{path}: expected the versioned 20 Hz dataset format")
    entries = _episode_entries(path, manifest)
    episodes = {name: _read_episode(dataset / name, path, entry) for name, entry in entries.items()}
    return manifest, digest, entries, episodes


def _source(dataset: Path, digest: str) -> dict:
    return {"folder": str(dataset.resolve()), "manifest_sha256": digest}


def _tasks(source: dict, entries: list[dict]) -> dict:
    return {"format_version": FORMAT_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "task": "sort", "source": source, "episodes": entries}


def label(dataset: Path, runs_dir: Path) -> Path:
    _, digest, entries, episodes = _read_dataset(dataset)
    env = SortEnv()
    labels, disagreements = [], []
    for name, episode in episodes.items():
        if episode.seed not in HUMAN_SORT_SEEDS:
            raise ValueError(f"{dataset / name}: seed {episode.seed} is outside the human sorting block")
        # ScheduledSortEnv uses this reset and delays only the instruction display.
        env.reset(episode.seed)
        sentence = sentence_for(env.target_tray)
        if not performs("sort", episode, sentence):
            disagreements.append(episode.seed)
        labels.append({"file": name, "sha256": entries[name]["sha256"], "seed": episode.seed,
                       "task": "sort", "sentence": sentence})
    if disagreements:
        seeds = ", ".join(map(str, sorted(set(disagreements))))
        raise ValueError(f"{dataset}: seed tray disagrees with final cube pose for seeds {seeds}")
    folder = new_run_folder(runs_dir, "sort-human-labels")
    _write_index(folder / SIDECAR, _tasks(_source(dataset, digest), labels))
    return folder


def _labelled_source(folder: Path) -> tuple[dict, dict, list[tuple[Path, dict, dict]]]:
    sidecar_path = folder / SIDECAR
    dataset = folder / "dataset"
    if (folder / MANIFEST).is_file() or folder.name == "dataset":
        dataset = folder
        if not sidecar_path.exists():
            sidecar_path = folder.parent / SIDECAR
    labels, _ = _read_index(sidecar_path)
    source = labels.get("source")
    if (type(labels.get("format_version")) is not int or labels["format_version"] != FORMAT_VERSION
            or labels.get("task") != "sort" or not isinstance(labels.get("created"), str)
            or not isinstance(source, dict) or not isinstance(source.get("folder"), str)
            or not source["folder"]):
        raise ValueError(f"{sidecar_path}: expected a versioned sorting sidecar with a source folder")
    claimed_dataset = Path(source["folder"])
    if dataset == folder / "dataset" and not dataset.exists():
        dataset = claimed_dataset
    manifest_path = dataset / MANIFEST
    if dataset.resolve() != claimed_dataset.resolve():
        raise ValueError(f"{sidecar_path}: source {claimed_dataset} differs from dataset {dataset}")
    manifest, digest, entries, episodes = _read_dataset(dataset)
    if source.get("manifest_sha256") != digest:
        raise ValueError(f"{sidecar_path}: sha256 differs from {manifest_path}")
    labelled = _episode_entries(sidecar_path, labels)
    if labelled.keys() != entries.keys():
        difference = ", ".join(sorted(labelled.keys() ^ entries.keys()))
        raise ValueError(f"{sidecar_path}: file list differs from {manifest_path} for {difference}")

    files = []
    for name, entry in entries.items():
        label_entry = labelled[name]
        file = dataset / name
        for key in ("sha256", "seed"):
            if label_entry.get(key) != entry[key]:
                raise ValueError(f"{sidecar_path}: {name} {key} differs from {manifest_path}")
        sentence = label_entry.get("sentence")
        if label_entry.get("task") != "sort" or sentence not in TASKS["sort"].sentences:
            raise ValueError(f"{sidecar_path}: {name} has an invalid sorting task or sentence")
        if not entry["success"] or not performs("sort", episodes[name], sentence):
            raise ValueError(f"{sidecar_path}: {file} is not a successful example of {sentence!r}")
        files.append((file, entry, label_entry))
    return manifest, _source(dataset, digest), files


def merge(out: Path, scripted: Path, human: Path, repeat: int, *, scripted_tray: str | None = None) -> Path:
    if repeat < 1:
        raise ValueError("--human-repeat must be positive")
    if scripted_tray is not None and scripted_tray not in TRAYS:
        raise ValueError(f"--scripted-tray {scripted_tray!r} is unknown; choose from {', '.join(TRAYS)}")
    manifest, scripted_source, scripted_files = _labelled_source(scripted)
    if scripted_tray is not None:
        sentence = sentence_for(scripted_tray)
        scripted_files = [row for row in scripted_files if row[2]["sentence"] == sentence]
        if not scripted_files:
            raise ValueError(f"{scripted}: no scripted episodes for the {scripted_tray} tray")
    _, human_source, human_files = _labelled_source(human)
    folder = new_run_folder(out, "sort-combined")
    dataset = folder / "dataset"
    dataset.mkdir()
    entries, labels = [], []
    for index, (source, entry, label_entry) in enumerate(scripted_files + human_files * repeat):
        name = f"episode_{index:05d}.npz"
        target = dataset / name
        with source.open("rb") as original, target.open("xb") as copy:
            shutil.copyfileobj(original, copy)
        if _sha256(target) != entry["sha256"]:
            raise ValueError(f"{target}: sha256 differs from the validated copy of {source}")
        entries.append({**entry, "file": name})
        labels.append({**label_entry, "file": name})
    manifest_path = dataset / MANIFEST
    _write_index(manifest_path, {
        "format_version": DATASET_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mujoco": manifest["mujoco"], "control_hz": manifest["control_hz"], "task": "sort",
        "sources": [scripted_source, human_source], "human_repeat": repeat, "episodes": entries,
    })
    _write_index(folder / SIDECAR, _tasks(_source(dataset, _sha256(manifest_path)), labels))
    return folder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    label_parser = commands.add_parser("label")
    label_parser.add_argument("dataset", type=Path)
    label_parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    merge_parser = commands.add_parser("merge")
    merge_parser.add_argument("out", type=Path, help="parent of the new merge run")
    merge_parser.add_argument("--scripted", required=True, type=Path)
    merge_parser.add_argument("--human", required=True, type=Path)
    merge_parser.add_argument("--human-repeat", type=int, default=1)
    merge_parser.add_argument("--scripted-tray", metavar="{" + ",".join(TRAYS) + "}",
                              help="keep only scripted episodes labelled for this tray")
    args = parser.parse_args(argv)
    try:
        if args.command == "label":
            folder = label(args.dataset, args.runs_dir)
        else:
            folder = merge(args.out, args.scripted, args.human, args.human_repeat, scripted_tray=args.scripted_tray)
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"FAIL: {' '.join(str(error).splitlines())}", file=sys.stderr)
        return 1
    print(f"written to {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
