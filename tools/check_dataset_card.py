"""Check that docs/DATASET.md says what the exports say (S1/A1c).

    env -u PYTHONPATH uv run python tools/check_dataset_card.py docs/DATASET.md runs/<export> [runs/<export> ...]

The card holds two marked tables: `card-facts` (one row per export folder: task, provenance, episodes, frames, fps, state
and action size, image shape, demo seeds) and `card-sentences` (task or export folder name, sentence; a list under the export's name is used for that export, so a dataset
with a held-out paraphrase lists its two sentences). Every row must have an export folder on the
command line and every folder a row. Each number is compared with SEPARATE files of the export, so an export that disagrees
with itself fails even when the card matches one of its files:

  episodes   info.json total_episodes, the distinct episode_index values in the data parquet, rll_episodes.json
  frames     info.json total_frames, the data parquet's row count
  fps        info.json fps, the spacing of the parquet timestamps
  state/action size   info.json shape, the length of the first parquet row
  image      info.json shape, the decoded first image ("none" when the export has no image column)
  seeds      rll_episodes.json, K1 tasks.json, and the source dataset manifest
  provenance rll_episodes.json and the source dataset manifest
  sentences  tasks.parquet, the task_index values the parquet uses, rll_episodes.json

The source manifest independently checks each episode's file, seed and provenance. It checks task when the manifest has a
top-level task; the older lift manifest has no task field, so that task can only be cross-checked through sentences and export
metadata. The stored SHA-256 values bind both the K1 tasks file and source manifest to the files used during export.

Demo seeds must be below 10000 (a demo dataset never touches the held-out or development blocks).
Prints the fields matched and PASS (exit 0), or FAIL with each problem (exit 1). A malformed or missing file is a FAIL line,
never a traceback."""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

FACT_COLUMNS = ("export", "task", "provenance", "episodes", "frames", "fps", "state dim", "action dim", "image", "seeds")
INT_COLUMNS = ("episodes", "frames", "fps", "state dim", "action dim")
DEMO_SEED_LIMIT = 10_000
IMAGE_COLUMN = "observation.images.policy"


class CardError(Exception):
    """A file is missing or malformed; the message names it."""


def _block(text: str, name: str) -> list[list[str]]:
    m = re.search(rf"<!-- {name} -->(.*?)<!-- /{name} -->", text, re.DOTALL)
    if m is None:
        raise CardError(f"the card has no <!-- {name} --> ... <!-- /{name} --> block")
    rows = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if line.startswith("|") and not re.fullmatch(r"\|[\s\-|:]+\|", line):
            rows.append([c.strip().strip("`") for c in line.strip("|").split("|")])
    return rows[1:]     # the header row


def read_card(path: Path):
    """(fact rows as dicts keyed by FACT_COLUMNS, {task: set of sentences})."""
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise CardError(f"cannot read the card {path}: {e}") from e
    facts = []
    for cells in _block(text, "card-facts"):
        if len(cells) != len(FACT_COLUMNS):
            raise CardError(f"a card-facts row has {len(cells)} cells, expected {len(FACT_COLUMNS)}: {cells}")
        row = dict(zip(FACT_COLUMNS, cells, strict=True))
        for column in INT_COLUMNS:
            try:
                row[column] = int(row[column])
            except ValueError as e:
                raise CardError(f"card row {row['export']}: {column} is {row[column]!r}, not a whole number") from e
        facts.append(row)
    sentences: dict[str, set[str]] = {}
    for cells in _block(text, "card-sentences"):
        if len(cells) != 2:
            raise CardError(f"a card-sentences row has {len(cells)} cells, expected 2: {cells}")
        sentences.setdefault(cells[0], set()).add(cells[1])
    if not facts or not sentences:
        raise CardError("the card's tables have no rows")
    return facts, sentences


def _json(path: Path, kind=dict):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CardError(f"cannot read {path}: {e}") from e
    if not isinstance(value, kind):
        raise CardError(f"{path} is not a JSON {kind.__name__}")
    return value


def _episode_seeds(path: Path, what: str) -> list[int]:
    episodes = _json(path).get("episodes")
    if (not isinstance(episodes, list) or not episodes
            or not all(isinstance(e, dict) and type(e.get("seed")) is int for e in episodes)):
        raise CardError(f"{what} {path}: 'episodes' must be a non-empty list of objects with integer seeds")
    return [e["seed"] for e in episodes]


def _sha256(path: Path, label: str) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise CardError(f"cannot read {label} {path}: {error}") from error


def _check_stored_hash(source: dict, key: str, path: Path, label: str) -> None:
    expected = source.get(key)
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise CardError(f"rll_episodes.json: source.{key} must be a lowercase SHA-256")
    if _sha256(path, label) != expected:
        raise CardError(f"{label} {path}: SHA-256 differs from rll_episodes.json")


@dataclass
class Facts:
    """What one export says, each value with the files it came from."""
    name: str
    values: dict = field(default_factory=dict)       # field -> {file label: value}
    problems: list = field(default_factory=list)

    def add(self, key, label, value):
        self.values.setdefault(key, {})[label] = value


def read_export(folder: Path) -> Facts:
    folder = Path(folder)
    facts = Facts(folder.name)
    root = folder / "dataset"
    if not root.is_dir():
        raise CardError(f"{folder} has no dataset/ folder")
    info = _json(root / "meta" / "info.json")
    if type(info.get("fps")) is not int or not isinstance(info.get("features"), dict):
        raise CardError(f"{root / 'meta' / 'info.json'} needs an integer fps and a features object")
    for key in ("total_episodes", "total_frames"):
        if type(info.get(key)) is not int:
            raise CardError(f"{root / 'meta' / 'info.json'}: {key} is not an integer")
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise CardError(f"{root / 'data'} has no parquet files")
    try:
        table = pa.concat_tables([pq.read_table(f) for f in files])
        tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    except Exception as e:      # a damaged parquet raises several pyarrow types
        raise CardError(f"cannot read a parquet file of {folder}: {e}") from e
    for column in ("observation.state", "action", "timestamp", "episode_index", "task_index"):
        if column not in table.column_names:
            raise CardError(f"the data parquet has no {column} column")
    if "task_index" not in tasks.columns:
        raise CardError("tasks.parquet has no task_index column")
    if table.num_rows == 0:
        raise CardError("the data parquet has no rows")
    sidecar = _json(root / "meta" / "rll_episodes.json")
    episodes = sidecar.get("episodes")
    if not isinstance(episodes, list) or not all(isinstance(e, dict) for e in episodes):
        raise CardError("rll_episodes.json: 'episodes' must be a list of objects")
    source = sidecar.get("source")
    k1 = source.get("tasks_json") if isinstance(source, dict) else None
    if not isinstance(k1, str):
        raise CardError("rll_episodes.json: source.tasks_json must name the K1 tasks file")
    source_folder = source.get("folder")
    if not isinstance(source_folder, str):
        raise CardError("rll_episodes.json: source.folder must name the source dataset")
    k1_path = Path(k1)
    manifest_path = Path(source_folder) / "manifest.json"
    _check_stored_hash(source, "tasks_json_sha256", k1_path, "K1 tasks.json")
    _check_stored_hash(source, "manifest_sha256", manifest_path, "source manifest")
    manifest = _json(manifest_path)
    manifest_episodes = manifest.get("episodes")
    if (not isinstance(manifest_episodes, list) or not manifest_episodes
            or not all(isinstance(entry, dict) for entry in manifest_episodes)):
        raise CardError(f"source manifest {manifest_path}: episodes must be a non-empty list of objects")
    sidecar_by_file = {entry.get("file"): entry for entry in episodes if isinstance(entry.get("file"), str)}
    manifest_by_file = {
        entry.get("file"): entry for entry in manifest_episodes if isinstance(entry.get("file"), str)
    }
    if len(sidecar_by_file) != len(episodes) or len(manifest_by_file) != len(manifest_episodes):
        raise CardError("source manifest and rll_episodes.json must give every episode a unique text file name")
    if set(sidecar_by_file) != set(manifest_by_file):
        raise CardError("source manifest and rll_episodes.json list different episode files")
    for file, entry in sidecar_by_file.items():
        original = manifest_by_file[file]
        for field_name in ("seed", "source"):
            if entry.get(field_name) != original.get(field_name):
                raise CardError(
                    f"{file}: {field_name} differs between rll_episodes.json and the source manifest"
                )

    df = table.select(["episode_index", "timestamp", "task_index"]).to_pandas()
    facts.add("episodes", "info.json", info["total_episodes"])
    facts.add("episodes", "parquet", int(df["episode_index"].nunique()))
    facts.add("episodes", "rll_episodes.json", len(episodes))
    facts.add("frames", "info.json", info["total_frames"])
    facts.add("frames", "parquet", int(table.num_rows))
    facts.add("fps", "info.json", info["fps"])
    first = df[df["episode_index"] == df["episode_index"].iloc[0]]["timestamp"].to_numpy(dtype=float)
    if len(first) < 2 or not np.all(np.diff(first) > 0):
        raise CardError("the first episode's timestamps do not increase")
    facts.add("fps", "timestamps", round(1.0 / float(np.median(np.diff(first)))))
    for key, column in (("state dim", "observation.state"), ("action dim", "action")):
        shape = info["features"].get(column, {}).get("shape") if isinstance(info["features"].get(column), dict) else None
        if not (isinstance(shape, list) and len(shape) == 1 and type(shape[0]) is int):
            raise CardError(f"info.json has no one-dimensional shape for {column}")
        facts.add(key, "info.json", shape[0])
        value = table.column(column)[0].as_py()
        if not isinstance(value, list):
            raise CardError(f"the first parquet row has no {column} vector")
        facts.add(key, "parquet", len(value))
    feature = info["features"].get(IMAGE_COLUMN)
    if feature is None and IMAGE_COLUMN not in table.column_names:
        facts.add("image", "info.json", "none")
        facts.add("image", "parquet", "none")
    elif feature is None or IMAGE_COLUMN not in table.column_names:
        raise CardError("info.json and the data parquet disagree on whether there is an image column")
    else:
        shape = feature.get("shape") if isinstance(feature, dict) else None
        if not (isinstance(shape, list) and len(shape) == 3):
            raise CardError("info.json: the image shape is not [height, width, channels]")
        facts.add("image", "info.json", "x".join(str(v) for v in shape))
        try:
            cell = table.column(IMAGE_COLUMN)[0].as_py()
            pixels = np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))
        except Exception as e:
            raise CardError(f"cannot decode the first image of {folder}: {e}") from e
        facts.add("image", "decoded image", "x".join(str(v) for v in pixels.shape))

    seeds = [e.get("seed") for e in episodes]
    if not all(type(s) is int for s in seeds) or not seeds:
        raise CardError("rll_episodes.json: every episode needs an integer seed")
    k1_seeds = _episode_seeds(k1_path, "the K1 tasks file")
    manifest_seeds = [entry.get("seed") for entry in manifest_episodes]
    if not all(type(seed) is int for seed in manifest_seeds):
        raise CardError("source manifest: every episode needs an integer seed")
    for label, values in (
        ("rll_episodes.json", seeds), ("K1 tasks.json", k1_seeds), ("source manifest", manifest_seeds)
    ):
        facts.add("seeds", label, f"{min(values)}-{max(values)}")
        facts.add("seed count", label, len(values))
    facts.add("seed max", "rll_episodes.json", max(seeds))
    for key, name in (("provenance", "source"), ("task", "task")):
        values = {e.get(name) for e in episodes}
        if not all(isinstance(v, str) for v in values):
            raise CardError(f"rll_episodes.json: every episode needs a text {name}")
        facts.add(key, "rll_episodes.json", ",".join(sorted(values)))
    manifest_sources = {entry.get("source") for entry in manifest_episodes}
    if not all(isinstance(value, str) for value in manifest_sources):
        raise CardError("source manifest: every episode needs text provenance")
    facts.add("provenance", "source manifest", ",".join(sorted(manifest_sources)))
    if "task" in manifest:
        if not isinstance(manifest["task"], str):
            raise CardError("source manifest: task must be text when present")
        facts.add("task", "source manifest", manifest["task"])

    names = list(tasks.index.astype(str))
    try:
        index_to_sentence = {int(i): s for s, i in zip(names, tasks["task_index"], strict=True)}
        used = {index_to_sentence[int(i)] for i in df["task_index"].unique()}
    except (KeyError, TypeError, ValueError) as e:
        raise CardError(f"tasks.parquet or the data parquet has an invalid task_index: {e}") from e
    facts.add("sentences", "tasks.parquet", sorted(names))
    facts.add("sentences", "parquet task_index", sorted(used))
    facts.add("sentences", "rll_episodes.json", sorted({str(e.get("sentence")) for e in episodes}))
    return facts


def compare(card_row: dict, card_sentences: dict, facts: Facts):
    """(matched lines, problems) for one export."""
    matched, problems = [], []
    name = facts.name

    def check(key, claimed, found):
        sources = facts.values[key]
        distinct = {json.dumps(v) for v in sources.values()}
        if len(distinct) > 1:
            problems.append(f"{name}: {key} differs between the export's own files: " +
                            ", ".join(f"{label} {v}" for label, v in sources.items()))
        elif json.dumps(claimed) not in distinct:
            problems.append(f"{name}: the card says {key} {claimed}, the export has {found} ({', '.join(sources)})")
        else:
            matched.append(f"ok  {name}  {key} {claimed}  ({', '.join(sources)})")

    for key in ("episodes", "frames", "fps", "state dim", "action dim", "image", "seeds", "provenance", "task"):
        check(key, card_row[key], next(iter(facts.values[key].values())))
    for key in ("seed count",):
        if len({v for v in facts.values[key].values()}) > 1:
            problems.append(f"{name}: the seed count differs between rll_episodes.json and the K1 file")
    if facts.values["seed count"]["rll_episodes.json"] != card_row["episodes"]:
        problems.append(f"{name}: the card says {card_row['episodes']} episodes, rll_episodes.json has "
                        f"{facts.values['seed count']['rll_episodes.json']} seeds")
    if facts.values["seed max"]["rll_episodes.json"] >= DEMO_SEED_LIMIT:
        problems.append(f"{name}: a demo seed is {facts.values['seed max']['rll_episodes.json']}, at or above "
                        f"{DEMO_SEED_LIMIT} (held-out and development blocks)")
    key = card_row["export"] if card_row["export"] in card_sentences else card_row["task"]    # a list under the export wins
    claimed = sorted(card_sentences.get(key, set()))
    sources = facts.values["sentences"]
    if len({json.dumps(v) for v in sources.values()}) > 1:
        problems.append(f"{name}: sentences differ between the export's own files: " +
                        ", ".join(f"{label} {v}" for label, v in sources.items()))
    elif claimed != next(iter(sources.values())):
        problems.append(f"{name}: the card lists {len(claimed)} sentences for {key}, the export has "
                        f"{next(iter(sources.values()))}")
    else:
        matched.append(f"ok  {name}  sentences {len(claimed)}  ({', '.join(sources)})")
    return matched, problems


def check(card: Path, exports: list[Path]):
    rows, sentences = read_card(card)
    by_name = {r["export"]: r for r in rows}
    matched, problems = [], []
    names = [Path(e).name for e in exports]
    for n in sorted(set(by_name) - set(names)):
        problems.append(f"the card has a row for {n} but no export folder with that name was given")
    for e in exports:
        if Path(e).name not in by_name:
            problems.append(f"no row in the card for {e}")
            continue
        m, p = compare(by_name[Path(e).name], sentences, read_export(Path(e)))
        matched += m
        problems += p
    return matched, problems


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("FAIL: usage: check_dataset_card.py CARD EXPORT_FOLDER [EXPORT_FOLDER ...]")
        return 1
    try:
        matched, problems = check(Path(argv[0]), [Path(a) for a in argv[1:]])
    except CardError as e:
        print(f"FAIL: {e}")
        return 1
    except Exception as e:  # noqa: BLE001 - malformed input must fail loudly without a traceback
        print(f"FAIL: the check could not read its inputs: {type(e).__name__}: {e}")
        return 1
    for line in matched:
        print(line)
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"PASS: {len(matched)} fields matched in {len(argv) - 1} export(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
