"""Write a copy of a LeRobot export whose `observation.state` has the tray appended as a 3-way one-hot (6 -> 9 values).

ACT takes no sentence, so one model for all three trays needs the tray as numbers. Order: left, middle, right.

    memgate run 4000 -- env -u PYTHONPATH uv run python scripts/add_tray_state.py \
        runs/20261213T054549Z-lerobot-export/dataset runs/<stamp>-tray-state/dataset

The source folder is only read. The output folder must not exist. The data file is copied one row group (one
episode) at a time, so memory stays near one episode. The state statistics (`meta/stats.json` and the per-episode
`stats/observation.state/*` columns) are recomputed for the nine values; quantiles are exact (numpy), not
LeRobot's histogram estimate. Everything else (images, actions, tasks, episode table) is carried over unchanged.
A damaged or inconsistent dataset prints one FAIL line, exits 1 and leaves no output folder.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TRAYS = ("left", "middle", "right")
NAMES = [f"tray_{tray}" for tray in TRAYS]
STATE = "observation.state"
DATA = Path("data/chunk-000/file-000.parquet")
EPISODES = Path("meta/episodes/chunk-000/file-000.parquet")
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


class BadDataset(Exception):
    """The dataset is not the layout this script converts."""


def one_hot(sentence: str) -> np.ndarray:
    for index, tray in enumerate(TRAYS):
        if sentence == f"Put the green cube in the {tray} tray.":
            return np.eye(3, dtype="float32")[index]
    raise BadDataset(f"unknown tray sentence {sentence!r}")


def state_stats(values: np.ndarray) -> dict:
    stats = {"min": values.min(axis=0), "max": values.max(axis=0), "mean": values.mean(axis=0),
             "std": values.std(axis=0)}
    stats |= {name: np.quantile(values, q, axis=0) for name, q in QUANTILES.items()}
    return {key: value.astype(float).tolist() for key, value in stats.items()} | {"count": [len(values)]}


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise BadDataset(f"{path}: {error}") from error
    if not isinstance(data, dict):
        raise BadDataset(f"{path}: expected an object")
    return data


def convert(source: Path, output: Path) -> None:
    if output.exists():
        raise BadDataset(f"{output} exists; refusing to overwrite")
    info = _read_json(source / "meta/info.json")
    stats = _read_json(source / "meta/stats.json")
    try:
        feature = info["features"][STATE]
        stats[STATE]
        tasks = pq.read_table(source / "meta/tasks.parquet").to_pydict()
        episodes = pq.read_table(source / EPISODES).to_pydict()
        reader = pq.ParquetFile(source / DATA)
    except (KeyError, TypeError, OSError, pa.ArrowException) as error:
        raise BadDataset(f"cannot read the dataset: {error!r}"[:200]) from error
    if feature.get("shape") != [6]:
        raise BadDataset(f"{STATE} must have shape [6], not {feature.get('shape')}")
    sentence_of = dict(zip(tasks["task_index"], tasks["task"], strict=True))
    rows = len(episodes["episode_index"])
    if reader.metadata.num_row_groups != rows:
        raise BadDataset(f"{reader.metadata.num_row_groups} row groups for {rows} episodes")

    staging = output.with_name(output.name + ".partial")
    if staging.exists():
        raise BadDataset(f"{staging} exists; remove the unfinished copy by hand first")
    try:
        (staging / DATA).parent.mkdir(parents=True)
        schema = reader.schema_arrow
        position = schema.get_field_index(STATE)
        new_type = pa.list_(pa.float32(), 9)
        out_schema = schema.set(position, pa.field(STATE, new_type))
        per_episode, all_values, start = [], [], 0
        with pq.ParquetWriter(staging / DATA, out_schema) as writer:
            for group in range(rows):
                table = reader.read_row_group(group)
                length = table.num_rows
                expected = (episodes["dataset_from_index"][group], episodes["dataset_to_index"][group])
                if expected != (start, start + length) or episodes["length"][group] != length:
                    raise BadDataset(f"episode {group}: the episode table and the data file disagree on its frames")
                flat = np.asarray(table[STATE].combine_chunks().values, dtype="float32").reshape(length, 6)
                task_ids = set(table["task_index"].to_pylist())
                if len(task_ids) != 1 or episodes["tasks"][group] != [sentence_of.get(next(iter(task_ids)))]:
                    raise BadDataset(f"episode {group}: its task in the data file and in the episode table differ")
                tray = one_hot(episodes["tasks"][group][0])
                values = np.concatenate([flat, np.tile(tray, (length, 1))], axis=1)
                column = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel(), type=pa.float32()), 9)
                writer.write_table(table.set_column(position, pa.field(STATE, new_type), column))
                per_episode.append(state_stats(values))
                all_values.append(values)
                start += length
        for key in ("min", "max", "mean", "std", *QUANTILES):
            episodes[f"stats/{STATE}/{key}"] = [entry[key] for entry in per_episode]
        episodes[f"stats/{STATE}/count"] = [entry["count"] for entry in per_episode]
        (staging / EPISODES).parent.mkdir(parents=True)
        pq.write_table(pa.table(episodes), staging / EPISODES)
        shutil.copy2(source / "meta/tasks.parquet", staging / "meta/tasks.parquet")
        for extra in ("rll_episodes.json",):
            if (source / "meta" / extra).exists():
                shutil.copy2(source / "meta" / extra, staging / "meta" / extra)
        feature["shape"] = [9]
        feature["names"] = [*feature["names"], *NAMES]
        info["features"][STATE] = feature
        (staging / "meta/info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        stats[STATE] = state_stats(np.concatenate(all_values))
        (staging / "meta/stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("FAIL: usage: add_tray_state.py SOURCE_DATASET OUTPUT_DATASET", file=sys.stderr)
        return 1
    try:
        convert(Path(argv[0]), Path(argv[1]))
    except (BadDataset, OSError, KeyError, ValueError, pa.ArrowException) as error:
        print("FAIL: " + " ".join(str(error).splitlines())[:200], file=sys.stderr)
        return 1
    print(f"wrote {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
