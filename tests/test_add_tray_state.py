import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package

from scripts import add_tray_state as ats

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "add_tray_state.py"
SENTENCES = ["Put the green cube in the left tray.", "Put the green cube in the middle tray.",
             "Put the green cube in the right tray."]
STAT_KEYS = ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99")


def make_dataset(root, lengths=(3, 2, 4), trays=(2, 0, 1)):
    """A tiny dataset in the exported layout: one data file, one row group per episode."""
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    rng = np.random.default_rng(0)
    total = sum(lengths)
    state = rng.normal(size=(total, 6)).astype("float32")
    task = np.repeat(trays, lengths)
    columns = {
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state.ravel()), 6),
        "action": pa.FixedSizeListArray.from_arrays(pa.array(state.ravel()), 6),
        "episode_index": pa.array(np.repeat(np.arange(len(lengths)), lengths)),
        "task_index": pa.array(task),
        "observation.images.front": pa.array([{"bytes": b"x", "path": "p"}] * total),
    }
    table = pa.table(columns)
    with pq.ParquetWriter(root / "data/chunk-000/file-000.parquet", table.schema) as writer:
        start = 0
        for length in lengths:
            writer.write_table(table.slice(start, length))
            start += length
    starts = np.concatenate([[0], np.cumsum(lengths)])
    episodes = {"episode_index": list(range(len(lengths))), "length": list(lengths),
                "tasks": [[SENTENCES[t]] for t in trays],
                "dataset_from_index": starts[:-1].tolist(), "dataset_to_index": starts[1:].tolist()}
    for key in STAT_KEYS:
        episodes[f"stats/observation.state/{key}"] = [[0.0] * 6 for _ in lengths]
    episodes["stats/observation.state/count"] = [[n] for n in lengths]
    pq.write_table(pa.table(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"task_index": pa.array([0, 1, 2])}, metadata=None).append_column(
        "task", pa.array(SENTENCES)), root / "meta/tasks.parquet")
    info = {"features": {"observation.state": {"dtype": "float32", "shape": [6], "names": list("abcdef")}},
            "total_frames": total}
    (root / "meta/info.json").write_text(json.dumps(info))
    stats = {"observation.state": {key: [0.0] * 6 for key in STAT_KEYS} | {"count": [total]}}
    (root / "meta/stats.json").write_text(json.dumps(stats))
    return state, task


def test_one_hot_follows_the_sentence_and_refuses_unknown_ones():
    assert ats.one_hot(SENTENCES[0]).tolist() == [1, 0, 0]
    assert ats.one_hot(SENTENCES[2]).tolist() == [0, 0, 1]
    with pytest.raises(ats.BadDataset):
        ats.one_hot("Put the green cube in the top tray.")


def test_convert_appends_the_tray_to_every_frame_and_updates_the_meta(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    state, task = make_dataset(src)
    ats.convert(src, out)
    new = pq.read_table(out / "data/chunk-000/file-000.parquet")
    got = np.array(new["observation.state"].to_pylist(), dtype="float32")
    assert got.shape == (9, 9)
    assert np.allclose(got[:, :6], state)
    assert got[:, 6:].argmax(axis=1).tolist() == task.tolist() and got[:, 6:].sum(axis=1).tolist() == [1.0] * 9
    assert new["action"].type == pa.list_(pa.float32(), 6)
    assert new["observation.images.front"].to_pylist()[0] == {"bytes": b"x", "path": "p"}
    info = json.loads((out / "meta/info.json").read_text())
    feature = info["features"]["observation.state"]
    assert feature["shape"] == [9] and feature["names"][6:] == ["tray_left", "tray_middle", "tray_right"]
    stats = json.loads((out / "meta/stats.json").read_text())["observation.state"]
    assert np.allclose(stats["mean"], got.mean(axis=0)) and np.allclose(stats["std"], got.std(axis=0))
    assert len(stats["q50"]) == 9 and stats["count"] == [9]
    episodes = pq.read_table(out / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
    assert all(len(v) == 9 for v in episodes["stats/observation.state/mean"])
    assert episodes["stats/observation.state/mean"][1][6:] == [1.0, 0.0, 0.0]
    assert episodes["stats/observation.state/count"] == [[3], [2], [4]]


def test_source_folder_is_left_untouched(tmp_path):
    src = tmp_path / "src"
    make_dataset(src)
    before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    ats.convert(src, tmp_path / "out")
    assert before == {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}


def test_refuses_an_output_folder_that_exists(tmp_path):
    src = tmp_path / "src"
    make_dataset(src)
    (tmp_path / "out").mkdir()
    with pytest.raises(ats.BadDataset):
        ats.convert(src, tmp_path / "out")


def run(*args):
    return subprocess.run([sys.executable, SCRIPT, *map(str, args)], capture_output=True, text=True, check=False)


@pytest.mark.parametrize("damage", ["no data", "no info", "bad info", "task mismatch", "length mismatch", "wrong state width"])
def test_a_damaged_dataset_prints_one_fail_line_and_writes_nothing(tmp_path, damage):
    src, out = tmp_path / "src", tmp_path / "out"
    make_dataset(src)
    if damage == "no data":
        (src / "data/chunk-000/file-000.parquet").unlink()
    elif damage == "no info":
        (src / "meta/info.json").unlink()
    elif damage == "bad info":
        (src / "meta/info.json").write_text("{")
    elif damage == "task mismatch":
        table = pq.read_table(src / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
        table["tasks"][0] = [SENTENCES[0]]          # episode 0 is a right-tray episode in the data
        pq.write_table(pa.table(table), src / "meta/episodes/chunk-000/file-000.parquet")
    elif damage == "length mismatch":
        table = pq.read_table(src / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
        table["dataset_to_index"][0] += 1
        pq.write_table(pa.table(table), src / "meta/episodes/chunk-000/file-000.parquet")
    elif damage == "wrong state width":
        info = json.loads((src / "meta/info.json").read_text())
        info["features"]["observation.state"]["shape"] = [9]
        (src / "meta/info.json").write_text(json.dumps(info))
    done = run(src, out)
    assert done.returncode == 1 and done.stdout == "", done.stderr
    line, = done.stderr.splitlines()
    assert line.startswith("FAIL: ")
    assert not out.exists()
