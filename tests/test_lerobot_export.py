"""N1, T2 (seam S1): the LeRobot export's tables, built from hand-made episodes. No simulator, no LeRobot import.

The layout is the one LeRobot 0.7.0's own writer produces (tests/test_lerobot_env.py pins it); LeRobot's loader is the judge
of the real files in the round-trip check (tests/test_lerobot_roundtrip.py).
"""
from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from teleop_il.dataset import Episode

from rll import lerobot_export as lx


def make_episode(seed: int, steps: int, rng: np.random.Generator) -> Episode:
    qpos = rng.normal(size=(steps, 13))
    return Episode(seed=seed, source="expert", success=True, flagged=False, assist_fired=0,
                   initial_state={"time": 0.0, "hold_steps": 0, "succeeded": False},
                   time=np.arange(steps) * 0.05, qpos=qpos, qvel=rng.normal(size=(steps, 12)),
                   joint_targets=rng.normal(size=(steps, 6)), cube_pose=rng.normal(size=(steps, 7)),
                   tracking_lost=np.zeros(steps, bool), assist_active=np.zeros(steps, bool))


@pytest.fixture
def episodes():
    rng = np.random.default_rng(3)
    return [make_episode(10, 5, rng), make_episode(11, 8, rng), make_episode(12, 3, rng)]


SENTENCES = ["Lift the green cube off the table.", "Pick up the green cube and lift it.", "Lift the green cube off the table."]


# ---- frame table -------------------------------------------------------------------------------------------------------

def test_frame_table_columns_and_types(episodes):
    table = lx.frame_table(episodes, SENTENCES)
    assert table.column_names == ["observation.state", "observation.environment_state", "action", "timestamp",
                                  "frame_index", "episode_index", "index", "task_index"]
    assert table.schema.field("observation.state").type == pa.list_(pa.float32(), 6)
    assert table.schema.field("observation.environment_state").type == pa.list_(pa.float32(), 7)
    assert table.schema.field("action").type == pa.list_(pa.float32(), 6)
    assert table.schema.field("timestamp").type == pa.float32()
    for name in ("frame_index", "episode_index", "index", "task_index"):
        assert table.schema.field(name).type == pa.int64()


def test_frame_table_rows_hold_the_source_arrays_in_order(episodes):
    table = lx.frame_table(episodes, SENTENCES)
    assert table.num_rows == 5 + 8 + 3
    state = np.array(table.column("observation.state").to_pylist(), dtype=np.float32)
    action = np.array(table.column("action").to_pylist(), dtype=np.float32)
    env_state = np.array(table.column("observation.environment_state").to_pylist(), dtype=np.float32)
    want_state = np.concatenate([e.qpos[:, :6] for e in episodes]).astype(np.float32)
    want_action = np.concatenate([e.joint_targets for e in episodes]).astype(np.float32)
    want_env = np.concatenate([e.cube_pose for e in episodes]).astype(np.float32)
    assert np.array_equal(state, want_state)          # state is the six joints, not the cube's freejoint columns
    assert np.array_equal(action, want_action)
    assert np.array_equal(env_state, want_env)
    assert np.array_equal(np.array(table.column("timestamp")), np.concatenate([e.time for e in episodes]).astype(np.float32))


def test_frame_table_indices(episodes):
    table = lx.frame_table(episodes, SENTENCES)
    assert table.column("index").to_pylist() == list(range(16))
    assert table.column("episode_index").to_pylist() == [0] * 5 + [1] * 8 + [2] * 3
    assert table.column("frame_index").to_pylist() == list(range(5)) + list(range(8)) + list(range(3))
    assert table.column("task_index").to_pylist() == [0] * 5 + [1] * 8 + [0] * 3     # episodes 0 and 2 share a sentence


def test_frame_table_carries_the_huggingface_features_metadata(episodes):
    table = lx.frame_table(episodes, SENTENCES)
    meta = json.loads(table.schema.metadata[b"huggingface"])
    feats = meta["info"]["features"]
    assert feats["observation.state"] == {"feature": {"dtype": "float32", "_type": "Value"}, "length": 6, "_type": "List"}
    assert feats["timestamp"] == {"dtype": "float32", "_type": "Value"}
    assert feats["task_index"] == {"dtype": "int64", "_type": "Value"}


def test_frame_table_needs_one_sentence_per_episode(episodes):
    with pytest.raises(ValueError, match="3 episodes but 2 sentences"):
        lx.frame_table(episodes, SENTENCES[:2])


def test_images_column_is_png_struct_and_lossless(episodes):
    images = [np.random.default_rng(i).integers(0, 256, (e.steps, 96, 128, 3), dtype=np.uint8) for i, e in enumerate(episodes)]
    table = lx.frame_table(episodes, SENTENCES, images=images)
    field = table.schema.field("observation.images.policy")
    assert field.type == pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
    assert json.loads(table.schema.metadata[b"huggingface"])["info"]["features"][field.name] == {"_type": "Image"}
    row = table.column(field.name)[0].as_py()
    assert row["path"] is None
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(row["bytes"]))), images[0][0])


def test_two_named_camera_columns_keep_full_resolution(episodes):
    cameras = {
        name: [np.zeros((e.steps, 240, 320, 3), dtype=np.uint8) + value for e in episodes]
        for name, value in (("front", 17), ("wrist", 29))
    }
    table = lx.frame_table(episodes, SENTENCES, images=cameras)
    for name, value in (("front", 17), ("wrist", 29)):
        feature = f"observation.images.{name}"
        row = table.column(feature)[0].as_py()
        assert np.asarray(Image.open(io.BytesIO(row["bytes"]))).shape == (240, 320, 3)
        assert np.asarray(Image.open(io.BytesIO(row["bytes"]))).mean() == value
    info = lx.info_json(episodes, SENTENCES, images=cameras)
    assert info["features"]["observation.images.front"]["shape"] == [240, 320, 3]
    assert info["features"]["observation.images.wrist"]["shape"] == [240, 320, 3]


def test_export_without_images_preserves_dataset_file_hashes(tmp_path, episodes):
    root = tmp_path / "dataset"
    lx.write_dataset(root, episodes, SENTENCES)
    before = {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    other = tmp_path / "dataset2"
    lx.write_dataset(other, episodes, SENTENCES)
    after = {p.relative_to(other): hashlib.sha256(p.read_bytes()).hexdigest() for p in other.rglob("*") if p.is_file()}
    assert before == after


# ---- tasks and episodes tables -----------------------------------------------------------------------------------------

def test_tasks_table_is_unique_sentences_in_order_of_first_appearance():
    table = lx.tasks_table(SENTENCES)
    frame = table.to_pandas()
    assert list(frame.index) == ["Lift the green cube off the table.", "Pick up the green cube and lift it."]
    assert list(frame["task_index"]) == [0, 1]
    assert frame.index.name == "task"


def test_episodes_table_positions_lengths_and_tasks(episodes):
    table = lx.episodes_table(episodes, SENTENCES)
    rows = table.to_pylist()
    assert [r["episode_index"] for r in rows] == [0, 1, 2]
    assert [r["length"] for r in rows] == [5, 8, 3]
    assert [r["dataset_from_index"] for r in rows] == [0, 5, 13]
    assert [r["dataset_to_index"] for r in rows] == [5, 13, 16]
    assert [r["tasks"] for r in rows] == [[s] for s in SENTENCES]
    for r in rows:
        assert (r["data/chunk_index"], r["data/file_index"]) == (0, 0)
        assert (r["meta/episodes/chunk_index"], r["meta/episodes/file_index"]) == (0, 0)


def test_episodes_table_has_stats_for_every_feature_and_key(episodes):
    row = lx.episodes_table(episodes, SENTENCES).to_pylist()[0]
    for feature in lx.STAT_FEATURES:
        for key in ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"):
            assert f"stats/{feature}/{key}" in row, f"stats/{feature}/{key}"


# ---- stats -------------------------------------------------------------------------------------------------------------

def test_episode_stats_equal_numpy_on_the_stored_float32_values(episodes):
    arrays = lx.episode_arrays(episodes[1], episode_index=1, start=5, task_index=1)
    stats = lx.episode_stats(arrays)
    x = arrays["observation.state"].astype(np.float64)
    assert np.allclose(stats["observation.state"]["min"], x.min(0), atol=0, rtol=0)
    assert np.allclose(stats["observation.state"]["max"], x.max(0), atol=0, rtol=0)
    assert np.allclose(stats["observation.state"]["mean"], x.mean(0), atol=1e-12, rtol=0)
    assert np.allclose(stats["observation.state"]["std"], x.std(0), atol=1e-12, rtol=0)      # population std, ddof 0
    assert np.allclose(stats["observation.state"]["q10"], np.quantile(x, 0.10, axis=0), atol=1e-12, rtol=0)
    assert stats["observation.state"]["count"].tolist() == [8]


def test_episode_stats_shapes_match_lerobots(episodes):
    stats = lx.episode_stats(lx.episode_arrays(episodes[0], episode_index=0, start=0, task_index=0))
    assert stats["observation.state"]["mean"].shape == (6,)
    assert stats["observation.environment_state"]["mean"].shape == (7,)
    assert stats["timestamp"]["mean"].shape == (1,)          # scalar features keep a length-1 axis
    assert stats["task_index"]["count"].shape == (1,)


def test_aggregate_stats_follow_lerobots_rules(episodes):
    per_episode, start = [], 0
    for i, e in enumerate(episodes):
        per_episode.append(lx.episode_stats(lx.episode_arrays(e, episode_index=i, start=start, task_index=0)))
        start += e.steps
    agg = lx.aggregate_stats(per_episode)
    state = np.concatenate([e.qpos[:, :6] for e in episodes]).astype(np.float32).astype(np.float64)
    assert np.allclose(agg["observation.state"]["mean"], state.mean(0), atol=1e-12, rtol=0)
    assert np.allclose(agg["observation.state"]["std"], state.std(0), atol=1e-12, rtol=0)       # pooled, equals the one-pass std
    assert np.array_equal(agg["observation.state"]["min"], state.min(0))
    assert agg["observation.state"]["count"].tolist() == [16]
    # quantiles: LeRobot keeps an envelope of the per-episode estimates, not a global quantile
    q = np.stack([s["observation.state"]["q01"] for s in per_episode])
    assert np.array_equal(agg["observation.state"]["q01"], q.min(0))
    q = np.stack([s["observation.state"]["q99"] for s in per_episode])
    assert np.array_equal(agg["observation.state"]["q99"], q.max(0))
    q = np.stack([s["observation.state"]["q50"] for s in per_episode])
    assert np.array_equal(agg["observation.state"]["q50"], q.min(0))      # 50 counts as a lower quantile in LeRobot


# ---- info.json and the written folder ----------------------------------------------------------------------------------

def test_info_json_fields(episodes):
    info = lx.info_json(episodes, SENTENCES)
    assert info["codebase_version"] == "v3.0"
    assert info["fps"] == 20
    assert (info["total_episodes"], info["total_frames"], info["total_tasks"]) == (3, 16, 2)
    assert info["splits"] == {"train": "0:3"}
    assert info["data_path"] == "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    assert info["video_path"] is None
    assert info["features"]["observation.state"]["shape"] == [6]
    assert info["features"]["observation.state"]["names"] == ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                                                              "wrist_roll", "gripper"]
    assert info["features"]["observation.environment_state"]["names"] == ["x", "y", "z", "qw", "qx", "qy", "qz"]
    assert info["features"]["timestamp"] == {"dtype": "float32", "shape": [1], "names": None}


def test_write_dataset_makes_the_five_files(tmp_path, episodes):
    root = tmp_path / "dataset"
    lx.write_dataset(root, episodes, SENTENCES)
    files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    assert files == ["data/chunk-000/file-000.parquet", "meta/episodes/chunk-000/file-000.parquet", "meta/info.json",
                     "meta/stats.json", "meta/tasks.parquet"]
    assert pq.read_table(root / "data/chunk-000/file-000.parquet").num_rows == 16
    assert json.loads((root / "meta/info.json").read_text())["total_frames"] == 16
    stats = json.loads((root / "meta/stats.json").read_text())
    assert set(stats) == set(lx.STAT_FEATURES)
    assert stats["observation.state"]["count"] == [16]


def test_write_dataset_never_writes_into_an_existing_folder(tmp_path, episodes):
    root = tmp_path / "dataset"
    root.mkdir()
    with pytest.raises(FileExistsError):
        lx.write_dataset(root, episodes, SENTENCES)


def test_rendered_export_holds_one_episode_of_images_at_a_time(tmp_path, episodes):
    # 300 two-camera demos are tens of GB of raw pixels, so images are rendered and written episode by episode.
    def pixels(i):
        return {name: np.full((episodes[i].steps, 240, 320, 3), 10 * i + k, np.uint8)
                for k, name in enumerate(("front", "wrist"))}

    asked = []
    lx.write_dataset(tmp_path / "streamed", episodes, SENTENCES, render=lambda i: asked.append(i) or pixels(i))
    lx.write_dataset(tmp_path / "whole", episodes, SENTENCES,
                     images={n: [pixels(i)[n] for i in range(len(episodes))] for n in ("front", "wrist")})
    assert asked == [0, 1, 2]
    data = pq.ParquetFile(tmp_path / "streamed" / lx.DATA_FILE)
    assert data.num_row_groups == len(episodes)
    assert data.read().equals(pq.read_table(tmp_path / "whole" / lx.DATA_FILE))
    for rel in (lx.EPISODES_FILE, lx.TASKS_FILE):
        assert pq.read_table(tmp_path / "streamed" / rel).equals(pq.read_table(tmp_path / "whole" / rel))
    for rel in (lx.INFO_FILE, lx.STATS_FILE):
        assert (tmp_path / "streamed" / rel).read_text() == (tmp_path / "whole" / rel).read_text()
