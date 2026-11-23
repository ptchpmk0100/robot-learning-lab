"""N1, T4 (seam S3): the round-trip check, `tools/lerobot_check/check_roundtrip.py`, run in its own environment.

A good export is made by the real exporter from a hand-made labelled dataset; every clause of the agreed check then gets a
corrupted copy that must exit 1 and print FAIL (never a traceback). The corruptions are consistent where the clause needs it
(a dropped episode is dropped from every file) so each test fails for its own reason, and the expected problem line is named.
Each run starts LeRobot in the other environment (about 10 s), so these are slow tests; they skip, saying so, if
`env -u PYTHONPATH uv sync --project tools/lerobot_check` has not been run.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from synthetic_episodes import lift_episode
from teleop_il.dataset import DatasetWriter

from rll import lerobot_export, task_sentences

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools" / "lerobot_check"
SCRIPT = TOOLS / "check_roundtrip.py"
DATA, EPISODES = "data/chunk-000/file-000.parquet", "meta/episodes/chunk-000/file-000.parquet"
N_EPISODES = 6

pytestmark = pytest.mark.slow


def build(base: Path) -> tuple[Path, Path, Path]:
    """(source dataset, tasks.json, export run folder): six lift episodes with random joint data, labelled and exported."""
    rng = np.random.default_rng(7)
    data = base / "source"
    writer = DatasetWriter(data)
    for s in range(N_EPISODES):
        e = lift_episode(s)
        n = e.steps
        writer.add(dataclasses.replace(e, qpos=rng.normal(size=(n, 13)), joint_targets=rng.normal(size=(n, 6)),
                                       qvel=rng.normal(size=(n, 12))))
    writer.close({"task": "synthetic"})
    runs = base / "runs"
    assert task_sentences.main(["label", str(data), "--task", "lift", "--runs-dir", str(runs)]) == 0
    tasks = next(runs.glob("*-task-sentences")) / "tasks.json"
    assert lerobot_export.main(["export", str(data), str(tasks), "--runs-dir", str(runs)]) == 0
    return data, tasks, next(runs.glob("*-lerobot-export"))


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return build(tmp_path_factory.mktemp("good"))


@pytest.fixture
def export(good, tmp_path):
    """A private copy of the good export's run folder (the source dataset it points at is shared and must not be touched)."""
    dest = tmp_path / "export"
    shutil.copytree(good[2], dest)
    return dest


def run_check(folder) -> subprocess.CompletedProcess:
    if not (TOOLS / ".venv").exists():
        pytest.skip("tools/lerobot_check is not synced: run `env -u PYTHONPATH uv sync --project tools/lerobot_check`")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(["uv", "run", "--project", str(TOOLS), "python", str(SCRIPT), str(folder)], cwd=ROOT, env=env,
                          capture_output=True, text=True, check=False, timeout=600)


def assert_fails(run: subprocess.CompletedProcess, *needles: str) -> None:
    text = run.stdout + run.stderr
    assert run.returncode == 1, text[-3000:]
    assert "FAIL" in run.stdout, text[-3000:]
    assert "Traceback" not in text, text[-3000:]
    for needle in needles:
        assert re.search(needle, run.stdout), f"{needle!r} not in:\n{run.stdout}"


# ---- corruptions --------------------------------------------------------------------------------------------------------

def edit_json(path: Path, fn) -> None:
    data = json.loads(path.read_text())
    out = fn(data)
    path.write_text(json.dumps(data if out is None else out, indent=1))


def edit_cell(root: Path, column: str, row: int, delta: float, component: int | None = None) -> None:
    table = pq.read_table(root / DATA)
    field = table.schema.field(column)
    values = table.column(column).to_pylist()
    if component is None:
        values[row] += delta
    else:
        values[row][component] += delta
    table = table.set_column(table.schema.get_field_index(column), field, pa.array(values, type=field.type))
    pq.write_table(table, root / DATA)


def drop_frames(root: Path, episode: int, how_many: int) -> None:
    """Remove the last `how_many` frames of one episode, consistently: data rows, index column, episode lengths and ranges."""
    data = pq.read_table(root / DATA)
    eps = np.array(data.column("episode_index"))
    frames = np.array(data.column("frame_index"))
    last = frames[eps == episode].max()
    keep = ~((eps == episode) & (frames > last - how_many))
    data = data.filter(pa.array(keep))
    data = data.set_column(data.schema.get_field_index("index"), data.schema.field("index"),
                           pa.array(np.arange(data.num_rows), type=pa.int64()))
    pq.write_table(data, root / DATA)
    table = pq.read_table(root / EPISODES).to_pylist()
    start = 0
    for row in table:
        row["length"] -= how_many if row["episode_index"] == episode else 0
        row["dataset_from_index"], start = start, start + row["length"]
        row["dataset_to_index"] = start
    pq.write_table(pa.Table.from_pylist(table), root / EPISODES)
    edit_json(root / "meta/info.json", lambda d: d.update(total_frames=start))


def drop_episode(root: Path, episode: int) -> None:
    """Remove one whole episode from every file (data, episodes table, info, sidecar), renumbering the ones after it."""
    data = pq.read_table(root / DATA)
    eps = np.array(data.column("episode_index"))
    data = data.filter(pa.array(eps != episode))
    new_ep = np.array(data.column("episode_index"))
    new_ep = np.where(new_ep > episode, new_ep - 1, new_ep)
    data = data.set_column(data.schema.get_field_index("episode_index"), data.schema.field("episode_index"),
                           pa.array(new_ep, type=pa.int64()))
    data = data.set_column(data.schema.get_field_index("index"), data.schema.field("index"),
                           pa.array(np.arange(data.num_rows), type=pa.int64()))
    pq.write_table(data, root / DATA)
    rows = [r for r in pq.read_table(root / EPISODES).to_pylist() if r["episode_index"] != episode]
    start = 0
    for i, row in enumerate(rows):
        row["episode_index"] = i
        row["dataset_from_index"], start = start, start + row["length"]
        row["dataset_to_index"] = start
    pq.write_table(pa.Table.from_pylist(rows), root / EPISODES)
    edit_json(root / "meta/info.json", lambda d: d.update(total_episodes=len(rows), total_frames=start,
                                                          splits={"train": f"0:{len(rows)}"}))

    def drop_entry(side):
        side["episodes"] = [e for e in side["episodes"] if e["episode_index"] != episode]
        for i, e in enumerate(side["episodes"]):
            e["episode_index"] = i
    edit_json(root / "meta/rll_episodes.json", drop_entry)


# ---- the good export ----------------------------------------------------------------------------------------------------

def test_roundtrip_good_export_loads(good):
    run = run_check(good[2])
    assert run.returncode == 0, run.stdout + run.stderr[-2000:]
    assert "PASS" in run.stdout and "Traceback" not in run.stderr
    assert f"{N_EPISODES} episodes" in run.stdout


def test_roundtrip_float32_rounding_passes(good):
    """Float32 storage rounds every value a little; that must pass, and must be visibly present (not a vacuous pass)."""
    run = run_check(good[2])
    assert run.returncode == 0, run.stdout
    diffs = [float(x) for x in re.findall(r"max abs diff \S+ ([0-9.e+-]+)", run.stdout)]
    assert len(diffs) == 3 and all(0 < d < 1e-6 for d in diffs), run.stdout


def test_stats_match_lerobot_on_synthetic(good):
    run = run_check(good[2])
    assert run.returncode == 0, run.stdout
    assert "compute_episode_stats" in run.stdout and "aggregate_stats" in run.stdout


def test_roundtrip_accepts_the_dataset_folder_itself(good):
    assert run_check(good[2] / "dataset").returncode == 0


# ---- clause (b): episode count and order ---------------------------------------------------------------------------------

def test_roundtrip_dropped_episode(export):
    drop_episode(export / "dataset", 4)
    assert_fails(run_check(export), r"5 episodes.*6|source has 6")


def test_roundtrip_reordered_episodes(export):
    edit_json(export / "dataset/meta/rll_episodes.json", lambda d: d["episodes"].reverse())
    assert_fails(run_check(export), r"episode_0000\d\.npz")


def test_roundtrip_swapped_frame_blocks(export):
    """Episode 0 and 1's rows swapped in the data file (episode_index labels kept): the values no longer match the source."""
    data = pq.read_table(export / "dataset" / DATA)
    eps = np.array(data.column("episode_index"))
    order = np.concatenate([np.where(eps == 1)[0], np.where(eps == 0)[0], np.where(eps > 1)[0]])
    pq.write_table(data.take(pa.array(order)), export / "dataset" / DATA)
    assert_fails(run_check(export), r"episode 0: observation\.state")


# ---- clause (c): frames per episode --------------------------------------------------------------------------------------

def test_roundtrip_truncated_episode(export):
    drop_frames(export / "dataset", episode=2, how_many=1)
    assert_fails(run_check(export), r"episode 2.*(frames|length)")


# ---- clause (d): arrays within 1e-6 --------------------------------------------------------------------------------------

def test_roundtrip_changed_value_1e3(export):
    edit_cell(export / "dataset", "action", row=3, delta=1e-3, component=2)
    assert_fails(run_check(export), r"episode 0: action")


def test_roundtrip_changed_value_just_over_1e6(export):
    edit_cell(export / "dataset", "observation.state", row=50, delta=2e-6, component=0)
    assert_fails(run_check(export), r"observation\.state")


def test_roundtrip_changed_environment_state(export):
    edit_cell(export / "dataset", "observation.environment_state", row=7, delta=5e-3, component=6)
    assert_fails(run_check(export), r"observation\.environment_state")


# ---- clause (e): timestamps ----------------------------------------------------------------------------------------------

def test_roundtrip_changed_timestamp(export):
    edit_cell(export / "dataset", "timestamp", row=10, delta=0.01)
    assert_fails(run_check(export), r"timestamp")


# ---- clause (f): the sentence of each episode ----------------------------------------------------------------------------

def test_roundtrip_wrong_sentence(export):
    edit_json(export / "dataset/meta/rll_episodes.json", lambda d: d["episodes"][1].update(sentence="Put the cube on the marked spot."))
    assert_fails(run_check(export), r"sentence")


def test_roundtrip_tasks_table_edited(export):
    table = pq.read_table(export / "dataset/meta/tasks.parquet").to_pandas()
    table.index = ["Wave at the camera." if i == 0 else t for i, t in enumerate(table.index)]
    table.index.name = "task"
    pq.write_table(pa.Table.from_pandas(table, preserve_index=True), export / "dataset/meta/tasks.parquet")
    assert_fails(run_check(export), r"sentence|task")


# ---- clause (g): seed, source, SHA-256 against the source manifest -------------------------------------------------------

def test_roundtrip_sidecar_seed_changed(export):
    edit_json(export / "dataset/meta/rll_episodes.json", lambda d: d["episodes"][2].update(seed=999))
    assert_fails(run_check(export), r"seed")


def test_roundtrip_sidecar_hash_changed(export):
    edit_json(export / "dataset/meta/rll_episodes.json", lambda d: d["episodes"][0].update(sha256="0" * 64))
    assert_fails(run_check(export), r"sha256|SHA-256")


def test_roundtrip_source_changed_after_export(tmp_path):
    data, _, folder = build(tmp_path)
    path = data / "episode_00001.npz"
    path.write_bytes(path.read_bytes() + b"x")
    assert_fails(run_check(folder), r"episode_00001\.npz")


def test_roundtrip_sidecar_task_changed(export):
    edit_json(export / "dataset/meta/rll_episodes.json", lambda d: d["episodes"][3].update(task="place"))
    assert_fails(run_check(export), r"episode 3: task")


def test_roundtrip_sidecar_source_field_changed(export):
    edit_json(export / "dataset/meta/rll_episodes.json", lambda d: d["episodes"][1].update(source="human"))
    assert_fails(run_check(export), r"episode 1: source")


def test_roundtrip_source_manifest_changed_after_export(tmp_path):
    data, _, folder = build(tmp_path)
    edit_json(data / "manifest.json", lambda d: d.update(note="edited after the export"))
    assert_fails(run_check(folder), r"source manifest changed")


def test_roundtrip_tasks_json_changed_after_export(tmp_path):
    _, tasks, folder = build(tmp_path)
    edit_json(tasks, lambda d: d.update(note="edited after the export"))
    assert_fails(run_check(folder), r"tasks\.json changed")


# ---- stats ---------------------------------------------------------------------------------------------------------------

def test_roundtrip_aggregate_stats_edited(export):
    edit_json(export / "dataset/meta/stats.json", lambda d: d["action"]["mean"].__setitem__(0, d["action"]["mean"][0] + 0.01))
    assert_fails(run_check(export), r"stats.*action|action.*stats")


def test_roundtrip_episode_stats_edited(export):
    path = export / "dataset" / EPISODES
    rows = pq.read_table(path).to_pylist()
    rows[0]["stats/observation.state/std"][1] += 0.01
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert_fails(run_check(export), r"stats.*observation\.state.*episode 0|episode 0.*stats")


def test_roundtrip_info_total_frames_edited(export):
    edit_json(export / "dataset/meta/info.json", lambda d: d.update(total_frames=d["total_frames"] + 5))
    assert_fails(run_check(export), r"info\.json says \d+ frames")


def test_roundtrip_episodes_table_tasks_edited(export):
    path = export / "dataset" / EPISODES
    rows = pq.read_table(path).to_pylist()
    rows[0]["tasks"] = ["Wave at the camera."]
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert_fails(run_check(export), r"episode 0: .*episodes table")


# ---- malformed exports: FAIL and exit 1, never a traceback ---------------------------------------------------------------

def test_roundtrip_malformed_info_json(export):
    (export / "dataset/meta/info.json").write_text("{not json")
    assert_fails(run_check(export))


def test_roundtrip_missing_parquet(export):
    (export / "dataset" / DATA).unlink()
    assert_fails(run_check(export), r"no parquet file under data/")


def test_roundtrip_missing_tasks_table(export):
    (export / "dataset/meta/tasks.parquet").unlink()
    assert_fails(run_check(export), r"meta/tasks\.parquet is missing")


@pytest.mark.parametrize("content", ["not json {", "null", "[]", '{"episodes": null}', '{"episodes": [null], "source": {}}'])
def test_roundtrip_malformed_sidecar(export, content):
    (export / "dataset/meta/rll_episodes.json").write_text(content)
    assert_fails(run_check(export))


def test_roundtrip_not_a_folder(tmp_path):
    assert_fails(run_check(tmp_path / "nowhere"), r"nowhere")
