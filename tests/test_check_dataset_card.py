"""S1/A1c: tools/check_dataset_card.py compares every number in docs/DATASET.md with the export folders it describes.

The exports under runs/ are gitignored, so each test builds a tiny export in a temporary folder (the same files the
exporter writes: parquet data, info.json, tasks.parquet, rll_episodes.json, and the K1 tasks.json the sidecar names)."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

TOOL = Path(__file__).resolve().parent.parent / "tools" / "check_dataset_card.py"
spec = importlib.util.spec_from_file_location("check_dataset_card", TOOL)
cdc = importlib.util.module_from_spec(spec)
sys.modules["check_dataset_card"] = cdc
spec.loader.exec_module(cdc)

SENTENCES = ["Lift the green cube off the table.", "Pick up the green cube and lift it."]


def _png(h: int, w: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def make_export(root: Path, name="20260101T000000Z-lerobot-export", *, task="lift", source="human+assist",
                seeds=(600, 603), episodes=2, frames=4, fps=20, image=(5, 6), sentences=SENTENCES) -> Path:
    """A consistent tiny export: `episodes` episodes of `frames` frames, one seed per episode from seeds[0]."""
    folder = root / name
    (folder / "dataset" / "data" / "chunk-000").mkdir(parents=True)
    (folder / "dataset" / "meta").mkdir(parents=True)
    n = episodes * frames
    ep = np.repeat(np.arange(episodes), frames)
    table = {
        "observation.state": pa.array([[0.0] * 6] * n, pa.list_(pa.float32(), 6)),
        "observation.environment_state": pa.array([[0.0] * 7] * n, pa.list_(pa.float32(), 7)),
        "action": pa.array([[0.0] * 6] * n, pa.list_(pa.float32(), 6)),
        "timestamp": pa.array(np.tile(np.arange(frames) / fps, episodes), pa.float32()),
        "frame_index": pa.array(np.tile(np.arange(frames), episodes), pa.int64()),
        "episode_index": pa.array(ep, pa.int64()),
        "index": pa.array(np.arange(n), pa.int64()),
        "task_index": pa.array(ep % len(sentences), pa.int64()),
    }
    if image:
        table["observation.images.policy"] = pa.array(
            [{"bytes": _png(*image), "path": None}] * n,
            pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
    pq.write_table(pa.table(table), folder / "dataset" / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"task_index": range(len(sentences))}, index=pd.Index(sentences, name="task")).to_parquet(
        folder / "dataset" / "meta" / "tasks.parquet")
    features = {"observation.state": {"dtype": "float32", "shape": [6]}, "action": {"dtype": "float32", "shape": [6]}}
    if image:
        features["observation.images.policy"] = {"dtype": "image", "shape": [*image, 3]}
    (folder / "dataset" / "meta" / "info.json").write_text(json.dumps(
        {"codebase_version": "v3.0", "fps": fps, "total_episodes": episodes, "total_frames": n, "features": features}))
    seed_list = [seeds[0] + i * (seeds[1] - seeds[0]) // max(episodes - 1, 1) for i in range(episodes)]
    tasks_json = root / f"{name}-tasks.json"
    tasks_json.write_text(json.dumps({"episodes": [{"seed": s, "task": task} for s in seed_list]}))
    source_folder = root / f"{name}-source"
    source_folder.mkdir()
    manifest = source_folder / "manifest.json"
    manifest.write_text(json.dumps({
        "task": task,
        "episodes": [{"file": f"episode_{i:05d}.npz", "seed": s, "source": source}
                     for i, s in enumerate(seed_list)],
    }))
    (folder / "dataset" / "meta" / "rll_episodes.json").write_text(json.dumps({
        "source": {
            "folder": str(source_folder),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "tasks_json": str(tasks_json),
            "tasks_json_sha256": hashlib.sha256(tasks_json.read_bytes()).hexdigest(),
        },
        "episodes": [{"episode_index": i, "file": f"episode_{i:05d}.npz", "seed": s, "source": source,
                      "task": task, "sentence": sentences[i % len(sentences)]}
                     for i, s in enumerate(seed_list)]}))
    return folder


def make_card(path: Path, folder: Path, *, task="lift", provenance="human+assist", episodes=2, frames=8, fps=20,
              state=6, action=6, image="5x6x3", seeds="600-603", sentences=SENTENCES) -> Path:
    rows = "\n".join(f"| {task} | {s} |" for s in sentences)
    path.write_text(f"""# Card

<!-- card-facts -->
| export | task | provenance | episodes | frames | fps | state dim | action dim | image | seeds |
|---|---|---|---|---|---|---|---|---|---|
| `{folder.name}` | {task} | {provenance} | {episodes} | {frames} | {fps} | {state} | {action} | {image} | {seeds} |
<!-- /card-facts -->

<!-- card-sentences -->
| task | sentence |
|---|---|
{rows}
<!-- /card-sentences -->
""")
    return path


@pytest.fixture
def good(tmp_path):
    folder = make_export(tmp_path)
    return folder, make_card(tmp_path / "DATASET.md", folder)


def run(card, *folders):
    return subprocess.run([sys.executable, str(TOOL), str(card), *map(str, folders)], check=False, capture_output=True, text=True)


def test_a_card_that_matches_its_export_passes_and_prints_the_fields(good):
    folder, card = good
    r = run(card, folder)
    assert r.returncode == 0, r.stdout + r.stderr
    for field in ("episodes", "frames", "fps", "state dim", "action dim", "image", "seeds", "provenance", "sentences"):
        assert field in r.stdout
    assert "PASS" in r.stdout


@pytest.mark.parametrize("field,value", [
    ("episodes", 3), ("frames", 9), ("fps", 30), ("state", 7), ("action", 5), ("image", "5x6x4"), ("seeds", "600-604"),
    ("provenance", "expert"), ("task", "place")])
def test_a_hand_edited_number_makes_it_fail(tmp_path, field, value):
    folder = make_export(tmp_path)
    card = make_card(tmp_path / "DATASET.md", folder, **{field: value})
    r = run(card, folder)
    assert r.returncode == 1, r.stdout
    assert "FAIL" in r.stdout and "Traceback" not in r.stdout + r.stderr


def test_a_sentence_added_or_removed_in_the_card_fails(tmp_path):
    folder = make_export(tmp_path)
    for sentences in (SENTENCES[:1], [*SENTENCES, "Throw the cube."], [SENTENCES[0], "Lift the cube."]):
        card = make_card(tmp_path / "DATASET.md", folder, sentences=sentences)
        assert run(card, folder).returncode == 1


def test_an_export_with_no_card_row_fails(tmp_path):
    folder = make_export(tmp_path)
    other = make_export(tmp_path, "20260102T000000Z-lerobot-export")
    card = make_card(tmp_path / "DATASET.md", folder)
    r = run(card, folder, other)
    assert r.returncode == 1 and "no row" in r.stdout


def test_a_card_row_with_no_export_given_fails(tmp_path):
    folder = make_export(tmp_path)
    other = make_export(tmp_path, "20260102T000000Z-lerobot-export")
    card = make_card(tmp_path / "DATASET.md", other)
    r = run(card, folder)
    assert r.returncode == 1 and "no row" in r.stdout


def test_an_export_that_disagrees_with_itself_fails_even_if_the_card_matches_one_source(tmp_path):
    folder = make_export(tmp_path)
    info = folder / "dataset" / "meta" / "info.json"
    d = json.loads(info.read_text())
    d["total_frames"] = 9                       # the card says 8, the parquet has 8, info.json says 9
    info.write_text(json.dumps(d))
    r = run(make_card(tmp_path / "DATASET.md", folder), folder)
    assert r.returncode == 1 and "info.json" in r.stdout


def test_seeds_must_agree_between_the_sidecar_and_the_k1_file(tmp_path):
    folder = make_export(tmp_path)
    meta = folder / "dataset" / "meta" / "rll_episodes.json"
    d = json.loads(meta.read_text())
    d["episodes"][1]["seed"] = 700
    meta.write_text(json.dumps(d))
    assert run(make_card(tmp_path / "DATASET.md", folder), folder).returncode == 1


def test_demo_seeds_at_or_above_10000_fail(tmp_path):
    folder = make_export(tmp_path, seeds=(10_000, 10_003))
    r = run(make_card(tmp_path / "DATASET.md", folder, seeds="10000-10003"), folder)
    assert r.returncode == 1 and "10000" in r.stdout


def test_an_export_without_images_matches_a_card_that_says_none(tmp_path):
    folder = make_export(tmp_path, image=None)
    assert run(make_card(tmp_path / "DATASET.md", folder, image="none"), folder).returncode == 0
    assert run(make_card(tmp_path / "DATASET.md", folder, image="5x6x3"), folder).returncode == 1


# --- malformed files: FAIL and exit 1, never a traceback -------------------------------------------------------

def _assert_fails_cleanly(r):
    assert r.returncode == 1, r.stdout + r.stderr
    assert "FAIL" in r.stdout and "Traceback" not in r.stdout + r.stderr


def test_missing_card(tmp_path):
    folder = make_export(tmp_path)
    _assert_fails_cleanly(run(tmp_path / "nope.md", folder))


def test_card_without_the_marked_tables(tmp_path):
    folder = make_export(tmp_path)
    card = tmp_path / "DATASET.md"
    card.write_text("# Card\n\nno tables here\n")
    _assert_fails_cleanly(run(card, folder))


def test_card_row_with_a_non_number(tmp_path):
    folder = make_export(tmp_path)
    _assert_fails_cleanly(run(make_card(tmp_path / "DATASET.md", folder, episodes="many"), folder))


def test_card_row_with_the_wrong_number_of_cells(tmp_path):
    folder = make_export(tmp_path)
    card = make_card(tmp_path / "DATASET.md", folder)
    card.write_text(card.read_text().replace(f"| `{folder.name}` | lift |", f"| `{folder.name}` |"))
    _assert_fails_cleanly(run(card, folder))


def test_missing_export_folder(tmp_path):
    folder = make_export(tmp_path)
    card = make_card(tmp_path / "DATASET.md", folder)
    _assert_fails_cleanly(run(card, tmp_path / "gone"))


@pytest.mark.parametrize("relative", [
    "dataset/meta/info.json", "dataset/meta/tasks.parquet", "dataset/meta/rll_episodes.json",
    "dataset/data/chunk-000/file-000.parquet"])
@pytest.mark.parametrize("damage", ["missing", "garbage"])
def test_damaged_export_files(tmp_path, relative, damage):
    folder = make_export(tmp_path)
    card = make_card(tmp_path / "DATASET.md", folder)
    target = folder / relative
    if damage == "missing":
        target.unlink()
    else:
        target.write_bytes(b"{not valid")
    _assert_fails_cleanly(run(card, folder))


@pytest.mark.parametrize("content", ["[]", "null", '{"episodes": 5}', '{"episodes": [1, 2]}', '{"episodes": [{}]}'])
def test_damaged_reference_files_the_sidecar_points_to(tmp_path, content):
    folder = make_export(tmp_path)
    (tmp_path / f"{folder.name}-tasks.json").write_text(content)
    _assert_fails_cleanly(run(make_card(tmp_path / "DATASET.md", folder), folder))


def test_sidecar_naming_a_missing_k1_file(tmp_path):
    folder = make_export(tmp_path)
    (tmp_path / f"{folder.name}-tasks.json").unlink()
    _assert_fails_cleanly(run(make_card(tmp_path / "DATASET.md", folder), folder))


@pytest.mark.parametrize("content", ["[]", "null", '{"episodes": 5}', '{"episodes": [3]}', '{"episodes": [{"seed": "x"}]}',
                                     '{"source": []}', '{"source": {"tasks_json": 5}, "episodes": []}'])
def test_sidecar_with_wrong_shapes(tmp_path, content):
    folder = make_export(tmp_path)
    (folder / "dataset" / "meta" / "rll_episodes.json").write_text(content)
    _assert_fails_cleanly(run(make_card(tmp_path / "DATASET.md", folder), folder))


def test_info_json_with_wrong_types(tmp_path):
    folder = make_export(tmp_path)
    (folder / "dataset" / "meta" / "info.json").write_text(json.dumps({"fps": "fast", "features": []}))
    _assert_fails_cleanly(run(make_card(tmp_path / "DATASET.md", folder), folder))


def test_undecodable_image_bytes(tmp_path):
    folder = make_export(tmp_path)
    path = folder / "dataset" / "data" / "chunk-000" / "file-000.parquet"
    t = pq.read_table(path)
    bad = pa.array([{"bytes": b"not a png", "path": None}] * t.num_rows,
                   pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
    idx = t.schema.get_field_index("observation.images.policy")
    pq.write_table(t.set_column(idx, "observation.images.policy", bad), path)
    _assert_fails_cleanly(run(make_card(tmp_path / "DATASET.md", folder), folder))


def test_reported_malformed_cases_fail_cleanly(tmp_path):
    cases = ("tasks_index_text", "k1_empty_episodes", "first_state_null", "empty_data")
    for case in cases:
        folder = make_export(tmp_path / case)
        card = make_card(tmp_path / case / "DATASET.md", folder)
        if case == "tasks_index_text":
            path = folder / "dataset/meta/tasks.parquet"
            tasks = pd.read_parquet(path)
            tasks["task_index"] = tasks["task_index"].astype(str) + "x"
            tasks.to_parquet(path)
        elif case == "k1_empty_episodes":
            (tmp_path / case / f"{folder.name}-tasks.json").write_text('{"episodes": []}')
        else:
            path = folder / "dataset/data/chunk-000/file-000.parquet"
            table = pq.read_table(path)
            if case == "first_state_null":
                index = table.schema.get_field_index("observation.state")
                values = table.column(index).to_pylist()
                values[0] = None
                table = table.set_column(index, table.schema.field(index), pa.array(values, type=table.schema.field(index).type))
            else:
                table = table.slice(0, 0)
            pq.write_table(table, path)
        _assert_fails_cleanly(run(card, folder))


def test_provenance_and_task_are_checked_against_the_source_manifest(tmp_path):
    folder = make_export(tmp_path)
    sidecar_path = folder / "dataset/meta/rll_episodes.json"
    sidecar = json.loads(sidecar_path.read_text())
    for episode in sidecar["episodes"]:
        episode["source"] = "expert"
        episode["task"] = "place"
    sidecar_path.write_text(json.dumps(sidecar))
    card = make_card(tmp_path / "DATASET.md", folder, provenance="expert", task="place", sentences=SENTENCES)
    _assert_fails_cleanly(run(card, folder))


@pytest.mark.parametrize("which", ["tasks_json", "manifest"])
def test_stored_source_hashes_are_checked(tmp_path, which):
    folder = make_export(tmp_path)
    sidecar = json.loads((folder / "dataset/meta/rll_episodes.json").read_text())
    path = Path(sidecar["source"]["tasks_json"]) if which == "tasks_json" else Path(sidecar["source"]["folder"]) / "manifest.json"
    path.write_text(path.read_text() + "\n")
    _assert_fails_cleanly(run(make_card(tmp_path / "DATASET.md", folder), folder))


def test_a_non_text_task_in_the_source_manifest_fails_cleanly(tmp_path):
    folder = make_export(tmp_path)
    sidecar = json.loads((folder / "dataset/meta/rll_episodes.json").read_text())
    manifest_path = Path(sidecar["source"]["folder"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["task"] = 7
    manifest_path.write_text(json.dumps(manifest))
    sidecar["source"]["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (folder / "dataset/meta/rll_episodes.json").write_text(json.dumps(sidecar))
    _assert_fails_cleanly(run(make_card(tmp_path / "DATASET.md", folder), folder))


def test_the_committed_card_parses_without_any_export_folder():
    card = Path(__file__).resolve().parent.parent / "docs" / "DATASET.md"
    if not card.exists():
        pytest.skip("docs/DATASET.md not written yet")
    rows, sentences = cdc.read_card(card)
    assert rows and sentences


def test_sentences_listed_under_the_export_name_are_used_instead_of_the_task_list(tmp_path):
    """A held-out paraphrase export has two sentences; the card lists them under the export's folder name."""
    two = SENTENCES[:1]
    folder = make_export(tmp_path, sentences=two + ["Grasp the green cube and hold it up."])
    card = make_card(tmp_path / "DATASET.md", folder, sentences=SENTENCES)      # the task list has a different set
    assert run(card, folder).returncode == 1
    text = card.read_text().replace("<!-- /card-sentences -->",
                                    f"| {folder.name} | {two[0]} |\n| {folder.name} | Grasp the green cube and hold it up. |\n<!-- /card-sentences -->")
    card.write_text(text)
    r = run(card, folder)
    assert r.returncode == 0, r.stdout


def test_an_export_keyed_sentence_list_that_differs_fails(tmp_path):
    folder = make_export(tmp_path)
    card = make_card(tmp_path / "DATASET.md", folder)
    card.write_text(card.read_text().replace("<!-- /card-sentences -->", f"| {folder.name} | Something else. |\n<!-- /card-sentences -->"))
    assert run(card, folder).returncode == 1
