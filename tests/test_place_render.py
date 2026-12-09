"""T2: stored place states rendered with their episode target marker."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from teleop_il.dataset import DatasetWriter, record_episode
from teleop_il.env import IMAGE_SIZE, POLICY_CAMERA, Env
from teleop_il.evaluation import HoldPolicy
from teleop_il.replay import read_images

from rll import place_render
from rll.place import PlaceEnv


def _one_step_episode(seed: int = 5000):
    return record_episode(PlaceEnv(), HoldPolicy(), seed, "expert", max_steps=1)


def _write_dataset(folder: Path, episodes) -> Path:
    writer = DatasetWriter(folder)
    for episode in episodes:
        writer.add(episode)
    writer.close({"task": "place"})
    return folder


def _render(data: Path, runs: Path) -> tuple[Path, np.ndarray]:
    assert place_render.main([str(data), "--runs-dir", str(runs)]) == 0
    (folder,) = runs.iterdir()
    return folder, read_images(folder, "episode_00000.npz")[0]


def _plain_image(episode) -> np.ndarray:
    env = Env()
    env.data.qpos[:] = episode.qpos[0]
    env.data.qvel[:] = episode.qvel[0]
    mujoco.mj_forward(env.model, env.data)
    renderer = mujoco.Renderer(env.model, *IMAGE_SIZE)
    try:
        renderer.update_scene(env.data, camera=POLICY_CAMERA)
        return renderer.render().copy()
    finally:
        renderer.close()


def _tree_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        digest.update(str(path.relative_to(folder)).encode())
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def test_stored_target_draws_a_marker_and_moving_only_the_target_moves_it(tmp_path):
    episode = _one_step_episode()
    first_data = _write_dataset(tmp_path / "first-data", [episode])
    first_folder, first = _render(first_data, tmp_path / "first-runs")

    moved_state = {**episode.initial_state, "target": np.array([0.30, -0.10])}
    moved_episode = dataclasses.replace(episode, initial_state=moved_state)
    moved_data = _write_dataset(tmp_path / "moved-data", [moved_episode])
    _, moved = _render(moved_data, tmp_path / "moved-runs")

    plain = _plain_image(episode)
    marker_pixels = np.max(np.abs(first.astype(int) - plain.astype(int)), axis=2) > 2
    assert marker_pixels.sum() > 10
    assert np.max(np.abs(first.astype(int) - moved.astype(int))[marker_pixels]) > 2
    assert first_folder.name.endswith("-place-images")


def test_first_rendered_frame_matches_what_the_closed_loop_sees(tmp_path):
    seed = 5001
    env = PlaceEnv()
    env.reset(seed)
    expected = env.render()
    episode = record_episode(PlaceEnv(), HoldPolicy(), seed, "expert", max_steps=1)
    data = _write_dataset(tmp_path / "data", [episode])

    _, actual = _render(data, tmp_path / "runs")

    assert np.max(np.abs(actual.astype(int) - expected.astype(int))) <= 2


def test_output_is_foundation_image_format_in_a_new_folder_and_source_is_unchanged(tmp_path):
    short = _one_step_episode(5002)
    longer = record_episode(PlaceEnv(), HoldPolicy(), 5003, "expert", max_steps=2)
    data = _write_dataset(tmp_path / "data", [short, longer])
    source_before = _tree_hash(data)

    folder, _ = _render(data, tmp_path / "runs")

    manifest = json.loads((folder / "images_manifest.json").read_text())
    assert manifest["camera"] == POLICY_CAMERA
    assert manifest["size"] == [96, 128]
    assert manifest["source_manifest_sha256"] == hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
    assert [entry["episode_file"] for entry in manifest["episodes"]] == ["episode_00000.npz", "episode_00001.npz"]
    first = read_images(folder, "episode_00000.npz")
    second = read_images(folder, "episode_00001.npz")
    assert first.shape == (1, 96, 128, 3) and first.dtype == np.uint8
    assert second.shape == (2, 96, 128, 3) and second.dtype == np.uint8
    assert _tree_hash(data) == source_before


def _assert_fails(argv, capsys) -> None:
    assert place_render.main(argv) == 1
    output = capsys.readouterr()
    assert "FAIL:" in output.out
    assert "Traceback" not in output.out + output.err


def test_missing_source_fails_loudly_without_a_traceback(tmp_path, capsys):
    _assert_fails([str(tmp_path / "missing"), "--runs-dir", str(tmp_path / "runs")], capsys)


@pytest.mark.parametrize("contents", ["", "{", "[]"])
def test_empty_or_malformed_source_manifest_fails_loudly_without_a_traceback(tmp_path, capsys, contents):
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(contents)
    _assert_fails([str(data), "--runs-dir", str(tmp_path / "runs")], capsys)


def test_source_manifest_with_no_episodes_fails_loudly_without_a_traceback(tmp_path, capsys):
    data = _write_dataset(tmp_path / "data", [])
    _assert_fails([str(data), "--runs-dir", str(tmp_path / "runs")], capsys)


@pytest.mark.parametrize("contents", [b"not an npz", b""])
def test_malformed_episode_file_fails_loudly_without_a_traceback(tmp_path, capsys, contents):
    data = _write_dataset(tmp_path / "data", [_one_step_episode()])
    episode_path = data / "episode_00000.npz"
    episode_path.write_bytes(contents)
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["episodes"][0]["sha256"] = hashlib.sha256(episode_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    _assert_fails([str(data), "--runs-dir", str(tmp_path / "runs")], capsys)


def test_dataset_without_a_stored_place_target_fails_loudly_without_a_traceback(tmp_path, capsys):
    episode = _one_step_episode()
    not_place = dataclasses.replace(episode, initial_state={k: v for k, v in episode.initial_state.items() if k != "target"})
    data = _write_dataset(tmp_path / "data", [not_place])
    _assert_fails([str(data), "--runs-dir", str(tmp_path / "runs")], capsys)


def test_pre_existing_output_is_not_overwritten_and_fails_loudly(tmp_path, capsys, monkeypatch):
    data = _write_dataset(tmp_path / "data", [_one_step_episode()])
    output = tmp_path / "already-there"
    output.mkdir()
    collision = output / "images_episode_00000.npz"
    collision.write_bytes(b"keep me")
    monkeypatch.setattr(place_render, "new_run_folder", lambda *_: output)

    _assert_fails([str(data), "--runs-dir", str(tmp_path / "runs")], capsys)
    assert collision.read_bytes() == b"keep me"
