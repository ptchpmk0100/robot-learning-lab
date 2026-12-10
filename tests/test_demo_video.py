"""Watchable, full-resolution videos rendered from stored demonstration states."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import pytest
from teleop_il.dataset import DatasetWriter, record_episode
from teleop_il.env import Env
from teleop_il.evaluation import HoldPolicy

from rll.place import PlaceEnv


def _camera(azimuth: float = 135.0) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = azimuth
    camera.elevation = -25.0
    camera.distance = 0.8
    camera.lookat[:] = [0.2, 0.0, 0.05]
    return camera


def _episode(env, seed: int, source: str = "expert"):
    return record_episode(env, HoldPolicy(), seed, source, max_steps=1)


def _dataset(folder: Path, episodes) -> Path:
    writer = DatasetWriter(folder)
    for episode in episodes:
        writer.add(episode)
    writer.close()
    return folder


def _tree_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        digest.update(str(path.relative_to(folder)).encode())
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _probe(path: Path) -> dict:
    done = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_read_frames,r_frame_rate", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(done.stdout)["streams"][0]


def test_public_renderer_uses_stored_states_native_size_and_free_camera():
    from rll.demo_video import render_state_frames

    env = Env()
    env.reset(5000)
    states = [(env.data.qpos.copy(), env.data.qvel.copy())]

    first = render_state_frames(env.model, _camera(135), states, size=(160, 120))
    moved = render_state_frames(env.model, _camera(45), states, size=(160, 120))

    assert first.shape == (1, 120, 160, 3)
    assert first.dtype == np.uint8
    assert np.max(np.abs(first.astype(int) - moved.astype(int))) > 10


def test_cli_writes_lift_and_place_clips_scene_and_manifest_without_mutating_source(tmp_path, capsys):
    from rll import demo_video

    lift = _episode(Env(), 5000, "human")
    place = _episode(PlaceEnv(), 5001, "human+assist")
    data = _dataset(tmp_path / "data", [lift, place])
    before = _tree_hash(data)

    assert demo_video.main([
        str(data), "--episodes", "0,1", "--size", "160x120", "--runs-dir", str(tmp_path / "runs"),
    ]) == 0

    output = capsys.readouterr().out
    assert output.count("episode=") == 2
    assert output.strip().splitlines()[-1].startswith("PASS: wrote 2 clips to ")
    (folder,) = (tmp_path / "runs").iterdir()
    assert (folder / "scene.png").is_file()
    metadata = json.loads((folder / "videos.json").read_text())
    assert metadata["dataset"] == str(data)
    assert metadata["size"] == [160, 120]
    assert metadata["fps"] == 20
    assert metadata["camera"] == {
        "azimuth": 135.0, "elevation": -25.0, "distance": 0.8, "lookat": [0.2, 0.0, 0.05],
    }
    assert metadata["clips"] == [
        {"file": "episode_00000.mp4", "episode": 0, "seed": 5000, "source": "human", "success": False,
         "task": "lift", "steps": 1},
        {"file": "episode_00001.mp4", "episode": 1, "seed": 5001, "source": "human+assist", "success": False,
         "task": "place", "steps": 1},
    ]
    for name in ("episode_00000.mp4", "episode_00001.mp4"):
        assert _probe(folder / name) == {
            "width": 160, "height": 120, "r_frame_rate": "20/1", "nb_read_frames": "21",
        }
    assert _tree_hash(data) == before


def test_place_marker_is_blue_and_moves_with_the_episode_target():
    from rll.demo_video import render_state_frames

    env = PlaceEnv()
    env.reset(5002)
    states = [(env.data.qpos.copy(), env.data.qvel.copy())]
    left = render_state_frames(env.model, _camera(), states, target=np.array([0.18, -0.10]), size=(320, 240))[0]
    right = render_state_frames(env.model, _camera(), states, target=np.array([0.29, 0.10]), size=(320, 240))[0]
    left_int, right_int = left.astype(int), right.astype(int)
    left_blue = (left_int[:, :, 2] > left_int[:, :, 0] + 30) & (left_int[:, :, 2] > left_int[:, :, 1] + 30)
    right_blue = (right_int[:, :, 2] > right_int[:, :, 0] + 30) & (right_int[:, :, 2] > right_int[:, :, 1] + 30)

    assert left_blue.sum() > 20
    assert right_blue.sum() > 20
    assert np.count_nonzero(left_blue ^ right_blue) > 20
    assert not np.allclose(np.argwhere(left_blue).mean(axis=0), np.argwhere(right_blue).mean(axis=0), atol=3)


def _assert_fails_without_output(argv, runs: Path, capsys) -> None:
    from rll import demo_video

    assert demo_video.main(argv) == 1
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1
    assert captured.out.startswith("FAIL: ")
    assert "Traceback" not in captured.out + captured.err
    assert not runs.exists()


@pytest.mark.parametrize("episodes", ["1", "0,0", "zero"])
def test_bad_episode_selection_fails_before_making_a_run_folder(tmp_path, capsys, episodes):
    data = _dataset(tmp_path / "data", [_episode(Env(), 5003)])
    runs = tmp_path / "runs"
    _assert_fails_without_output(
        [str(data), "--episodes", episodes, "--runs-dir", str(runs)], runs, capsys,
    )


def test_odd_size_fails_before_making_a_run_folder(tmp_path, capsys):
    data = _dataset(tmp_path / "data", [_episode(Env(), 5004)])
    runs = tmp_path / "runs"
    _assert_fails_without_output(
        [str(data), "--episodes", "0", "--size", "161x120", "--runs-dir", str(runs)], runs, capsys,
    )


def test_bad_target_shape_fails_before_making_a_run_folder(tmp_path, capsys):
    episode = _episode(PlaceEnv(), 5005)
    episode = dataclasses.replace(
        episode, initial_state={**episode.initial_state, "target": np.array([0.2, 0.0, 0.1])},
    )
    data = _dataset(tmp_path / "data", [episode])
    runs = tmp_path / "runs"
    _assert_fails_without_output(
        [str(data), "--episodes", "0", "--runs-dir", str(runs)], runs, capsys,
    )


def test_missing_dataset_folder_fails_without_a_traceback_or_run_folder(tmp_path, capsys):
    runs = tmp_path / "runs"
    _assert_fails_without_output(
        [str(tmp_path / "missing"), "--episodes", "0", "--runs-dir", str(runs)], runs, capsys,
    )


def test_corrupt_manifest_fails_without_a_traceback_or_run_folder(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text("{")
    runs = tmp_path / "runs"
    _assert_fails_without_output(
        [str(data), "--episodes", "0", "--runs-dir", str(runs)], runs, capsys,
    )


def test_two_invocations_make_two_new_run_folders(tmp_path):
    from rll import demo_video

    data = _dataset(tmp_path / "data", [_episode(Env(), 5006)])
    runs = tmp_path / "runs"
    argv = [str(data), "--episodes", "0", "--size", "64x48", "--runs-dir", str(runs)]

    assert demo_video.main(argv) == 0
    assert demo_video.main(argv) == 0

    folders = list(runs.iterdir())
    assert len(folders) == 2
    assert folders[0] != folders[1]
    assert all(folder.name.endswith("-demo-video") for folder in folders)
