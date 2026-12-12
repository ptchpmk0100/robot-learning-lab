import importlib.util
import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from teleop_il.dataset import DatasetWriter, Episode

from rll.seeds import HUMAN_SORT_SEEDS
from rll.sort_scene import CUBE_HALF, TRAYS, SortEnv

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "human_demo_video.py"
_SPEC = importlib.util.spec_from_file_location("human_demo_video", _SCRIPT)
video = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(video)


@pytest.fixture(scope="module")
def episodes():
    env = SortEnv()
    seed = HUMAN_SORT_SEEDS[0]
    env.reset(seed)
    home = env.snapshot()
    targets = np.tile(home["ctrl"], (2, 1))
    targets[-1, 0] += 0.12
    kept = Episode(
        seed=seed, source="human+assist", success=True, flagged=True, assist_fired=1,
        initial_state=home, time=np.array([0.0, 0.05]), qpos=np.tile(home["qpos"], (2, 1)),
        qvel=np.tile(home["qvel"], (2, 1)), joint_targets=targets, cube_pose=np.tile(env.cube_pose(), (2, 1)),
        tracking_lost=np.zeros(2, dtype=bool), assist_active=np.array([True, False]),
    )
    tray = TRAYS[env.target_tray]
    env.place_cube([*tray.center_xy, tray.floor_top + CUBE_HALF])
    for _ in range(40):
        env.step(home["ctrl"])
    assert env.success() and env.is_sorted()
    ready = {**env.snapshot(), "succeeded": False, "hold_steps": env._hold_needed - 2}
    return kept, replace(kept, initial_state=ready, success=False)


def _dataset(tmp_path, *episodes):
    folder = tmp_path / "dataset"
    writer = DatasetWriter(folder)
    for episode in episodes:
        writer.add(episode)
    writer.close({"task": "sort"})
    return folder


def _assert_fails(tmp_path, capsys, folder, selection, message):
    assert video.main([str(folder), "--episodes", selection]) == 1
    captured = capsys.readouterr()
    (line,) = captured.err.splitlines()
    assert line.startswith("FAIL: ") and message in line
    assert not (tmp_path / "runs").exists()
    return captured.out


@pytest.mark.parametrize("manifest", ["{", "[]"])
def test_bad_dataset(tmp_path, monkeypatch, capsys, manifest):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "dataset"
    data.mkdir()
    (data / "manifest.json").write_text(manifest)
    assert not _assert_fails(tmp_path, capsys, data, "0", str(data))


def test_malformed_snapshot(tmp_path, monkeypatch, capsys, episodes):
    monkeypatch.chdir(tmp_path)
    kept = episodes[0]
    invalid = replace(kept, initial_state={**kept.initial_state, "qpos": np.array([0.0])})
    folder = _dataset(tmp_path, invalid)
    assert not _assert_fails(tmp_path, capsys, folder, "0", "invalid initial qpos")


@pytest.mark.parametrize(("selection", "message"), [
    ("2", "out of range"), ("-1,0", "--episodes"), ("zero", "comma-separated"), ("0,0", "duplicate"),
])
def test_bad_index(tmp_path, monkeypatch, capsys, episodes, selection, message):
    monkeypatch.chdir(tmp_path)
    folder = _dataset(tmp_path, *episodes)
    assert not _assert_fails(tmp_path, capsys, folder, selection, message)


def test_all_unsorted_exits_without_opening_encoder(tmp_path, monkeypatch, capsys, episodes):
    monkeypatch.chdir(tmp_path)
    kept = episodes[0]
    # Even a latched simulator success must be accompanied by a currently sorted cube.
    kept = replace(kept, initial_state={**kept.initial_state, "succeeded": True})
    folder = _dataset(tmp_path, kept)
    monkeypatch.setattr(video.subprocess, "Popen", lambda *a, **kw: pytest.fail("encoder opened"))
    assert _assert_fails(tmp_path, capsys, folder, "0", "no selected human episode") == (
        "episode 0: skipped (cube did not end sorted on replay)\n"
    )


def test_captions_include_task_step_assist_and_final_result():
    task = "Put the green cube in the right tray."
    lines = [(caption, color) for _, caption, color in video._captions(task, 1, 2, True, None)]
    assert [caption for caption, _ in lines] == [
        "Human teleoperation (webcam hand tracking), replayed from the recorded episode",
        task, "Step 1/2", "gripper assist",
    ]
    assert lines[-1][1] == video.GREEN
    for sorted_cube, expected in [(True, "Cube sorted"), (False, "Cube not sorted")]:
        captions = [caption for _, caption, _ in video._captions(task, 2, 2, False, sorted_cube)]
        assert captions[1:] == [task, "Step 2/2", expected]


def test_video_renders_two_frames_of_the_flagged_sorted_episode(tmp_path, monkeypatch, capsys, episodes):
    monkeypatch.chdir(tmp_path)
    folder = _dataset(tmp_path, *episodes)
    commands, raw = [], []

    class Encoder(io.BytesIO):
        def close(self):
            if not self.closed:
                raw.append(self.getvalue())
            super().close()

    class EncoderProcess:
        def __init__(self, command, *, stdin):
            commands.append(command)
            self.path = Path(command[-1])
            assert stdin == video.subprocess.PIPE
            self.stdin = Encoder()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stdin.close()

        def wait(self):
            self.path.write_bytes(b"encoded")
            return 0

    monkeypatch.setattr(video.subprocess, "Popen", EncoderProcess)
    assert video.main([str(folder), "--episodes", "0,1", "--fps", "12", "--out-name", "take.mp4"]) == 0
    captured = capsys.readouterr()
    assert "episode 0: skipped (cube did not end sorted on replay)" in captured.out
    assert not captured.err
    (run,) = (tmp_path / "runs").iterdir()
    assert run.name.endswith("-human-demo-video")
    path = Path("runs") / run.name / "take.mp4"
    assert captured.out.splitlines()[-1] == str(path)
    assert commands == [[
        "ffmpeg", "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{video.WIDTH}x{video.HEIGHT}", "-r", "12", "-i", "-", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-threads", "2", "-f", "mp4", str(path.with_suffix(".mp4.part")),
    ]]
    assert {file.name for file in run.iterdir()} == {"take.mp4", "episode_00001-first.png", "episode_00001-last.png"}
    frames = []
    for boundary in ("first", "last"):
        with Image.open(run / f"episode_00001-{boundary}.png") as png:
            frame = np.array(png)
        assert frame.shape == (video.HEIGHT, video.WIDTH, 3)
        assert frame[video.CAPTION_HEIGHT:, :video.MAIN_WIDTH, 0].std() > 10
        right = frame[video.CAPTION_HEIGHT:, video.MAIN_WIDTH:]
        assert all(pane[:, :, 0].std() > 10 for pane in np.split(right, 3))
        frames.append(frame)
    assert np.any(frames[0][video.CAPTION_HEIGHT:] != frames[1][video.CAPTION_HEIGHT:])
    first_assist, last_assist = [frame[:video.CAPTION_HEIGHT, 600:800] for frame in frames]
    assert np.any(np.all(first_assist == video.GREEN, axis=2))
    assert not np.any(np.all(last_assist == video.GREEN, axis=2))
    assert raw == [frames[0].tobytes() + frames[1].tobytes()]
