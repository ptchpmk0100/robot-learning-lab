"""Check the initial sorting observation saved for the feed comparison."""

import sys
from pathlib import Path

import numpy as np

from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEMO_SEEDS
from rll.sort_scene import IMAGE_SIZE, SORT_HOME

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import feed_render_first


def run(output):
    return feed_render_first.main(["--seed", str(SORT_DEMO_SEEDS[0]), "--tray", "left", "--out", str(output)])


def test_saves_both_cameras_and_start_observation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    output = new_run_folder(tmp_path / "runs", "feed-render-first") / "first.npz"

    assert run(output) == 0
    assert capsys.readouterr().out.startswith(f"WROTE {output}:")
    with np.load(output) as frame:
        assert set(frame.files) == {"front", "wrist", "joint_pos", "sentence"}
        np.testing.assert_array_equal(frame["joint_pos"], SORT_HOME)
        assert frame["sentence"].item() == "Put the green cube in the left tray."
        for camera in ("front", "wrist"):
            assert frame[camera].shape == (*IMAGE_SIZE, 3)
            assert frame[camera].dtype == np.uint8
            assert np.ptp(frame[camera]) > 0
        assert not np.array_equal(frame["front"], frame["wrist"])


def test_rejects_missing_output_parent_with_one_failure(tmp_path, capsys):
    output = tmp_path / "missing" / "first.npz"

    assert run(output) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("FAIL:")
    assert len(captured.out.splitlines()) == 1
    assert captured.err == ""
    assert not output.parent.exists()
