"""Replay a small fixed action array and cover the demonstration reader."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rll import sort_scene
from rll.seeds import SORT_DEMO_SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import replay_stored_actions

SEED = SORT_DEMO_SEEDS[0]


def write_demo(folder, actions, **metadata):
    entry = {"seed": SEED, "sentence": "Put the green cube in the left tray.", "file": "episode.npz"}
    entry.update(metadata)
    (folder / "tasks.json").write_text(json.dumps({"episodes": [entry]}))
    dataset = folder / "dataset"
    dataset.mkdir()
    np.savez(dataset / "episode.npz", joint_targets=actions)


def run(folder):
    return replay_stored_actions.main(["--demos", str(folder), "--episodes", "0"])


def test_both_precisions_read_success_from_the_simulator(tmp_path, monkeypatch, capsys):
    class CubeInTray(sort_scene.SortEnv):
        def reset(self, seed, tray=None):
            obs = super().reset(seed, tray=tray)
            target = sort_scene.TRAYS[tray]
            self.place_cube((*target.center_xy, target.floor_top + sort_scene.CUBE_HALF))
            return obs

    monkeypatch.setattr(sort_scene, "SortEnv", CubeInTray)
    write_demo(tmp_path, np.tile(sort_scene.SORT_HOME, (24, 1)))

    assert run(tmp_path) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        f"episode 0 seed {SEED} tray left float64: 24 stored steps, success True",
        f"episode 0 seed {SEED} tray left float32: 24 stored steps, success True",
        "PASS: every replay sorted the cube",
    ]
    assert captured.err == ""


def assert_clean_fail(folder, capsys):
    assert run(folder) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert len(captured.out.splitlines()) == 1
    assert captured.out.startswith("FAIL:")
    assert "Traceback" not in captured.out


def test_missing_demo_archive_reports_one_failure(tmp_path, capsys):
    entry = {"seed": SEED, "sentence": "Put the green cube in the left tray.", "file": "missing.npz"}
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [entry]}))
    assert_clean_fail(tmp_path, capsys)


def test_malformed_joint_targets_report_one_failure(tmp_path, capsys):
    write_demo(tmp_path, np.zeros((1, 5)))
    assert_clean_fail(tmp_path, capsys)


@pytest.mark.parametrize("metadata", [
    {"sentence": "Put the green cube in the unknown tray."},
    {"sentence": "Put a different cube in the left tray."},
    {"seed": -1},
    {"seed": 1.5},
    {"seed": "1"},
    {"seed": True},
])
def test_invalid_episode_metadata_reports_one_failure(tmp_path, capsys, metadata):
    write_demo(tmp_path, np.tile(sort_scene.SORT_HOME, (1, 1)), **metadata)
    assert_clean_fail(tmp_path, capsys)
