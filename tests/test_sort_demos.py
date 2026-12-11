"""Sorting demonstration recorder contract."""
import json

import numpy as np
from teleop_il.dataset import read_dataset

from rll.sort_demos import main
from rll.sort_scene import TRAYS, sentence_for


class _Data:
    def __init__(self):
        self.time = 0.0
        self.qpos = np.zeros(13)
        self.qvel = np.zeros(12)


class FakeEnv:
    def __init__(self):
        self.data = _Data()
        self.good = False

    def reset(self, seed, tray=None):
        self.data.time = 0.0
        self.data.qpos[:] = seed
        self.good = seed % 2 == 0
        self.tray = tray
        self.pose = np.array([*TRAYS[tray].center_xy, 0.02, 1.0, 0.0, 0.0, 0.0])
        return {"cube_pose": self.pose.copy(),
                "target_tray": tray, "task": sentence_for(tray), "joint_pos": np.zeros(6)}

    def snapshot(self):
        return {"time": 0.0, "hold_steps": 0, "succeeded": False,
                "qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy(),
                "ctrl": np.zeros(6), "qacc_warmstart": np.zeros(12)}

    def step(self, action):
        self.data.time += 0.05
        self.data.qpos[:6] = action
        return {"cube_pose": self.pose.copy(),
                "target_tray": self.tray, "task": sentence_for(self.tray), "joint_pos": action}

    def success(self):
        return self.good and self.data.time >= 0.05


class FakeExpert:
    def reset(self):
        pass

    def __call__(self, obs):
        return np.full(6, obs["joint_pos"][0] + 1.0)


def test_records_only_successes_balanced_and_keeps_pre_action_rows(tmp_path):
    code = main(["--per-tray", "1", "--runs-dir", str(tmp_path)], seeds=range(9400, 9410),
                env_factory=FakeEnv, expert_factory=FakeExpert, max_steps=2)
    assert code == 0
    (folder,) = tmp_path.iterdir()
    data = read_dataset(folder / "dataset")
    assert len(data.episodes) == 3 and all(e.success for e in data.episodes)
    assert [e.seed for e in data.episodes] == [9400, 9402, 9404]
    assert all(np.all(e.qpos[0, :6] == e.seed) and np.all(e.joint_targets[0] == 1) for e in data.episodes)
    tasks = json.loads((folder / "tasks.json").read_text())
    assert [e["sentence"] for e in tasks["episodes"]] == [sentence_for(t) for t in TRAYS]
    for path in (folder / "dataset").glob("*.npz"):
        with np.load(path, allow_pickle=False) as archive:
            assert "task" not in archive.files and "target_tray" not in archive.files


def test_fails_loudly_when_successes_exhaust_the_seed_block(tmp_path, capsys):
    assert main(["--per-tray", "1", "--runs-dir", str(tmp_path)], seeds=(9401, 9403),
                env_factory=FakeEnv, expert_factory=FakeExpert, max_steps=1) == 1
    assert "FAIL" in capsys.readouterr().out
