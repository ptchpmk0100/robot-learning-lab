import json
import shlex
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from rll.seeds import SORT_DEV_SEEDS
from rll.sort_scene import CUBE_HALF, TARGET_OBJECT, TRAYS, sentence_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package
from scripts import sort_wrong_sentence as wrong


class FakeEnv:
    action_bounds = (np.full(6, -1.0), np.full(6, 1.0))

    def reset(self, seed, tray):
        self.task = sentence_for(tray)
        self.ended = "none"
        self.joints = np.array([0, seed, 0, 0, 0, 0])
        return {"joint_pos": self.joints}

    def step(self, action):
        if action[0] >= 2:
            self.ended = list(TRAYS)[int(action[0]) - 2]
        return {"joint_pos": self.joints}

    def object_pose(self, name):
        assert name == TARGET_OBJECT
        if self.ended == "none":
            return np.array([10, 10, 0, 1, 0, 0, 0])
        tray = TRAYS[self.ended]
        return np.array([*tray.center_xy, tray.floor_top + CUBE_HALF, 1, 0, 0, 0])


@pytest.mark.parametrize("uses_sentence", [True, False])
def test_paired_score(monkeypatch, tmp_path, capsys, uses_sentence):
    seen = []
    env = FakeEnv()

    class FakePolicy:
        def __init__(self, command):
            assert command == ["fake"]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def reset(self, seed):
            self.seed = seed

        def __call__(self, obs):
            assert set(obs) == {"joint_pos", "sentence"}
            assert obs["joint_pos"][1] == self.seed
            sentences = [sentence_for(tray) for tray in TRAYS]
            seen.append((self.seed, env.task, obs["sentence"]))
            index = sentences.index(obs["sentence"]) if uses_sentence else self.seed - SORT_DEV_SEEDS[0]
            return np.full(6, index + 2)

    monkeypatch.setattr(wrong, "PipePolicy", FakePolicy)
    args = ["score", "--policy", "pipe:fake", "--seeds", "dev", "--n", str(len(TRAYS))]
    assert wrong.main(args, runs_dir=tmp_path, env_factory=lambda: env, max_steps=1) == 0
    (folder,) = tmp_path.iterdir()
    assert folder.name.endswith("-sort-wrong-sentence")
    result = json.loads((folder / "result.json").read_text())
    assert (folder / "output.txt").read_text() == capsys.readouterr().out
    assert "1/3 (33.3%)" in (folder / "output.txt").read_text()

    seeds = SORT_DEV_SEEDS[:len(TRAYS)]
    pairs = list(product(TRAYS, TRAYS, seeds))
    assert [(row["scene_tray"], row["asked"], row["seed"]) for row in result["episodes"]] == pairs
    assert seen == [(seed, sentence_for(scene), sentence_for(asked)) for scene, asked, seed in pairs]
    confusion = result["confusion"]
    for asked, row in confusion.items():
        expected = {ended: len(seeds) * len(TRAYS) * (ended == asked) if uses_sentence else len(TRAYS)
                    for ended in TRAYS}
        assert row == {**expected, "none": 0}
    assert sum(sum(row.values()) for row in confusion.values()) == result["n"] == len(pairs)
    assert result["none"] == 0
    assert result["obeyed"] + result["other"] == len(pairs)
    assert result["obeyed_rate"] == (1 if uses_sentence else result["chance_given_tray"])


def test_none_and_new_folders(tmp_path):
    args = ["score", "--policy", "do-nothing", "--seeds", "dev"]
    for _ in range(2):
        assert wrong.main(args, runs_dir=tmp_path, env_factory=FakeEnv, max_steps=1) == 0
    folders = list(tmp_path.iterdir())
    assert len(folders) == 2
    for folder in folders:
        result = json.loads((folder / "result.json").read_text())
        assert result["seeds"] == list(SORT_DEV_SEEDS[:30])
        assert result["none"] == result["n"] and result["obeyed"] == result["other"] == 0
        assert all(row["none"] == 30 * len(TRAYS) for row in result["confusion"].values())


@pytest.mark.parametrize("policy_index, count, exit_code", [(0, 1, 1), (1, 2, 0), (1, 3, 1)])
def test_null_limits(monkeypatch, tmp_path, capsys, policy_index, count, exit_code):
    def end(env, policy, seed, scene_tray, asked, max_steps):
        types = (wrong.HoldPolicy, wrong.RandomPolicy)
        if isinstance(policy, types[policy_index]) and seed in SORT_DEV_SEEDS[:count]:
            return "middle"
        return "none"

    monkeypatch.setattr(wrong, "_episode", end)
    args = ["score", "--policy", "do-nothing", "--seeds", "dev", "--n", "1"]
    assert wrong.main(args, runs_dir=tmp_path, env_factory=FakeEnv, max_steps=1) == exit_code
    if exit_code:
        (line,) = capsys.readouterr().out.splitlines()
        assert line.startswith("FAIL: ") and f"succeeded {count}/{len(SORT_DEV_SEEDS)}" in line
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("args", [
    ["--seeds", "held-out"], ["--n", "0"], ["--n", "101"], ["--n", "bad"], ["--unknown"],
    ["--policy", "unknown"], ["--policy", "pipe:'broken"], ["--policy", "pipe:"],
    ["--policy", "lerobot:/missing/checkpoint"], ["--policy", "expert"],
])
def test_invalid_arguments_fail_once_before_reset(args, tmp_path, capsys):
    def unexpected_env():
        pytest.fail("invalid arguments reached the environment")

    base = ["score", "--policy", "do-nothing", "--seeds", "dev"]
    assert wrong.main([*base, *args], runs_dir=tmp_path, env_factory=unexpected_env) == 1
    output = capsys.readouterr()
    (line,) = output.out.splitlines()
    assert line.startswith("FAIL: ") and not output.err
    assert list(tmp_path.iterdir()) == []


def test_malformed_pipe_executable_fails_once(tmp_path, capsys):
    executable = tmp_path / "broken policy"
    executable.write_bytes(b"\x00")
    executable.chmod(0o700)
    runs_dir = tmp_path / "runs"
    args = ["score", "--policy", f"pipe:{shlex.quote(str(executable))}", "--seeds", "dev", "--n", "1"]
    assert wrong.main(args, runs_dir=runs_dir, env_factory=FakeEnv, max_steps=1) == 1
    output = capsys.readouterr()
    (line,) = output.out.splitlines()
    assert line.startswith("FAIL: could not start the policy server") and not output.err
    assert not runs_dir.exists()
