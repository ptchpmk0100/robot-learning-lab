"""Sorting robustness with fake simulator state, images, and policies."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from rll.seeds import SORT_DEV_SEEDS, SORT_TUNE_SEEDS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sort_robustness.py"
SPEC = importlib.util.spec_from_file_location("sort_robustness", SCRIPT)
robustness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(robustness)

TARGET = robustness.TARGET_OBJECT
SOURCE = robustness.SOURCE_CENTER
DEV_ARGS = ("score", "--policy", "do-nothing", "--tray", "left", "--seeds", "dev")


class FakeSortEnv:
    starts: ClassVar = {
        TARGET: (0.138, -0.202),
        "red cube": (0.283, -0.202),
        "yellow cylinder": (0.168, -0.117),
        "orange cup": (0.225, -0.175),
        "blue block": (0.26, -0.129),
    }
    action_bounds = (np.full(6, -1.0), np.full(6, 1.0))

    def __init__(self):
        self._objects = {name: 7 * i for i, name in enumerate(self.starts)}
        geoms = ["cube", *list(self.starts)[1:], "source_floor", "arm"]
        self.model = SimpleNamespace(geom=lambda name: SimpleNamespace(id=geoms.index(name)))
        self.data = SimpleNamespace(qpos=np.zeros(7 * len(geoms)), ncon=0, contact=[])
        self.images = {camera: np.full((64, 64, 3), 127, dtype=np.uint8) for camera in robustness.CAMERAS}
        self.resets = []
        self.checked = []
        self.arm_blocks = lambda xy: False
        self.random_wins = 0
        self.hold_wins = 0
        self.expert_wins = 0

    def reset(self, seed, tray=None):
        self.seed = seed
        self.task = f"tray {tray}"
        self.resets.append((seed, tray))
        self.sorted = False
        self.data.contact = []
        self.data.ncon = 0
        for name, xy in self.starts.items():
            address = self._objects[name]
            self.data.qpos[address:address + 7] = [*xy, 0.024, 1, 0, 0, 0]
        return self._obs()

    def _obs(self):
        return {"joint_pos": np.zeros(6), "cube_pose": self.object_pose(TARGET)}

    def object_pose(self, name):
        address = self._objects[name]
        return self.data.qpos[address:address + 7].copy()

    def step(self, action):
        if np.all(action == 2):
            wins = self.expert_wins
        elif np.any(action):
            wins = self.random_wins
        else:
            wins = self.hold_wins
        block = SORT_TUNE_SEEDS if self.seed in SORT_TUNE_SEEDS else SORT_DEV_SEEDS
        self.sorted = self.seed in block[:wins]
        return self._obs()

    def success(self):
        return self.sorted

    def render(self, camera):
        return self.images[camera]

    def forward(self):
        xy = self.object_pose(TARGET)[:2]
        self.checked.append(xy)
        self.data.contact = [SimpleNamespace(geom1=0, geom2=6)] if self.arm_blocks(xy) else []
        self.data.ncon = len(self.data.contact)


@pytest.fixture
def env(monkeypatch):
    fake = FakeSortEnv()
    monkeypatch.setattr(robustness.mujoco, "mj_forward", lambda model, data: fake.forward())
    return fake


def test_none_preserves_reset_observation_and_images(env):
    plain = robustness.RobustSortEnv(env, "none")
    for seed in (SORT_DEV_SEEDS[0], SORT_DEV_SEEDS[-1]):
        expected = env.reset(seed, tray="middle")
        obs = plain.reset(seed, tray="middle")
        for key in expected:
            np.testing.assert_array_equal(obs[key], expected[key])
        for camera in robustness.CAMERAS:
            assert plain.render(camera) is env.images[camera]
    assert env.checked == []


def test_cube_shift_changes_pose_by_exact_distance_and_respects_walls(env):
    plain = robustness.RobustSortEnv(env, "none")
    shifted = robustness.RobustSortEnv(env, "cube-shift-10mm")
    endpoints = []
    for seed in (SORT_DEV_SEEDS[0], SORT_DEV_SEEDS[-1]):
        start = plain.reset(seed)["cube_pose"]
        end = shifted.reset(seed)["cube_pose"]
        endpoints.append(end)
        assert np.linalg.norm(end[:2] - start[:2]) == pytest.approx(0.010)
        assert np.all(np.abs(end[:2] - SOURCE) + robustness.CUBE_HALF < robustness.SOURCE_INNER)
        np.testing.assert_array_equal(end[2:], start[2:])
        np.testing.assert_array_equal(end, env.object_pose(TARGET))
        np.testing.assert_array_equal(end, shifted.reset(seed)["cube_pose"])
    assert not np.array_equal(*endpoints)


def test_cube_shift_skips_arm_contacts(env):
    shifted = robustness.RobustSortEnv(env, "cube-shift-10mm")
    seed = SORT_DEV_SEEDS[0]
    blocked = shifted.reset(seed)["cube_pose"][:2]
    env.checked.clear()
    env.arm_blocks = lambda xy: np.array_equal(blocked, xy)
    end = shifted.reset(seed)["cube_pose"][:2]
    np.testing.assert_array_equal(env.checked[0], blocked)
    assert not np.array_equal(end, blocked)
    assert env.data.ncon == 0


def test_cube_shift_spans_both_horizontal_extremes_around_plain_start(env):
    env.starts = {**env.starts, TARGET: (0.18, -0.19)}
    shifted = robustness.RobustSortEnv(env, "cube-shift-10mm")
    seed = SORT_DEV_SEEDS[0]
    start = env.reset(seed)["cube_pose"][:2]
    for angle, offset in ((0.0, 0.010), (np.pi, -0.010)):
        env.reset(seed)
        rng = SimpleNamespace(uniform=lambda low, high, size, angle=angle: np.full(size, angle))
        shifted._shift_cube(rng)
        np.testing.assert_allclose(env.object_pose(TARGET)[:2], start + [offset, 0])


def test_camera_noise_changes_both_images_and_preserves_simulator_observation(env):
    noisy = robustness.RobustSortEnv(env, "camera-noise")
    plain = robustness.RobustSortEnv(env, "none")
    endpoints = []
    for seed in (SORT_DEV_SEEDS[0], SORT_DEV_SEEDS[-1]):
        expected = plain.reset(seed)["cube_pose"]
        frames = {camera: plain.render(camera).copy() for camera in robustness.CAMERAS}
        np.testing.assert_array_equal(noisy.reset(seed)["cube_pose"], expected)
        images = {camera: noisy.render(camera) for camera in robustness.CAMERAS}
        endpoints.append(images)
        for camera, image in images.items():
            delta = image.astype(int) - frames[camera]
            assert image.dtype == np.uint8 and image.shape == frames[camera].shape
            assert delta.min() < 0 < delta.max()
            assert np.std(delta) == pytest.approx(5, abs=0.15)
            np.testing.assert_array_equal(env.images[camera], frames[camera])
        assert not np.array_equal(images["front"], images["wrist"])
        noisy.reset(seed)
        for camera in reversed(robustness.CAMERAS):
            np.testing.assert_array_equal(noisy.render(camera), images[camera])
    for camera in robustness.CAMERAS:
        assert not np.array_equal(endpoints[0][camera], endpoints[1][camera])
    assert not env.checked


def test_camera_noise_clips_at_both_ends_of_uint8_range(env):
    env.images["front"][:] = [0, 255, 127]
    noisy = robustness.RobustSortEnv(env, "camera-noise")
    noisy.reset(SORT_DEV_SEEDS[0])
    image = noisy.render("front")
    assert image[:, :, 0].min() == 0 and image[:, :, 0].max() < 32
    assert image[:, :, 1].max() == 255 and image[:, :, 1].min() > 223


def test_distractor_layout_changes_with_seed_and_avoids_objects_and_walls(env):
    moved = robustness.RobustSortEnv(env, "distractors-moved")
    endpoints = []
    for seed in (SORT_DEV_SEEDS[0], SORT_DEV_SEEDS[-1]):
        env.reset(seed)
        defaults = {name: env.object_pose(name) for name in env.starts}
        moved.reset(seed)
        poses = {name: env.object_pose(name) for name in env.starts}
        endpoints.append(poses)
        moved.reset(seed)
        for name, pose in poses.items():
            np.testing.assert_array_equal(env.object_pose(name), pose)
            np.testing.assert_array_equal(pose[2:], defaults[name][2:])
            if name in robustness.MOVED_OBJECTS:
                radius = robustness.RADII[name]
                assert np.linalg.norm(pose[:2] - defaults[name][:2]) >= 0.010
                assert np.all(np.abs(pose[:2] - SOURCE) + radius <= robustness.SOURCE_INNER)
                for other, other_pose in poses.items():
                    if other != name:
                        assert np.linalg.norm(pose[:2] - other_pose[:2]) > radius + robustness.RADII[other]
            else:
                np.testing.assert_array_equal(pose, defaults[name])
    for name in robustness.MOVED_OBJECTS:
        assert not np.array_equal(endpoints[0][name], endpoints[1][name])


def test_distractor_can_move_to_either_end_of_its_placement_range(env):
    moved = robustness.RobustSortEnv(env, "distractors-moved")
    seed = SORT_DEV_SEEDS[0]
    start = np.array(env.starts["red cube"])
    for side, y in ((-1, -0.141), (1, -0.180)):
        env.reset(seed)

        def candidate(low, high, size, side=side, y=y):
            return np.broadcast_to([(low if side < 0 else high)[0], y], size)

        moved._move_distractor("red cube", SimpleNamespace(uniform=candidate))
        xy = env.object_pose("red cube")[:2]
        assert side * (xy[0] - SOURCE[0]) == pytest.approx(
            robustness.SOURCE_INNER[0] - robustness.RADII["red cube"]
        )
        assert not np.array_equal(xy, start)


@pytest.fixture
def score(monkeypatch, env, tmp_path):
    run_episode = robustness.sort_harness.run_episode

    def single_step(env, policy, seed, tray, **kwargs):
        return run_episode(env, policy, seed, tray, max_steps=1, **kwargs)

    monkeypatch.setattr(robustness.sort_harness, "run_episode", single_step)

    def run(*args):
        return robustness.main([*args, "--runs-dir", str(tmp_path)], env_factory=lambda: env)

    return run


def test_scores_all_conditions_on_same_dev_seeds_and_writes_one_table(score, env, tmp_path, capsys):
    env.random_wins = 2
    assert score(*DEV_ARGS) == 0
    (folder,) = tmp_path.iterdir()
    assert folder.name.endswith("-sort-robustness")
    path = folder / "result.json"
    data = json.loads(path.read_text())
    assert data["seeds"] == list(SORT_DEV_SEEDS) and data["seed_block"] == "dev"
    assert [row["condition"] for row in data["rows"]] == list(robustness.CONDITIONS)
    assert all(row["successes"] == 0 and row["null"] == {"do_nothing": 0, "random": 2} for row in data["rows"])
    assert env.resets == [(seed, "left") for seed in SORT_DEV_SEEDS] * (3 * len(robustness.CONDITIONS))
    out = capsys.readouterr().out
    assert out == (folder / "table.txt").read_text() + f"PASS: {folder}\n"
    assert len(out.splitlines()) == len(robustness.CONDITIONS) + 2
    assert robustness.main(["check", str(path)]) == 0
    assert score(*DEV_ARGS, "--condition", "none") == 0
    assert len(list(tmp_path.iterdir())) == 2


def test_pipe_policy_receives_noisy_images_and_its_status_does_not_count(score, monkeypatch, env, tmp_path):
    instances = []

    class CameraPolicy:
        needs_image = True

        def __init__(self, command):
            self.command = command
            self.last_reply = {"ok": True, "success": True}
            self.closed = False
            self.calls = 0
            instances.append(self)

        def reset(self, seed):
            assert seed in SORT_DEV_SEEDS

        def __call__(self, obs):
            assert set(obs) == {"joint_pos", "sentence", "images"}
            assert set(obs["images"]) == set(robustness.CAMERAS)
            for camera, image in obs["images"].items():
                assert not np.array_equal(image, env.images[camera])
            self.calls += 1
            return np.full(6, 2)

        def close(self):
            self.closed = True

    monkeypatch.setattr(robustness.sort_harness, "PipePolicy", CameraPolicy)
    env.expert_wins = 7
    assert score("score", "--policy", "pipe:fake", "--tray", "right", "--seeds", "dev",
                 "--condition", "camera-noise") == 0
    (folder,) = tmp_path.iterdir()
    (row,) = json.loads((folder / "result.json").read_text())["rows"]
    assert row["condition"] == "camera-noise" and row["successes"] == 7
    (policy,) = instances
    assert policy.calls == len(SORT_DEV_SEEDS) and policy.closed
    assert "CUDA_VISIBLE_DEVICES=" in policy.command


@pytest.mark.parametrize(("hold", "random"), [(1, 0), (0, 3)])
def test_bad_nulls_fail_the_score(score, env, tmp_path, capsys, hold, random):
    env.hold_wins, env.random_wins = hold, random
    assert score(*DEV_ARGS, "--condition", "none") == 1
    (folder,) = tmp_path.iterdir()
    assert not json.loads((folder / "result.json").read_text())["passed"]
    assert sum(line.startswith("FAIL:") for line in capsys.readouterr().out.splitlines()) == 1


@pytest.mark.parametrize(("wins", "random", "status"), [(4, 0, 0), (3, 0, 1), (5, 1, 1)])
def test_check_expert_gate_on_five_fake_tune_seeds(score, env, monkeypatch, tmp_path, wins, random, status):
    seeds = SORT_TUNE_SEEDS[:5]
    monkeypatch.setattr(robustness, "SORT_TUNE_SEEDS", seeds)
    expert_poses = []

    class FakeExpert:
        def __init__(self, *, reactive):
            assert reactive

        def __call__(self, obs):
            expert_poses.append(obs["cube_pose"])
            return np.full(6, 2)

    monkeypatch.setattr(robustness, "SortExpert", FakeExpert)
    env.expert_wins, env.random_wins = wins, random
    assert score("check-expert", "--tray", "middle") == status
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert result["seeds"] == list(seeds) and result["seed_block"] == "tune"
    assert result["passed"] is (status == 0)
    assert env.resets == [(seed, "middle") for seed in seeds] * 3
    assert len(expert_poses) == 5
    for pose in expert_poses:
        assert np.linalg.norm(pose[:2] - env.starts[TARGET]) == pytest.approx(0.010)


@pytest.mark.parametrize("args", [
    (), (*DEV_ARGS, "--bad"), (*DEV_ARGS, "--seed", "dev"), (*DEV_ARGS, "--tray", "top"),
    (*DEV_ARGS, "--condition", "missing"), (*DEV_ARGS, "--condition", "none", "--condition", "none"),
    (*DEV_ARGS[:-1], "held-out"), (*DEV_ARGS[:-1], "tune"), (*DEV_ARGS, "--policy", "expert"),
    (*DEV_ARGS, "--policy", "missing"), (*DEV_ARGS, "--policy", "lerobot-cuda:/tmp"),
    ("check-expert", "--seeds", "dev"),
])
def test_bad_arguments_print_one_fail_and_never_start_scoring(args, capsys):
    def bad_env():
        pytest.fail("invalid arguments must not start an environment")

    assert robustness.main(args, env_factory=bad_env) == 1
    out = capsys.readouterr()
    (line,) = out.out.splitlines()
    assert line.startswith("FAIL: ") and not out.err


@pytest.mark.parametrize("malformed", [b"{", b"[]", b'{"seed_block":"dev","policy":null}', b"\xff"])
def test_malformed_result_prints_one_fail_line(tmp_path, capsys, malformed):
    path = tmp_path / "result.json"
    path.write_bytes(malformed)
    assert robustness.main(["check", str(path)]) == 1
    out = capsys.readouterr()
    (line,) = out.out.splitlines()
    assert line.startswith(f"FAIL: {path}: ") and not out.err
