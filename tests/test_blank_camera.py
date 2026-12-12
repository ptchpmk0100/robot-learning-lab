import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rll import sort_harness
from rll.seeds import SORT_DEV_SEEDS, SORT_TUNE_SEEDS
from rll.sort_scene import CAMERAS, CUBE_HALF, IMAGE_SIZE, TRAYS, sentence_for

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "blank_camera.py"
SPEC = importlib.util.spec_from_file_location("blank_camera", SCRIPT)
blank_camera = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(blank_camera)

SEEDS = {"dev": SORT_DEV_SEEDS[:2], "tune": SORT_TUNE_SEEDS[:2]}
FRAME_SHAPE = (*IMAGE_SIZE, 3)


class FakeEnv:
    action_bounds = (np.full(6, -1.0), np.full(6, 1.0))

    def __init__(self):
        self.frames = []
        self.actions = []

    def reset(self, seed, tray):
        self.seed, self.tray, self.steps = seed, tray, 0
        self.task = sentence_for(tray)
        self.moved = False
        return {"joint_pos": np.zeros(6), "privileged": tray}

    def render(self, camera):
        level = {"front": 37, "wrist": 91}[camera] + self.steps
        frame = np.full(FRAME_SHAPE, level, dtype=np.uint8)
        self.frames.append((frame, level))
        return frame

    def step(self, action):
        self.actions.append((self.seed, self.tray, tuple(action)))
        self.moved = bool(np.all(action == 2.0))
        self.steps += 1
        return {"joint_pos": np.full(6, self.steps), "privileged": self.tray}

    def success(self):
        return self.moved and self.seed == SORT_TUNE_SEEDS[0] and self.steps == 2

    def object_pose(self, name):
        tray = TRAYS[self.tray]
        x, y = tray.center_xy if self.moved else (0.0, 0.0)
        return np.array([x, y, tray.floor_top + CUBE_HALF, 1, 0, 0, 0])


@pytest.fixture
def fake_policy(monkeypatch):
    instances = []

    class Recorder:
        needs_image = True

        def __init__(self, command):
            instances.append(self)
            self.seen = []
            self.resets = []
            self.last_reply = {}
            self.closed = False

        def reset(self, seed):
            self.resets.append(seed)

        def __call__(self, obs):
            self.seen.append(obs)
            return np.full(6, 2.0)

        def close(self):
            self.closed = True

    monkeypatch.setattr(sort_harness, "PipePolicy", Recorder)
    return instances


@pytest.fixture(autouse=True)
def isolate_runs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def run_blank(env, *args, seed_blocks=SEEDS):
    return blank_camera.main(
        ["--policy", "pipe:fake", "--tray", "left", "--seeds", "tune", *args],
        seed_blocks=seed_blocks, env_factory=lambda: env, max_steps=3,
    )


def read_result(folder):
    return json.loads((folder / "result.json").read_text())


def test_score_subcommand_accepts_null_policy_on_right_tray():
    args = ["score", "--policy", "do-nothing", "--tray", "right", "--seeds", "dev"]
    assert blank_camera.main(args, seed_blocks=SEEDS, env_factory=FakeEnv, max_steps=1) == 0
    (folder,) = Path("runs").iterdir()
    result = read_result(folder)
    assert result["policy"] == "do-nothing"
    (row,) = result["trays"]
    assert (row["tray"], row["successes"], row["n"]) == ("right", 0, len(SEEDS["dev"]))


@pytest.mark.parametrize(("condition", "camera", "replacement"), [
    ("none", "both", None),
    ("black", "front", 0),
    ("black", "wrist", 0),
    ("black", "both", 0),
    ("gray", "front", 128),
    ("gray", "wrist", 128),
    ("gray", "both", 128),
    ("gray", "wrist", ".png"),
    ("gray", "both", ".npy"),
])
def test_blanking_changes_only_selected_policy_images(fake_policy, condition, camera, replacement):
    env = FakeEnv()
    args = ["--condition", condition, "--camera", camera]
    if isinstance(replacement, str):
        mean = np.empty(FRAME_SHAPE, dtype=np.uint8)
        mean[:] = (23, 53, 89)
        mean[:, : IMAGE_SIZE[1] // 2] += 5
        path = Path("mean" + replacement)
        if replacement == ".png":
            Image.fromarray(mean).save(path)
        else:
            np.save(path, mean.astype(float) + 0.2)
        args += ["--mean-image", str(path)]
        replacement = mean

    assert run_blank(env, *args) == 0
    (folder,) = Path("runs").iterdir()
    assert folder.name.endswith("-blank-camera")
    result = read_result(folder)
    assert (result["condition"], result["camera"], result["seed_block"]) == (condition, camera, "tune")
    assert result["seeds"] == list(SEEDS["tune"])
    assert result["passed"] is True
    (row,) = result["trays"]
    assert row["successes"] == 1
    assert row["null"] == {"n": 2, "do_nothing": 0, "random": 0}
    assert f"{condition}\t{camera}\tleft\t1/2\t0/2\t0/2" in (folder / "table.txt").read_text()

    plain_env = FakeEnv()
    assert sort_harness.main(
        ["score", "--policy", "pipe:fake", "--tray", "left", "--seeds", "tune", "--runs-dir", "plain"],
        seed_blocks=SEEDS, env_factory=lambda: plain_env, max_steps=3,
    ) == 0
    (plain_folder,) = Path("plain").iterdir()
    (plain_row,) = read_result(plain_folder)["trays"]
    for key in ("tray", "sentence", "n", "successes", "ci", "episodes", "null"):
        assert row[key] == plain_row[key]
    assert env.actions == plain_env.actions

    ablated_policy, plain_policy = fake_policy
    assert ablated_policy.closed and plain_policy.closed
    assert ablated_policy.resets == plain_policy.resets == [SEEDS["tune"][0], *SEEDS["tune"]]
    assert len(ablated_policy.seen) == len(plain_policy.seen) == 5
    for seen, original in zip(ablated_policy.seen, plain_policy.seen, strict=True):
        assert seen.keys() == original.keys() == {"joint_pos", "sentence", "images"}
        np.testing.assert_array_equal(seen["joint_pos"], original["joint_pos"])
        assert seen["sentence"] == original["sentence"]
        assert tuple(seen["images"]) == tuple(original["images"]) == CAMERAS
        for name, pixels in seen["images"].items():
            assert pixels.dtype == np.uint8 and pixels.shape == FRAME_SHAPE
            expected = replacement if condition != "none" and camera in (name, "both") else original["images"][name]
            np.testing.assert_array_equal(pixels, expected)
    for frame, level in env.frames:
        np.testing.assert_array_equal(frame, level)


@pytest.mark.parametrize("args", [
    [],
    ["--policy", "random", "--nonsense"],
    ["--policy", "random", "--camera"],
    ["--policy", "random", "--camera", "back"],
    ["--policy", "random", "--condition", "white"],
    ["--policy", "random", "--tray", "upper"],
    ["--policy", "random", "--seeds", "held-out"],
    ["--policy", "random", "--seeds", "list:9900"],
    ["--policy", "random", "--checkpoint", "label"],
    ["--policy", "invalid"],
    ["--policy", "pipe:"],
    ["--policy", "pipe:'"],
    ["--policy", "lerobot:missing"],
    ["--policy", "expert", "--seeds", "dev"],
    ["--policy", "random", "--condition", "black", "--mean-image", "unused.png"],
])
def test_bad_arguments_print_one_fail_before_scoring(args, capsys):
    assert blank_camera.main(args, env_factory=lambda: pytest.fail("opened environment")) == 1
    output = capsys.readouterr()
    (line,) = output.out.splitlines()
    assert line.startswith("FAIL: ") and not output.err
    assert not Path("runs").exists()


def test_held_out_is_refused_at_the_command_line():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--policy", "pipe:fake", "--seeds", "held-out"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1 and not result.stderr
    (line,) = result.stdout.splitlines()
    assert line.startswith("FAIL: ") and "held-out" in line
    assert not Path("runs").exists()


@pytest.mark.parametrize("name", ["malformed.npy", "malformed.png", "wrong-shape.npy", "missing.png"])
def test_unreadable_mean_image_prints_one_fail_before_scoring(name, capsys):
    path = Path(name)
    if name.startswith("malformed"):
        path.write_bytes(b"bad image")
    elif name.startswith("wrong"):
        np.save(path, np.zeros((2, 2)))
    args = ["--policy", "pipe:fake", "--condition", "gray", "--mean-image", str(path)]
    assert blank_camera.main(args, env_factory=lambda: pytest.fail("opened environment")) == 1
    output = capsys.readouterr()
    (line,) = output.out.splitlines()
    assert line.startswith(f"FAIL: --mean-image {name!r}:") and not output.err
    assert not Path("runs").exists()


@pytest.mark.parametrize(("hold", "random", "status"), [(0, 2, 0), (0, 3, 1), (1, 0, 1)])
def test_null_limits_are_enforced_on_the_full_seed_block(fake_policy, hold, random, status):
    class NullEnv(FakeEnv):
        def render(self, camera):
            return np.zeros((1, 1, 3), dtype=np.uint8)

        def step(self, action):
            self.last_action = action
            return super().step(action)

        def success(self):
            if np.all(self.last_action == 0):
                return self.seed in SORT_TUNE_SEEDS[:hold]
            if np.all(np.abs(self.last_action) <= 1):
                return self.seed in SORT_TUNE_SEEDS[:random]
            return super().success()

    assert run_blank(NullEnv(), "--condition", "black", seed_blocks={"tune": SORT_TUNE_SEEDS}) == status
    (folder,) = Path("runs").iterdir()
    result = read_result(folder)
    assert result["trays"][0]["null"] == {"n": len(SORT_TUNE_SEEDS), "do_nothing": hold, "random": random}
    assert result["passed"] == (status == 0)
    assert bool(result["null_problems"]) == (status != 0)


def test_repeated_runs_get_distinct_folders(fake_policy):
    assert run_blank(FakeEnv()) == 0
    (first,) = Path("runs").iterdir()
    original = (first / "result.json").read_bytes()
    assert run_blank(FakeEnv(), "--condition", "black") == 0
    (second,) = set(Path("runs").iterdir()) - {first}
    assert (first / "result.json").read_bytes() == original
    assert read_result(second)["condition"] == "black"


def test_default_seed_block_is_dev(fake_policy):
    assert blank_camera.main(
        ["--policy", "pipe:fake", "--tray", "left"], seed_blocks=SEEDS, env_factory=FakeEnv, max_steps=3,
    ) == 0
    (folder,) = Path("runs").iterdir()
    result = read_result(folder)
    assert result["seed_block"] == "dev"
    assert result["seeds"] == list(SEEDS["dev"])
