import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rll import sort_harness
from rll.seeds import SORT_DEMO_SEEDS, SORT_DEV_SEEDS, SORT_HELD_OUT_SEEDS
from rll.sort_scene import CUBE_HALF, IMAGE_SIZE, TARGET_OBJECT, TRAYS, sentence_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import closed_loop_from_state as diagnostic

SOURCE_POSE = [0.2, -0.15, CUBE_HALF, 1, 0, 0, 0]
DEMO_ACTIONS = np.repeat(np.arange(1, 4, dtype=float)[:, None], 6, axis=1)


class FakeEnv:
    action_bounds = np.full(6, -1.0), np.full(6, 1.0)
    model = object()

    def __init__(self):
        self.data = SimpleNamespace(qpos=np.zeros(13), qvel=np.zeros(12))
        self.resets = []
        self.visited = []

    def reset(self, seed, tray):
        self.resets.append((seed, tray))
        self.tray, self.task = tray, sentence_for(tray)
        self.data.qpos[:] = [*np.zeros(6), *SOURCE_POSE]
        self.data.qvel[:] = 0
        self.sequence_ok, self.sorted = True, False
        return self._obs()

    def _obs(self):
        return {"joint_pos": self.data.qpos[:6].copy(), "cube_pose": self.data.qpos[6:].copy()}

    def render(self, camera):
        return np.full((*IMAGE_SIZE, 3), sort_harness.CAMERAS.index(camera), dtype=np.uint8)

    def step(self, action):
        joints = self.data.qpos[:6]
        self.visited.append((joints.copy(), self.data.qvel.copy(), self.object_pose(TARGET_OBJECT), action.copy()))
        self.sequence_ok &= np.array_equal(action, joints + 1) and np.array_equal(joints, self.data.qvel[:6])
        joints[:] = action
        self.data.qvel[:6] = action
        if self.sequence_ok and np.array_equal(action, DEMO_ACTIONS[-1]):
            tray = TRAYS[self.tray]
            self.data.qpos[6:] = [*tray.center_xy, tray.floor_top + CUBE_HALF, 1, 0, 0, 0]
            self.sorted = True
        return self._obs()

    def success(self):
        return self.sorted

    def object_pose(self, name):
        assert name == TARGET_OBJECT
        return self.data.qpos[6:].copy()


class DemoPolicy:
    def __init__(self, start):
        self.start = start

    def reset(self):
        self.actions = iter(DEMO_ACTIONS[self.start:])

    def __call__(self, obs):
        assert set(obs) == {"joint_pos", "sentence"}
        return next(self.actions)


@pytest.fixture
def demos(tmp_path, monkeypatch):
    forwarded = []

    def forward(model, data):
        assert model is FakeEnv.model
        forwarded.append((data.qpos.copy(), data.qvel.copy()))

    monkeypatch.setattr(diagnostic, "mujoco", SimpleNamespace(mj_forward=forward))
    folder = tmp_path / "demos"
    dataset = folder / "dataset"
    dataset.mkdir(parents=True)
    entries = []
    for seed, tray in zip(SORT_DEMO_SEEDS, ("left", "right")):
        filename = f"{seed}.npz"
        qpos = np.tile([*np.zeros(6), *SOURCE_POSE], (len(DEMO_ACTIONS), 1))
        qpos[1:, :6] = DEMO_ACTIONS[:-1]
        qpos[1:, 6] += 0.01
        qvel = np.zeros((len(qpos), 12))
        qvel[:, :6] = qpos[:, :6]
        qvel[1:, -1] = 0.25
        path = dataset / filename
        np.savez(path, seed=seed, qpos=qpos, qvel=qvel, joint_targets=DEMO_ACTIONS)
        entries.append({"seed": seed, "file": filename, "sentence": sentence_for(tray),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (folder / "tasks.json").write_text(json.dumps({"episodes": entries}))
    return folder, forwarded


def test_stored_actions_sort_from_a_restored_state(demos):
    folder, forwarded = demos
    env = FakeEnv()
    demo, = diagnostic._read_demos(folder, [1], [1], env)
    row, = diagnostic._episodes(env, DemoPolicy(1), [demo], [1], max_steps=9)
    assert row == {"episode": 1, "seed": SORT_DEMO_SEEDS[1], "tray": "right", "start": 1,
                   "success": True, "sorted_step": 3, "ended": "right", "steps": 2, "max_joint_distance": 0.0}
    assert env.resets == [(SORT_DEMO_SEEDS[1], "right")]
    (qpos, qvel), = forwarded
    np.testing.assert_array_equal(qpos, demo.qpos[1])
    np.testing.assert_array_equal(qvel, demo.qvel[1])
    np.testing.assert_array_equal(env.visited[0][1], qvel)
    np.testing.assert_array_equal(env.visited[0][2], qpos[6:])
    np.testing.assert_array_equal([step[-1] for step in env.visited], DEMO_ACTIONS[1:])


def test_start_zero_matches_an_ordinary_episode(demos):
    folder, forwarded = demos
    env, ordinary = FakeEnv(), FakeEnv()
    demo, = diagnostic._read_demos(folder, [0], [0], env)
    row, = diagnostic._episodes(env, DemoPolicy(0), [demo], [0], max_steps=8)
    success, ended, calls = sort_harness.run_episode(ordinary, DemoPolicy(0), demo.seed, demo.tray, max_steps=8)
    assert (row["success"], row["ended"], row["sorted_step"]) == (success, ended, len(calls))
    assert success and env.resets == ordinary.resets and not forwarded
    for observed, expected in zip(env.visited, ordinary.visited, strict=True):
        for array, expected_array in zip(observed, expected, strict=True):
            np.testing.assert_array_equal(array, expected_array)


def test_do_nothing_uses_every_start_and_writes_a_new_diagnosis(demos, tmp_path, capsys):
    folder, forwarded = demos
    runs = tmp_path / "runs"
    argv = ["--policy", "do-nothing", "--demos", str(folder), "--episodes", "0,1", "--starts", "2,0,1",
            "--max-steps", "5"]
    for _ in range(2):
        assert diagnostic.main(argv, runs_dir=runs, env_factory=FakeEnv) == 1
    assert len(list(runs.iterdir())) == 2
    out = capsys.readouterr()
    assert out.err == "" and out.out.splitlines().count("DIAGNOSIS: not a score") == 2
    assert "FAIL:" not in out.out
    for run in runs.iterdir():
        assert run.name.endswith("-closed-loop-from-state")
        result = json.loads((run / "result.json").read_text())
        assert result["null_checks"] == {"n": 6, "do_nothing": 0, "random": 0}
        assert result["null_problems"] == []
        assert result["first_successful_start"] == {"0": None, "1": None}
        assert [(row["episode"], row["start"]) for row in result["rows"]] == [
            (episode, start) for episode in (0, 1) for start in (2, 0, 1)]
        assert [row["max_joint_distance"] for row in result["rows"]] == [0, 2, 1, 0, 2, 1]
        assert all(not row["success"] and row["steps"] == 5 and row["sorted_step"] is None and row["ended"] == "none"
                   for row in result["rows"])
        output = (run / "output.txt").read_text()
        assert "Null checks: do-nothing 0/6, random 0/6" in output
        assert output in out.out
    assert len(forwarded) == 16


@pytest.mark.parametrize("device,kind", [("cpu", "lerobot"), ("cuda", "lerobot-cuda")])
def test_checkpoint_uses_the_harness_server_and_keeps_running_after_demo_ends(demos, tmp_path, monkeypatch, device, kind):
    folder, _ = demos
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"type": "smolvla", "chunk_size": 50}')
    fake_server = Path(__file__).with_name("fake_policy_server.py")
    original_server_command = sort_harness.server_command

    def server_command(actual_kind, path, execution):
        assert (actual_kind, path, execution) == (kind, str(checkpoint), {"n_action_steps": 50})
        command = original_server_command(actual_kind, path, execution)
        assert command[-6:] == ["--device", device, "--n-action-steps", "50", "--cameras", "front,wrist"]
        return [sys.executable, str(fake_server), "--cameras", "front,wrist"]

    monkeypatch.setattr(sort_harness, "server_command", server_command)
    runs = tmp_path / "runs"
    argv = ["--checkpoint", str(checkpoint), "--demos", str(folder), "--episodes", "0", "--starts", "1",
            "--max-steps", "4", "--device", device]
    assert diagnostic.main(argv, runs_dir=runs, env_factory=FakeEnv) == 1
    run, = runs.iterdir()
    result = json.loads((run / "result.json").read_text())
    row, = result["rows"]
    assert result["execution"] == {"n_action_steps": 50}
    assert row["steps"] == 4 and not row["success"] and row["ended"] == "none"
    assert row["max_joint_distance"] == 1  # The fake server's first action is 3, while the demo's next state is 2.


def test_diagnosis_reports_the_earliest_successful_start(demos, tmp_path, monkeypatch):
    folder, _ = demos
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"type": "smolvla", "chunk_size": 50}')

    class Policy(diagnostic.PipePolicy):
        def __init__(self, command):
            self._proc = None
            self.last_reply = {"cameras": {camera: camera for camera in sort_harness.CAMERAS}}

        def reset(self, seed):
            pass

        def __call__(self, obs):
            joints = obs["joint_pos"]
            return joints + 1 if joints[0] else joints

    monkeypatch.setattr(diagnostic, "PipePolicy", Policy)
    runs = tmp_path / "runs"
    argv = ["--checkpoint", str(checkpoint), "--demos", str(folder), "--episodes", "0", "--starts", "2,0,1",
            "--max-steps", "4"]
    assert diagnostic.main(argv, runs_dir=runs, env_factory=FakeEnv) == 1
    run, = runs.iterdir()
    result = json.loads((run / "result.json").read_text())
    assert [row["success"] for row in result["rows"]] == [True, False, True]
    assert result["first_successful_start"] == {"0": 1}
    assert "Episode 0 first successful start: 1" in (run / "output.txt").read_text()


@pytest.mark.parametrize("bad_input", ["manifest", "archive", "shape", "start", "device", "negative episode",
                                       "checkpoint", "checkpoint type", SORT_DEV_SEEDS[0], SORT_HELD_OUT_SEEDS[0]])
def test_malformed_input_gives_one_fail_line_and_no_result(tmp_path, capsys, bad_input):
    folder = tmp_path / "demos"
    dataset = folder / "dataset"
    dataset.mkdir(parents=True)
    path = dataset / "episode.npz"
    seed = bad_input if isinstance(bad_input, int) else SORT_DEMO_SEEDS[0]
    if bad_input == "archive":
        path.write_bytes(b"PK\x03\x04truncated")
    else:
        np.savez(path, seed=seed, qpos=np.zeros((3, 6 if bad_input == "shape" else 13)), qvel=np.zeros((3, 12)))
    entry = {"seed": seed, "file": path.name, "sentence": sentence_for("left"),
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = json.dumps({"episodes": [entry]})
    (folder / "tasks.json").write_text('{"episodes": [}' if bad_input == "manifest" else manifest)

    argv = ["--policy", "do-nothing", "--demos", str(folder), "--episodes", "0", "--starts", "0"]
    if bad_input == "start":
        argv[-1] = "3"
    elif bad_input == "device":
        argv += ["--device", "tpu"]
    elif bad_input == "negative episode":
        argv[-3] = "-1"
    elif bad_input in ("checkpoint", "checkpoint type"):
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{" if bad_input == "checkpoint" else "{}")
        argv[:2] = ["--checkpoint", str(checkpoint)]
    runs = tmp_path / "runs"
    env = FakeEnv()
    assert diagnostic.main(argv, runs_dir=runs, env_factory=lambda: env) == 1
    out = capsys.readouterr()
    assert out.err == ""
    line, = out.out.splitlines()
    assert line.startswith("FAIL: ") and "DIAGNOSIS" not in line
    assert not runs.exists() and not env.resets


@pytest.mark.parametrize("mismatch", ["seed", "sha256"])
def test_archive_mismatch_is_rejected_before_any_episode_runs(demos, tmp_path, capsys, mismatch):
    folder, _ = demos
    tasks = folder / "tasks.json"
    manifest = json.loads(tasks.read_text())
    first, second = manifest["episodes"]
    if mismatch == "seed":
        second["file"], second["sha256"] = first["file"], first["sha256"]
    else:
        second["sha256"] = first["sha256"]
    tasks.write_text(json.dumps(manifest))

    argv = ["--policy", "do-nothing", "--demos", str(folder), "--episodes", "0,1", "--starts", "0"]
    runs = tmp_path / "runs"
    env = FakeEnv()
    assert diagnostic.main(argv, runs_dir=runs, env_factory=lambda: env) == 1
    captured = capsys.readouterr()
    line, = captured.out.splitlines()
    assert line.startswith("FAIL: ") and mismatch in line
    assert captured.err == ""
    assert not env.resets and not runs.exists()


def test_help_includes_the_readme_invocation(capsys):
    readme = Path(diagnostic.__file__).resolve().parents[1] / "README.md"
    commands = [part for part in readme.read_text().split("`")
                if part.startswith("env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/closed_loop_from_state.py ")]
    command = commands[0]   # the README also cites later runs with other checkpoints; the first is the one in the help text
    with pytest.raises(SystemExit) as exit_info:
        diagnostic.main(["--help"])

    assert exit_info.value.code == 0
    assert command in " ".join(capsys.readouterr().out.split())
