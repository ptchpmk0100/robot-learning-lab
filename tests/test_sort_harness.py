"""The sorting harness: forced trays, success and the cube's final tray read from simulator state, null checks per tray,
seed blocks, and `check` on a result file."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from teleop_il.evaluation import wilson_interval

from rll import sort_harness as s
from rll.seeds import (
    SORT_DEMO_SEEDS,
    SORT_DEV_SEEDS,
    SORT_HELD_OUT_SEEDS,
    SORT_TUNE_SEEDS,
    VIDEO_SORT_SEEDS,
)
from rll.sort_expert import SortExpert
from rll.sort_scene import CUBE_HALF, TRAYS, SortEnv, sentence_for

FAKE = Path(__file__).parent / "fake_policy_server.py"
FEW = {"dev": SORT_DEV_SEEDS[:2], "tune": SORT_TUNE_SEEDS[:2], "held-out": SORT_HELD_OUT_SEEDS[:2],
       "video": VIDEO_SORT_SEEDS[:2]}


def _place_cube(env, xy, z):
    address = env._objects["green cube"]
    env.data.qpos[address:address + 7] = [*xy, z, 1, 0, 0, 0]


def _run(tmp_path, *args, **kw):
    kw.setdefault("seed_blocks", FEW)
    kw.setdefault("max_steps", 5)
    code = s.main(["score", "--runs-dir", str(tmp_path), *args], **kw)
    folders = sorted(tmp_path.iterdir()) if tmp_path.exists() else []
    return code, folders


def _result(folder):
    return json.loads((folder / "result.json").read_text())


def test_the_seed_blocks_are_the_sorting_blocks():
    assert s.SEED_BLOCKS == {"dev": tuple(range(60_000, 60_100)), "tune": tuple(range(9_900, 10_000)),
                             "held-out": tuple(range(70_000, 70_100)), "video": tuple(range(80_000, 80_020))}


def test_the_tray_the_cube_is_in_is_read_from_the_simulator_state():
    env = SortEnv()
    env.reset(SORT_DEV_SEEDS[0], tray="left")
    assert s.tray_of(env) == "none"                                              # it starts in the source tray
    for name, tray in TRAYS.items():
        _place_cube(env, tray.center_xy, tray.floor_top + CUBE_HALF)
        assert s.tray_of(env) == name
    _place_cube(env, TRAYS["left"].center_xy, 0.2)                               # held high above a tray is not in it
    assert s.tray_of(env) == "none"


class Recorder:
    needs_image = True

    def __init__(self):
        self.seen = []

    def __call__(self, obs):
        self.seen.append(obs)
        return np.array(obs["joint_pos"])


def test_a_camera_policy_sees_joints_sentence_and_two_images_and_never_the_cube_pose():
    policy, env = Recorder(), SortEnv()
    s.run_episode(env, policy, SORT_DEV_SEEDS[0], "right", max_steps=2)
    assert set(policy.seen[0]) == {"joint_pos", "sentence", "images"}
    assert policy.seen[0]["sentence"] == sentence_for("right")
    assert {k: (v.shape, v.dtype) for k, v in policy.seen[0]["images"].items()} == {
        "front": ((240, 320, 3), np.uint8), "wrist": ((240, 320, 3), np.uint8)}


def test_each_tray_is_forced_on_the_same_seeds_and_the_expert_fills_the_diagonal(tmp_path):
    code, (folder,) = _run(tmp_path, "--policy", "expert", max_steps=400,
                           seed_blocks={"dev": SORT_DEV_SEEDS[:2]})
    result = _result(folder)
    assert code == 0 and folder.name.endswith("-sort-harness") and result["passed"] is True
    assert [t["tray"] for t in result["trays"]] == list(TRAYS)
    for row in result["trays"]:
        assert [e["seed"] for e in row["episodes"]] == list(SORT_DEV_SEEDS[:2])
        assert row["sentence"] == sentence_for(row["tray"]) and row["successes"] == 2
        assert row["ci"] == list(wilson_interval(2, 2)) and row["latency_ms"]["calls"] > 0
        assert result["confusion"][row["tray"]] == {t: 2 if t == row["tray"] else 0 for t in (*TRAYS, "none")}
        assert row["null"] == {"n": 2, "do_nothing": 0, "random": 0}
    assert s.main(["check", str(folder / "result.json")], seed_blocks={"dev": SORT_DEV_SEEDS[:2]}) == 0


def test_a_policy_that_always_sorts_left_shows_in_the_confusion_table(tmp_path):
    class AlwaysLeft(SortExpert):
        def __call__(self, obs):
            return super().__call__({**obs, "target_tray": "left"})

    env = SortEnv()
    ended = [s.run_episode(env, AlwaysLeft(), SORT_DEV_SEEDS[0], tray, privileged=True)[:2] for tray in TRAYS]
    assert ended == [(True, "left"), (False, "left"), (False, "left")]


def test_one_tray_only_with_the_tray_flag(tmp_path):
    code, (folder,) = _run(tmp_path, "--policy", "do-nothing", "--tray", "middle")
    result = _result(folder)
    assert code == 0 and [t["tray"] for t in result["trays"]] == ["middle"] and list(result["confusion"]) == ["middle"]
    assert result["confusion"]["middle"]["none"] == 2
    assert s.main(["check", str(folder / "result.json")], seed_blocks=FEW, max_steps=5) == 0


def test_an_unknown_tray_is_refused_and_nothing_is_written(tmp_path, capsys):
    code, folders = _run(tmp_path, "--policy", "do-nothing", "--tray", "top")
    assert code == 1 and folders == [] and "FAIL" in capsys.readouterr().out


def test_a_success_rule_that_is_always_true_fails_the_null_checks(tmp_path, capsys):
    class AlwaysSucceeds(SortEnv):
        def success(self):
            return True

    code, (folder,) = _run(tmp_path, "--policy", "do-nothing", env_factory=AlwaysSucceeds)
    result = _result(folder)
    assert code == 1 and result["passed"] is False and "FAIL" in capsys.readouterr().out
    assert all(any(p.startswith(f"{t}: do-nothing") for p in result["null_problems"]) for t in TRAYS)
    assert s.main(["check", str(folder / "result.json")], seed_blocks=FEW, max_steps=5) == 1


@pytest.mark.parametrize("args", [("--seeds", "held-out"), ("--seeds", "held-out", "--checkpoint", "  "),
                                  ("--seeds", "held"), ("--seed", "held-out", "--checkpoint", "x"),
                                  ("--seeds", "held-out", "--checkpoint", "x", "--trial", "1"),
                                  ("--seeds", "list:70000")])
def test_held_out_cannot_be_reached_by_accident(tmp_path, args):
    seen = []

    class Spy(SortEnv):
        def reset(self, seed, tray=None):
            seen.append(seed)
            return super().reset(seed, tray=tray)

    try:
        code, folders = _run(tmp_path, "--policy", "do-nothing", *args, env_factory=Spy)
    except SystemExit as err:                       # argparse refuses an abbreviated flag
        code, folders = err.code, []
    assert code != 0 and folders == [] and seen == []


def test_a_default_run_never_touches_held_out_seeds_and_a_named_checkpoint_does(tmp_path):
    _, (folder,) = _run(tmp_path / "dev", "--policy", "do-nothing")
    assert _result(folder)["seed_block"] == "dev" and _result(folder)["seeds"] == list(FEW["dev"])
    code, (folder,) = _run(tmp_path / "held", "--policy", "do-nothing", "--seeds", "held-out", "--checkpoint", "act-1")
    result = _result(folder)
    assert code == 0 and result["checkpoint"] == "act-1" and result["seeds"] == list(FEW["held-out"])


def test_a_trial_says_so_and_cannot_pass(tmp_path):
    code, (folder,) = _run(tmp_path, "--policy", "do-nothing", "--trial", "1")
    result = _result(folder)
    assert code == 1 and result["trial"] == 1 and result["passed"] is False and result["seeds"] == [FEW["dev"][0]]
    assert "TRIAL" in (folder / "table.txt").read_text()
    assert s.main(["check", str(folder / "result.json")], seed_blocks=FEW, max_steps=5) == 1


def test_two_runs_never_share_a_folder(tmp_path):
    _run(tmp_path, "--policy", "do-nothing", "--tray", "left")
    _, folders = _run(tmp_path, "--policy", "do-nothing", "--tray", "left")
    assert len(folders) == 2


@pytest.fixture
def trace_run(monkeypatch, tmp_path):
    seeds = SORT_TUNE_SEEDS[:2]
    actions = []

    class FakePolicy:
        needs_image = False

        def __init__(self, command):
            self.last_reply = {}

        def reset(self, seed):
            pass

        def __call__(self, obs):
            return np.full(6, 2.0)

        def close(self):
            pass

    class FakeEnv:
        action_bounds = (np.full(6, -1.0), np.full(6, 1.0))
        _cube_geom = 0
        model = SimpleNamespace(geom_bodyid=[0, 1, 2, 3], body=lambda i: SimpleNamespace(
            name=["cube", "gripper", "moving_jaw_so101_v1", "table"][i]))

        def reset(self, seed, tray):
            self.seed, self.tray, self.steps = seed, tray, 0
            self.task = sentence_for(tray)
            self.scored = False
            self.data = SimpleNamespace(ncon=0, contact=[])
            return {"joint_pos": np.zeros(6)}

        def step(self, action):
            actions.append(tuple(action))
            self.scored = bool(np.all(action == 2.0))
            self.steps += 1
            pairs = {1: [(1, 0), (2, 3)], 2: [(0, 2), (1, 0)], 3: [(0, 2)]}[self.steps]
            self.data.contact = [SimpleNamespace(geom1=a, geom2=b) for a, b in pairs]
            self.data.ncon = len(pairs)
            return {"joint_pos": action}

        def success(self):
            return self.scored and self.seed == seeds[0] and self.steps == 2

        def object_pose(self, name):
            tray = TRAYS[self.tray]
            x, y = tray.center_xy
            if self.steps == 1:
                # Inside the outer half-width, but beyond the inner edge of the wall.
                x += tray.half_xy[0] - s._WALL_HALF_THICKNESS / 2
                return np.array([x, y, 0.1, np.cos(np.pi / 8), np.sin(np.pi / 8), 0, 0])
            return np.array([x, y, tray.floor_top + CUBE_HALF, 1, 0, 0, 0])

        def ee_position(self):
            return self.object_pose("green cube")[:3] + [0.02, 0, 0]

    monkeypatch.setattr(s, "PipePolicy", FakePolicy)
    monkeypatch.setattr(s, "time", SimpleNamespace(time=lambda: 10.0, perf_counter=lambda: 20.0))
    runs = tmp_path / "runs"

    def run(*args):
        actions.clear()
        existing = set(runs.iterdir()) if runs.exists() else set()
        status, folders = _run(runs, "--policy", "pipe:fake", "--seeds", "tune", *args,
                               seed_blocks={"tune": seeds}, env_factory=FakeEnv, max_steps=3)
        return status, set(folders) - existing, actions.copy()

    return run


@pytest.mark.parametrize("trace_args", [("--trace-out", "phase.json"), ("--trace-out=phase.json",)])
def test_trace_leaves_result_bytes_and_actions_unchanged(trace_run, trace_args):
    plain_code, (plain,), plain_actions = trace_run()
    traced_code, (traced,), traced_actions = trace_run(*trace_args)
    assert plain_code == traced_code == 0
    assert plain_actions and traced_actions == plain_actions
    assert {p.name for p in plain.iterdir()} == {"result.json", "table.txt"}
    assert {p.name for p in traced.iterdir()} == {"result.json", "table.txt", "phase.json"}
    for name in ("result.json", "table.txt"):
        assert (plain / name).read_bytes() == (traced / name).read_bytes()


def test_produced_trace_is_accepted_by_phase_tally(trace_run, tmp_path):
    code, (folder,), _ = trace_run("--trace-out", "phase.json")
    assert code == 0
    trace_path = folder / "phase.json"
    episodes = json.loads(trace_path.read_text())["episodes"]
    flags = {(row["tray"], episode["seed"]): episode["success"]
             for row in _result(folder)["trays"] for episode in row["episodes"]}
    assert list(flags.values()) == [True, False] * len(TRAYS)
    assert {(e["tray"], e["seed"]): e["success"] for e in episodes} == flags
    for episode in episodes:
        rows = episode["rows"]
        tray = TRAYS[episode["tray"]]
        assert [row["step"] for row in rows] == list(range(2 if episode["success"] else 3))
        assert rows[0] == {"step": 0, "ee_cube": pytest.approx(0.02),
                           "bottom": pytest.approx(0.1 - CUBE_HALF * np.sqrt(2)),
                           "grasp": False, "in_tray": False,
                           "gripper_cmd": 2.0, "gripper_pos": 2.0}
        assert rows[1] == {"step": 1, "ee_cube": pytest.approx(0.02),
                           "bottom": pytest.approx(tray.floor_top), "grasp": True, "in_tray": True,
                           "gripper_cmd": 2.0, "gripper_pos": 2.0}
        if not episode["success"]:
            assert rows[2] == {**rows[1], "step": 2, "grasp": False}

    script = Path(__file__).resolve().parents[1] / "scripts" / "sort_failure_phase.py"
    tally_runs = tmp_path / "tally-runs"
    command = [sys.executable, str(script), "tally", str(folder / "result.json"), "--traces", str(trace_path),
               "--runs-dir", str(tally_runs)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    (tally_folder,) = tally_runs.iterdir()
    tally = _result(tally_folder)
    assert sum(tally["tally"].values()) == tally["failed"] == sum(not flag for flag in flags.values())
    assert {(e["tray"], e["seed"]): e["success"] for e in tally["episodes"]} == flags

    malformed = tmp_path / "malformed.json"
    malformed.write_text('{"episodes": [null]}')
    command[5] = str(malformed)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 1 and result.stderr == ""
    (line,) = result.stdout.splitlines()
    assert line.startswith(f"FAIL: {malformed}:")
    assert list(tally_runs.iterdir()) == [tally_folder]


@pytest.mark.parametrize("path", ["missing/phase.json", "../phase.json", "/phase.json", "result.json", ""])
def test_bad_trace_path_fails_before_scoring(trace_run, capsys, path):
    code, folders, actions = trace_run("--trace-out", path)
    assert code == 1 and not folders and not actions
    output = capsys.readouterr()
    assert output.err == ""
    (line,) = output.out.splitlines()
    assert line.startswith("FAIL: ") and "--trace-out" in line


def test_unwritable_trace_path_prints_one_fail(trace_run, monkeypatch, capsys):
    original = Path.open

    def deny_trace(path, *args, **kwargs):
        if path.name == "phase.json":
            raise PermissionError("trace write denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_trace)
    code, folders, _ = trace_run("--trace-out", "phase.json")
    assert code == 1 and all(not (folder / "result.json").exists() for folder in folders)
    output = capsys.readouterr()
    assert output.err == ""
    (line,) = output.out.splitlines()
    assert line.startswith("FAIL: ") and "trace write denied" in line


def test_a_pipe_policy_is_scored_with_both_cameras(tmp_path):
    code, (folder,) = _run(tmp_path, "--policy", f"pipe:{sys.executable} {FAKE}", "--tray", "left")
    result = _result(folder)
    assert code == 0 and result["trays"][0]["latency_ms"]["calls"] == 10 and result["camera_map"] is None


def test_a_checkpoint_server_is_asked_for_both_cameras_with_the_execution_option():
    command = s.server_command("lerobot-cuda", "/tmp", {"n_action_steps": 10})
    assert command[-2:] == ["--cameras", "front,wrist"] and "--n-action-steps" in command and "cuda" in command
    assert s.server_command("pipe", "python x.py", {}) == ["python", "x.py"]


def test_an_execution_option_needs_a_checkpoint(tmp_path, capsys):
    code, folders = _run(tmp_path, "--policy", "expert", "--n-action-steps", "10")
    assert code == 1 and folders == [] and "lerobot" in capsys.readouterr().out


def test_a_server_that_dies_is_a_FAIL_and_writes_no_folder(tmp_path, capsys):
    code, folders = _run(tmp_path, "--policy", f"pipe:{sys.executable} {FAKE} --die-after 0")
    assert code == 1 and folders == [] and "FAIL" in capsys.readouterr().out


def test_a_chosen_seed_is_recorded_for_every_tray(tmp_path):
    code, (folder,) = _run(tmp_path, "--policy", "do-nothing", "--video", str(SORT_DEV_SEEDS[1]))
    clips = json.loads((folder / "videos.json").read_text())["clips"]
    assert code == 0 and [(c["tray"], c["seed"], c["label"]) for c in clips] == [
        (t, SORT_DEV_SEEDS[1], "failure") for t in TRAYS]
    assert all((folder / c["file"]).stat().st_size > 0 for c in clips)


# ---- a list of demo seeds: the memorize test replays the demos' own starts, one tray at a time -------------------------

def test_a_list_of_demo_seeds_is_replayed_on_the_named_tray_and_is_never_a_score(tmp_path, capsys):
    seeds = f"{SORT_DEMO_SEEDS[0]},{SORT_DEMO_SEEDS[7]}"
    code, (folder,) = _run(tmp_path, "--policy", "do-nothing", "--tray", "left", "--seeds", f"list:{seeds}")
    result = _result(folder)
    assert code == 1 and result["passed"] is False and result["seeds"] == [SORT_DEMO_SEEDS[0], SORT_DEMO_SEEDS[7]]
    assert [t["tray"] for t in result["trays"]] == ["left"] and result["trays"][0]["null"]["do_nothing"] == 0
    assert "DIAGNOSIS" in (folder / "table.txt").read_text() and "DIAGNOSIS" in capsys.readouterr().out
    assert s.main(["check", str(folder / "result.json")], seed_blocks=FEW, max_steps=5) == 1


@pytest.mark.parametrize("spec,tray", [
    (f"list:{SORT_DEMO_SEEDS[0]}", None),                              # the demos belong to one tray each: say which
    (f"list:{SORT_DEV_SEEDS[0]}", "left"), (f"list:{SORT_TUNE_SEEDS[0]}", "left"), ("list:70000", "left"),
    ("list:5", "left"), (f"list:{SORT_DEMO_SEEDS[0]},{SORT_DEMO_SEEDS[0]}", "left"), ("list:", "left"), ("list:abc", "left")])
def test_only_demo_seeds_with_a_tray_can_be_listed(tmp_path, capsys, spec, tray):
    extra = ("--tray", tray) if tray else ()
    code, folders = _run(tmp_path, "--policy", "do-nothing", "--seeds", spec, *extra)
    assert code == 1 and folders == [] and capsys.readouterr().out.startswith("FAIL")


def test_a_trial_cannot_be_combined_with_a_list_of_seeds(tmp_path, capsys):
    code, folders = _run(tmp_path, "--policy", "do-nothing", "--tray", "left", "--trial", "1",
                         "--seeds", f"list:{SORT_DEMO_SEEDS[0]}")
    assert code == 1 and folders == [] and capsys.readouterr().out.startswith("FAIL")


# ---- check: a malformed or inconsistent result file -----------------------------------------------------------------

@pytest.fixture(scope="module")
def good(tmp_path_factory):
    runs = tmp_path_factory.mktemp("good")
    code, (folder,) = _run(runs, "--policy", "do-nothing")
    assert code == 0
    return _result(folder)


def _set(*path_and_value):
    *path, value = path_and_value

    def change(data):
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value
    return change


@pytest.mark.parametrize("change", [
    _set("task", "lift"), _set("seed_block", "mine"), _set("seed_block", ["dev"]), _set("seeds", [1, 2]),
    _set("seeds", None), _set("seeds", [[1], [2]]), _set("seed_block", "held-out"), _set("trial", 1),
    _set("passed", False), _set("passed", "yes"), _set("null_problems", ["x"]), _set("trays", []),
    _set("trays", None), _set("trays", 0, None), _set("trays", 0, "tray", "top"), _set("trays", 0, "tray", ["left"]),
    _set("trays", 0, "sentence", "Lift."), _set("trays", 0, "n", 3), _set("trays", 0, "successes", 2),
    _set("trays", 0, "ci", [0, 1]), _set("trays", 0, "episodes", [None, None]),
    _set("trays", 0, "episodes", 0, "seed", [1]), _set("trays", 0, "episodes", 0, "ended", ["left"]),
    _set("trays", 0, "episodes", 0, "ended", "top"), _set("trays", 0, "episodes", 0, "success", "no"),
    _set("trays", 0, "episodes", 0, "success", True), _set("trays", 0, "null", "do_nothing", 1),
    _set("trays", 0, "null", "random", None), _set("trays", 0, "null", "n", 100), _set("confusion", None),
    _set("confusion", "left", "none", 0), _set("trays", 0, "latency_ms", None), _set("max_steps", 4),
])
def test_a_malformed_or_inconsistent_result_prints_FAIL_and_exits_1(tmp_path, capsys, good, change):
    data = json.loads(json.dumps(good))
    change(data)
    path = tmp_path / "result.json"
    path.write_text(json.dumps(data))
    assert s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 1
    out = capsys.readouterr()
    assert out.out.startswith("FAIL") and "Traceback" not in out.out + out.err


def test_the_unchanged_result_passes_and_a_short_episode_run_does_not_pass_as_a_score(tmp_path, good):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(good))
    assert s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 0
    assert s.main(["check", str(path)], seed_blocks=FEW) == 1                 # scores run 400 steps


@pytest.mark.parametrize("contents", [None, "{not json", "[]", "null", "{}", "\udcff"])
def test_an_unreadable_result_file_prints_FAIL_and_exits_1(tmp_path, capsys, contents):
    path = tmp_path / "result.json"
    if contents is not None:
        path.write_bytes(contents.encode("utf-8", "surrogateescape"))
    assert s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 1
    assert capsys.readouterr().out.startswith("FAIL")


@pytest.mark.parametrize("fed", ["front", "wrist", None])
def test_a_checkpoint_not_fed_both_cameras_is_refused_before_any_score(tmp_path, capsys, monkeypatch, fed):
    command = [sys.executable, str(FAKE), *(["--cameras", fed] if fed else [])]
    monkeypatch.setattr(s, "server_command", lambda *a: command)
    runs, checkpoint = tmp_path / "runs", tmp_path / "ckpt"
    checkpoint.mkdir()
    code, folders = _run(runs, "--policy", f"lerobot:{checkpoint}", "--tray", "left")
    assert code == 1 and folders == [] and "must be fed the cameras" in capsys.readouterr().out


def test_a_checkpoint_fed_both_cameras_is_scored_and_the_check_requires_it(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "server_command", lambda *a: [sys.executable, str(FAKE), "--cameras", "front,wrist"])
    (tmp_path / "ckpt").mkdir()
    code, (folder,) = _run(tmp_path / "runs", "--policy", f"lerobot:{tmp_path / 'ckpt'}", "--tray", "left")
    data, path = _result(folder), folder / "result.json"
    assert code == 0 and s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 0
    for broken in (None, {"observation.images.front": "front"}, ["front", "wrist"]):
        path.write_text(json.dumps({**data, "camera_map": broken}))
        assert s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 1


def test_one_camera_flag_scores_a_front_only_checkpoint_and_the_check_requires_that_map(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "server_command", lambda *a: [sys.executable, str(FAKE), "--cameras", "front"])
    (tmp_path / "ckpt").mkdir()
    code, (folder,) = _run(tmp_path / "runs", "--policy", f"lerobot:{tmp_path / 'ckpt'}", "--tray", "left",
                           "--one-camera", "front")
    data, path = _result(folder), folder / "result.json"
    assert code == 0 and data["one_camera"] == "front" and data["camera_map"] == {"observation.images.front": "front"}
    assert s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 0
    both = {"observation.images.front": "front", "observation.images.wrist": "wrist"}
    for broken in (None, both, {"observation.images.wrist": "wrist"}, ["front"]):
        path.write_text(json.dumps({**data, "camera_map": broken}))
        assert s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 1
    path.write_text(json.dumps({**data, "one_camera": "wrist"}))
    assert s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 1


@pytest.mark.parametrize("fed", ["front,wrist", "wrist", None])
def test_one_camera_flag_refuses_a_checkpoint_fed_anything_but_that_camera(tmp_path, capsys, monkeypatch, fed):
    command = [sys.executable, str(FAKE), *(["--cameras", fed] if fed else [])]
    monkeypatch.setattr(s, "server_command", lambda *a: command)
    (tmp_path / "ckpt").mkdir()
    code, folders = _run(tmp_path / "runs", "--policy", f"lerobot:{tmp_path / 'ckpt'}", "--tray", "left",
                         "--one-camera", "front")
    assert code == 1 and folders == [] and "must be fed only the camera front" in capsys.readouterr().out


def test_without_the_flag_a_front_only_checkpoint_is_still_refused_and_the_flag_is_not_stored(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(s, "server_command", lambda *a: [sys.executable, str(FAKE), "--cameras", "front"])
    (tmp_path / "ckpt").mkdir()
    code, folders = _run(tmp_path / "runs", "--policy", f"lerobot:{tmp_path / 'ckpt'}", "--tray", "left")
    assert code == 1 and folders == [] and "must be fed the cameras" in capsys.readouterr().out


def test_a_two_camera_result_stores_no_one_camera_and_a_malformed_one_camera_value_fails_the_check(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "server_command", lambda *a: [sys.executable, str(FAKE), "--cameras", "front,wrist"])
    (tmp_path / "ckpt").mkdir()
    code, (folder,) = _run(tmp_path / "runs", "--policy", f"lerobot:{tmp_path / 'ckpt'}", "--tray", "left")
    data, path = _result(folder), folder / "result.json"
    assert code == 0 and data["one_camera"] is None
    for bad in ("", ["front"], 7):
        path.write_text(json.dumps({**data, "one_camera": bad}))
        assert s.main(["check", str(path)], seed_blocks=FEW, max_steps=5) == 1


def test_the_docstrings_say_which_tools_need_both_cameras():
    from pathlib import Path
    assert "--one-camera" in s.__doc__
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("blank_camera", "sort_robustness", "closed_loop_from_state", "sort_wrong_sentence"):
        text = (scripts / f"{name}.py").read_text()
        doc = text.split('"""')[1]
        assert "both cameras" in doc and "--one-camera" in doc, name


# ---- the video block: clips of seeds nobody scored or tuned on; a diagnosis, never a score -------------------------------

def test_a_video_run_scores_the_whole_block_names_clips_and_is_never_a_score(tmp_path, capsys):
    code, (folder,) = _run(tmp_path, "--policy", "do-nothing", "--seeds", "video", "--video", str(VIDEO_SORT_SEEDS[1]))
    result = _result(folder)
    assert code == 1 and result["passed"] is False and result["seed_block"] == "video"
    assert result["seeds"] == list(FEW["video"]) and [t["tray"] for t in result["trays"]] == list(TRAYS)
    assert all(t["null"]["n"] == len(FEW["video"]) for t in result["trays"])
    assert "DIAGNOSIS" in (folder / "table.txt").read_text() and "video seeds" in capsys.readouterr().out
    clips = json.loads((folder / "videos.json").read_text())["clips"]
    assert {c["seed"] for c in clips} == {VIDEO_SORT_SEEDS[1]}


def test_check_refuses_a_video_run_in_words(tmp_path, capsys):
    _, (folder,) = _run(tmp_path, "--policy", "do-nothing", "--seeds", "video")
    capsys.readouterr()
    assert s.main(["check", str(folder / "result.json")], seed_blocks=FEW, max_steps=5) == 1
    line = capsys.readouterr().out.strip()
    assert line.startswith("FAIL: ") and "video seeds are a diagnosis" in line and "\n" not in line
    data = _result(folder)
    with pytest.raises(s.h.HarnessError, match="video seeds are a diagnosis"):
        s.check_result(data, FEW, 5)


@pytest.mark.parametrize("video", [",".join(str(x) for x in VIDEO_SORT_SEEDS[:11]), str(SORT_DEV_SEEDS[0]), "80020"])
def test_video_seeds_are_at_most_ten_and_must_be_in_the_video_block(tmp_path, video):
    blocks = {**FEW, "video": VIDEO_SORT_SEEDS}
    code, folders = _run(tmp_path, "--policy", "do-nothing", "--seeds", "video", "--video", video, seed_blocks=blocks)
    assert code != 0 and folders == []


def test_a_video_block_run_never_reads_the_scored_blocks(tmp_path):
    seen = []

    class Spy(SortEnv):
        def reset(self, seed, tray=None):
            seen.append(seed)
            return super().reset(seed, tray=tray)

    _run(tmp_path, "--policy", "do-nothing", "--seeds", "video", env_factory=Spy)
    assert set(seen) == set(FEW["video"])


# ---- the environment variables that change what the server loads are recorded in the result ------------------------------

def test_the_result_records_the_fp32_expert_variable_when_it_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("LEROBOT_FP32_EXPERT", "1")
    _, (folder,) = _run(tmp_path, "--policy", "do-nothing")
    result = _result(folder)
    assert result["served_env"] == {"LEROBOT_FP32_EXPERT": "1"}
    assert result["command"][:4] == ["env", "-u", "PYTHONPATH", "MUJOCO_GL=egl"]       # the picker matches this prefix


def test_an_unset_variable_is_recorded_as_nothing_set(tmp_path, monkeypatch):
    monkeypatch.delenv("LEROBOT_FP32_EXPERT", raising=False)
    _, (folder,) = _run(tmp_path, "--policy", "do-nothing")
    assert _result(folder)["served_env"] == {}


def test_a_result_with_the_variable_still_passes_check(tmp_path, monkeypatch):
    monkeypatch.setenv("LEROBOT_FP32_EXPERT", "1")
    code, (folder,) = _run(tmp_path, "--policy", "do-nothing")
    assert code == 0 and s.main(["check", str(folder / "result.json")], seed_blocks=FEW, max_steps=5) == 0
