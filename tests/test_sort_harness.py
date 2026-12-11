"""The sorting harness: forced trays, success and the cube's final tray read from simulator state, null checks per tray,
seed blocks, and `check` on a result file."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from teleop_il.evaluation import wilson_interval

from rll import sort_harness as s
from rll.seeds import (
    SORT_DEMO_SEEDS,
    SORT_DEV_SEEDS,
    SORT_HELD_OUT_SEEDS,
    SORT_TUNE_SEEDS,
)
from rll.sort_expert import SortExpert
from rll.sort_scene import CUBE_HALF, TRAYS, SortEnv, sentence_for

FAKE = Path(__file__).parent / "fake_policy_server.py"
FEW = {"dev": SORT_DEV_SEEDS[:2], "tune": SORT_TUNE_SEEDS[:2], "held-out": SORT_HELD_OUT_SEEDS[:2]}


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
                             "held-out": tuple(range(70_000, 70_100))}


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
