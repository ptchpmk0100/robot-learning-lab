"""S1/A2 seams 1 and 2: `score_cell` (one policy on one task, sentence and scene over a seed block, success read from
simulator state) and the `score` command (a new run folder, the null checks, refusals that print FAIL, not a traceback)."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from teleop_il.env import Env
from teleop_il.evaluation import HoldPolicy, evaluate
from teleop_il.expert import ExpertPolicy

from rll import policy_harness as h
from rll.place_expert import PlaceExpert
from rll.seeds import DEV_V2, HELD_OUT_V2

FEW = DEV_V2[:3]
RENDER_TOLERANCE = 2          # gray levels: EGL renders of one state differ by 1 at a few pixels (scripts/render_repeatability.py)
FAKE = Path(__file__).parent / "fake_policy_server.py"


class Recorder:
    """Does nothing, and keeps what it was shown on every call."""
    def __init__(self, needs_image=False):
        self.needs_image = needs_image
        self.seen = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, obs):
        self.seen.append(obs)
        return np.array(obs["joint_pos"])


# ---- seam 1: score_cell -------------------------------------------------------------------------------------------

def test_a_lift_score_equals_the_foundation_evaluate_on_the_same_seeds():
    cell = h.score_cell(ExpertPolicy(), "lift", 0, "standard", FEW)
    direct = evaluate(ExpertPolicy(), seeds=FEW, env=Env())
    assert cell.per_seed == direct.per_seed and cell.successes == direct.successes == 3 and cell.n == 3


def test_a_place_score_counts_placing_not_lifting():
    placed = h.score_cell(PlaceExpert(), "place", 0, "standard", FEW)
    lifted = h.score_cell(ExpertPolicy(), "place", 0, "standard", FEW)       # lifts and holds the cube aloft: not a place
    assert placed.successes == 3 and lifted.successes == 0


def test_the_place_task_runs_in_the_place_environment_so_the_policy_sees_the_target():
    rec = Recorder()
    h.score_cell(rec, "place", 0, "standard", FEW[:1], max_steps=2)
    assert rec.seen[0]["target_xy"].shape == (2,)


def test_the_policy_is_shown_the_sentence_of_the_chosen_paraphrase_and_is_reset_once_per_seed():
    rec = Recorder()
    h.score_cell(rec, "place", 2, "standard", FEW, max_steps=2)
    assert {o["sentence"] for o in rec.seen} == {"Pick up the green cube and set it down on the blue marker."}
    assert rec.resets == 3
    lift = Recorder()
    h.score_cell(lift, "lift", 1, "standard", FEW[:1], max_steps=2)
    assert lift.seen[0]["sentence"] == "Lift the green cube off the table."


def test_a_pipe_policy_is_reset_with_each_environment_seed():
    class SeedRecordingPipe(h.PipePolicy):
        def __init__(self):
            self.seeds = []

        def reset(self, episode_seed=None):
            self.seeds.append(episode_seed)

        def __call__(self, obs):
            return obs["joint_pos"]

    policy = SeedRecordingPipe()
    h.score_cell(policy, "lift", 0, "standard", FEW, max_steps=1)
    assert policy.seeds == list(FEW)


def test_a_paraphrase_that_does_not_exist_is_refused_by_name():
    with pytest.raises(h.HarnessError, match="paraphrase 3"):
        h.score_cell(Recorder(), "lift", 3, "standard", FEW)


def test_an_image_is_rendered_only_for_a_policy_that_asks_for_one_and_it_is_the_policy_camera_view():
    plain, seeing = Recorder(), Recorder(needs_image=True)
    h.score_cell(plain, "lift", 0, "standard", FEW[:1], max_steps=1)
    h.score_cell(seeing, "lift", 0, "standard", FEW[:1], max_steps=1)
    assert "image" not in plain.seen[0]
    env = Env()
    env.reset(FEW[0])
    expected = env.render()
    assert seeing.seen[0]["image"].shape == (96, 128, 3) and seeing.seen[0]["image"].dtype == np.uint8
    assert np.abs(seeing.seen[0]["image"].astype(int) - expected.astype(int)).max() <= RENDER_TOLERANCE


def test_the_state_the_policy_sees_is_the_six_joints_the_export_stores_as_observation_state():
    rec = Recorder()
    h.score_cell(rec, "lift", 0, "standard", FEW[:1], max_steps=1)
    env = Env()
    env.reset(FEW[0])
    assert np.array_equal(rec.seen[0]["joint_pos"], env.data.qpos[:6]) and rec.seen[0]["joint_pos"].shape == (6,)


def test_a_scene_changes_what_happens_in_the_episode():
    standard, turned = Recorder(), Recorder()
    h.score_cell(standard, "lift", 0, "standard", FEW, max_steps=1)
    h.score_cell(turned, "lift", 0, "turned", FEW, max_steps=1)
    quats_standard = np.array([o["cube_pose"][3:] for o in standard.seen])
    quats_turned = np.array([o["cube_pose"][3:] for o in turned.seen])
    assert np.allclose(quats_standard, [1, 0, 0, 0]) and not np.allclose(quats_turned, [1, 0, 0, 0])


def test_an_unknown_scene_and_a_place_scene_other_than_standard_are_refused_by_name():
    with pytest.raises(h.HarnessError, match="no scene named 'sideways'"):
        h.score_cell(Recorder(), "lift", 0, "sideways", FEW)
    with pytest.raises(h.HarnessError, match="place.*only the standard scene"):
        h.score_cell(Recorder(), "place", 0, "turned", FEW)


def test_an_unknown_task_is_refused_by_name():
    with pytest.raises(h.HarnessError, match="no task named 'push'"):
        h.score_cell(Recorder(), "push", 0, "standard", FEW)


def test_latency_is_the_time_of_the_policy_call_alone():
    class Slow(Recorder):
        def __call__(self, obs):
            time.sleep(0.003)
            return super().__call__(obs)
    slow = h.score_cell(Slow(needs_image=True), "lift", 0, "standard", FEW[:1], max_steps=20)
    quick = h.score_cell(Recorder(needs_image=True), "lift", 0, "standard", FEW[:1], max_steps=20)
    assert slow.latency_calls == 20 and 3.0 <= slow.latency_p50_ms <= slow.latency_p95_ms
    assert quick.latency_p95_ms < 3.0                       # rendering the image is not charged to the policy


def test_a_failed_seed_is_listed_so_a_score_is_never_a_bare_number():
    cell = h.score_cell(HoldPolicy(), "lift", 0, "standard", FEW)
    assert cell.successes == 0 and cell.failed_seeds == list(FEW)


# ---- seam 2: the score command ------------------------------------------------------------------------------------

def _score(tmp_path, *args, **kw):
    kw.setdefault("seed_blocks", {"dev": FEW, "held-out": HELD_OUT_V2[:2]})
    code = h.main(["score", "--runs-dir", str(tmp_path), *args], **kw)
    return code, sorted(tmp_path.iterdir())


def test_the_default_seed_blocks_are_development_v2_and_held_out_v2():
    assert h.SEED_BLOCKS["dev"] == tuple(range(40_000, 40_100)) and h.SEED_BLOCKS["held-out"] == tuple(range(30_000, 30_100))
    assert h.SEED_BLOCKS["dev"] == DEV_V2 and h.SEED_BLOCKS["held-out"] == HELD_OUT_V2


def test_do_nothing_scores_zero_and_the_command_writes_a_new_folder_with_a_cell_per_task(tmp_path, capsys):
    code, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--task", "place")
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and folder.name.endswith("-policy-harness") and result["passed"] is True
    assert [(c["policy"], c["task"], c["paraphrase"], c["scene"]) for c in result["cells"]] == [
        ("do-nothing", "lift", 0, "standard"), ("do-nothing", "place", 0, "standard")]
    assert all(c["successes"] == 0 and c["n"] == 3 for c in result["cells"])
    assert result["seed_block"] == "dev" and result["seeds"] == [FEW[0], FEW[-1]] and result["null_problems"] == []
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert (folder / "table.txt").read_text() in capsys.readouterr().out


def test_every_paraphrase_and_scene_asked_for_is_its_own_cell(tmp_path):
    _, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--paraphrase", "all",
                          "--scene", "standard", "--scene", "turned")
    cells = json.loads((folder / "result.json").read_text())["cells"]
    assert sorted((c["paraphrase"], c["scene"]) for c in cells) == sorted((p, s) for p in range(3) for s in ("standard", "turned"))
    assert {c["sentence"] for c in cells} == {"Pick up the green cube and lift it.", "Lift the green cube off the table.",
                                              "Grasp the green cube and hold it up."}


def test_the_scripted_expert_is_a_reference_row_for_each_task(tmp_path):
    code, (folder,) = _score(tmp_path, "--policy", "expert", "--task", "lift", "--task", "place")
    cells = json.loads((folder / "result.json").read_text())["cells"]
    assert code == 0 and [c["successes"] for c in cells] == [3, 3]


def test_a_harness_whose_success_is_always_true_fails_the_null_checks_and_the_command_exits_1(tmp_path, capsys):
    class AlwaysSucceeds(Env):
        def success(self):
            return True
    code, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift",
                             env_factory=lambda task, scene: AlwaysSucceeds())
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["passed"] is False
    assert any("do-nothing policy succeeded" in p for p in result["null_problems"])
    assert "FAIL" in capsys.readouterr().out


def test_a_low_score_is_a_measurement_not_a_failure(tmp_path):
    code, _ = _score(tmp_path, "--policy", "random", "--task", "lift")
    assert code == 0


def test_held_out_seeds_are_refused_without_a_named_checkpoint_and_recorded_with_one(tmp_path, capsys):
    code, folders = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--seeds", "held-out")
    assert code == 1 and folders == [] and "held-out seeds need --checkpoint" in capsys.readouterr().out
    code, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--seeds", "held-out",
                             "--checkpoint", "S1/A4 ACT lift, once")
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["seed_block"] == "held-out" and result["checkpoint"] == "S1/A4 ACT lift, once"
    assert result["seeds"] == [HELD_OUT_V2[0], HELD_OUT_V2[1]]


@pytest.mark.parametrize("args, message", [
    (["--policy", "bogus"], "unknown policy 'bogus'"),
    (["--policy", "lerobot:/nonexistent/checkpoint"], "no checkpoint folder"),
    (["--policy", "do-nothing", "--task", "push"], "no task named 'push'"),
    (["--policy", "do-nothing", "--paraphrase", "7"], "paraphrase 7"),
    (["--policy", "do-nothing", "--scene", "sideways"], "no scene named 'sideways'"),
    (["--policy", "do-nothing", "--task", "place", "--scene", "turned"], "only the standard scene"),
    (["--policy", "do-nothing", "--seeds", "elsewhere"], "unknown seed block 'elsewhere'"),
    (["--policy", "pipe:'abc"], "cannot be split into a command"),
    (["--policy", "pipe: "], "no command after 'pipe:'"),
    (["--policy", "do-nothing", "--task", "bogus", "--paraphrase", "all"], "no task named 'bogus'"),
    (["--policy", "do-nothing", "--paraphrase", "two"], "--paraphrase wants a whole number"),
    (["--policy", "do-nothing", "--video", ",".join(str(FEW[0] + i) for i in range(11))], "at most 10 video seeds"),
    ([], "--policy"),
])
def test_a_bad_request_prints_FAIL_and_exits_1_and_writes_no_folder(tmp_path, capsys, args, message):
    code, folders = _score(tmp_path, *args)
    out = capsys.readouterr()
    assert code == 1 and folders == [] and "FAIL" in out.out + out.err and message in out.out + out.err
    assert "Traceback" not in out.out + out.err


def test_a_policy_server_that_dies_mid_episode_is_a_FAIL_with_its_reason_and_no_result_folder(tmp_path, capsys):
    command = f"{sys.executable} {FAKE} --die-after 5"
    code, folders = _score(tmp_path, "--policy", "pipe:" + command, "--task", "lift")
    out = capsys.readouterr()
    assert code == 1 and "FAIL" in out.out + out.err and "exit status 3" in out.out + out.err and "Traceback" not in out.out + out.err
    assert folders == []


def test_a_policy_served_through_a_pipe_is_scored_like_any_other(tmp_path):
    """The stand-in's action is the state it is sent, so it holds still: the same score as do-nothing, 0 of 3, exit 0."""
    code, (folder,) = _score(tmp_path, "--policy", f"pipe:{sys.executable} {FAKE}", "--task", "lift")
    cells = json.loads((folder / "result.json").read_text())["cells"]
    assert code == 0 and cells[0]["successes"] == 0 and cells[0]["latency_ms"]["calls"] > 0


def test_lerobot_policy_specs_choose_cpu_by_default_and_cuda_only_when_named(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    cpu_kind, cpu_path = h.parse_policy(f"lerobot:{checkpoint}")
    cuda_kind, cuda_path = h.parse_policy(f"lerobot-cuda:{checkpoint}")
    assert cpu_kind == "lerobot" and cpu_path == str(checkpoint)
    assert cuda_kind == "lerobot-cuda" and cuda_path == str(checkpoint)
    assert h._server_command(cpu_kind, cpu_path)[-2:] == ["--device", "cpu"]
    assert h._server_command(cuda_kind, cuda_path)[-2:] == ["--device", "cuda"]


def test_an_unknown_lerobot_prefix_is_refused_and_the_choices_name_both_devices(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    with pytest.raises(h.HarnessError, match="lerobot-cuda:CHECKPOINT_DIR"):
        h.parse_policy(f"lerobot-gpu:{checkpoint}")


def test_a_video_of_a_chosen_seed_has_one_frame_per_step_and_a_label_from_the_simulator(tmp_path):
    code, (folder,) = _score(tmp_path, "--policy", "expert", "--task", "lift", "--video", str(FEW[1]))
    manifest = json.loads((folder / "videos.json").read_text())
    (clip,) = manifest["clips"]
    result = json.loads((folder / "result.json").read_text())
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames,duration", "-of", "json", str(folder / clip["file"])],
                           capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    assert code == 0 and clip["seed"] == FEW[1] and clip["label"] == "success"
    assert result["cells"][0]["failed_seeds"] == [] and float(stream["duration"]) > 0
    assert int(stream["nb_read_frames"]) == clip["frames"] and clip["frames"] == clip["steps"] + 1   # the view before each step, and the view after the last one
    assert "policy camera" in manifest["note"]


def test_a_video_seed_outside_the_scored_seeds_is_refused(tmp_path, capsys):
    code, folders = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--video", "123")
    assert code == 1 and folders == [] and "not among the scored seeds" in capsys.readouterr().out


def test_asking_for_the_same_cell_twice_scores_it_once(tmp_path):
    _, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--paraphrase", "0", "--paraphrase", "0",
                          "--paraphrase", "all")
    cells = json.loads((folder / "result.json").read_text())["cells"]
    assert [c["paraphrase"] for c in cells] == [0, 1, 2]


def test_the_null_counts_are_printed_for_every_task_and_scene_asked_for(tmp_path, capsys):
    """The plan's check reads 'do-nothing 0/100 and random at most 2/100': both counts are printed, not only a verdict."""
    _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--scene", "standard", "--scene", "turned")
    _score(tmp_path / "again", "--policy", "do-nothing", "--task", "place")
    folders = sorted(p for p in tmp_path.iterdir() if p.name != "again") + sorted((tmp_path / "again").iterdir())
    lift, place = (json.loads((f / "result.json").read_text())["null_checks"] for f in folders)
    assert lift == [{"task": "lift", "scene": s, "n": 3, "do_nothing": 0, "random": 0} for s in ("standard", "turned")]
    assert place == [{"task": "place", "scene": "standard", "n": 3, "do_nothing": 0, "random": 0}]
    assert "null lift/turned: do-nothing 0/3, random 0/3" in capsys.readouterr().out


def test_a_random_policy_that_succeeds_too_often_fails_the_null_checks_even_when_do_nothing_does_not(tmp_path):
    class SucceedsOnceTheArmMoves(Env):
        def reset(self, seed):
            self._first, self._moved = None, False
            return super().reset(seed)

        def step(self, action):
            action = np.asarray(action, float)
            if self._first is None:
                self._first = action.copy()
            self._moved = self._moved or not np.allclose(action, self._first)
            return super().step(action)

        def success(self):
            return self._moved
    code, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift",
                             env_factory=lambda task, scene: SucceedsOnceTheArmMoves())
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["null_problems"] == ["lift/standard: random policy succeeded 3/3"]
    assert result["null_checks"][0]["do_nothing"] == 0 and result["null_checks"][0]["random"] == 3


def test_two_policies_of_the_same_kind_do_not_overwrite_each_others_videos(tmp_path):
    a, b = (f"pipe:{sys.executable} {FAKE}" + extra for extra in ("", " --die-after 100000"))
    code, (folder,) = _score(tmp_path, "--policy", a, "--policy", b, "--task", "lift", "--video", str(FEW[0]))
    clips = json.loads((folder / "videos.json").read_text())["clips"]
    files = [c["file"] for c in clips]
    assert code == 0 and len(files) == 2 and len(set(files)) == 2
    assert all((folder / f).is_file() for f in files) and [c["policy"] for c in clips] == [a, b]


def test_a_video_is_refused_up_front_when_ffmpeg_is_missing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(h.shutil, "which", lambda name: None)
    code, folders = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--video", str(FEW[0]))
    assert code == 1 and folders == [] and "ffmpeg is not on PATH" in capsys.readouterr().out


@pytest.mark.parametrize("scene", ["noise", "delay"])
def test_the_noise_and_delay_scenes_do_not_change_what_an_image_policy_sees_but_do_change_the_cube_pose(scene):
    """These two scenes corrupt the cube pose a state policy reads; the camera image and the joints are untouched, so for a
    policy that reads only the image and the joints they equal the standard scene (the README says so)."""
    standard, scened = Recorder(needs_image=True), Recorder(needs_image=True)
    h.score_cell(standard, "lift", 0, "standard", FEW[:1], max_steps=6)
    h.score_cell(scened, "lift", 0, scene, FEW[:1], max_steps=6)
    assert all(np.abs(a["image"].astype(int) - b["image"].astype(int)).max() <= RENDER_TOLERANCE
               and np.array_equal(a["joint_pos"], b["joint_pos"]) for a, b in zip(standard.seen, scened.seen))
    assert not all(np.array_equal(a["cube_pose"], b["cube_pose"]) for a, b in zip(standard.seen, scened.seen))


# ---- diagnosis seeds: --seeds list:S1,S2,... replays chosen training starts and is never a score (S1/P4) ------------

def test_a_seed_list_scores_exactly_those_training_seeds_and_is_marked_a_diagnosis(tmp_path, capsys):
    code, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--seeds", "list:101,0,9999")
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["diagnosis"] is True and result["seed_block"] == "list"
    assert result["seed_list"] == [101, 0, 9999] and result["n"] == 3        # in the order given
    assert result["cells"][0]["failed_seeds"] == [101, 0, 9999]
    assert "diagnosis" in (folder / "table.txt").read_text() and "diagnosis" in capsys.readouterr().out


def test_a_named_seed_block_is_not_marked_a_diagnosis(tmp_path, capsys):
    _, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift")
    result = json.loads((folder / "result.json").read_text())
    assert "diagnosis" not in result and "seed_list" not in result
    assert "diagnosis" not in capsys.readouterr().out


@pytest.mark.parametrize("seeds, message", [
    ("list:10000", "below 10000"),
    ("list:1,10000", "below 10000"),
    ("list:20000", "below 10000"),
    ("list:30000", "below 10000"),
    ("list:40000", "below 10000"),
    ("list:50000", "below 10000"),
    ("list:" + "9" * 5000, "below 10000"),          # longer than int() accepts
    ("list:", "wants whole numbers"),
    ("list:1,,2", "wants whole numbers"),
    ("list:1,2,", "wants whole numbers"),
    ("list:one", "wants whole numbers"),
    ("list:1.5", "wants whole numbers"),
    ("list:1_000", "wants whole numbers"),
    ("list:+5", "wants whole numbers"),
    ("list:٣", "wants whole numbers"),          # a digit int() takes, but not 0-9
    ("list:-1", "wants whole numbers"),
    ("list:3,3", "names seed 3 twice"),
    ("list:3,03", "names seed 3 twice"),
])
def test_a_bad_seed_list_prints_FAIL_and_exits_1_and_writes_no_folder(tmp_path, capsys, seeds, message):
    code, folders = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--seeds", seeds)
    out = capsys.readouterr()
    assert code == 1 and folders == [] and out.out.startswith("FAIL: ") and message in out.out
    assert "Traceback" not in out.out + out.err


def test_the_null_checks_run_on_the_listed_seeds_and_can_fail_a_diagnosis(tmp_path):
    reset_seeds = []

    class AlwaysSucceeds(Env):
        def reset(self, seed):
            reset_seeds.append(seed)
            return super().reset(seed)

        def success(self):
            return True
    code, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--seeds", "list:7,8",
                             env_factory=lambda task, scene: AlwaysSucceeds())
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["diagnosis"] is True and result["passed"] is False
    assert result["null_checks"] == [{"task": "lift", "scene": "standard", "n": 2, "do_nothing": 2, "random": 2}]
    assert reset_seeds == [7, 8] * 3                     # do-nothing, random, then the policy


def test_compare_table_refuses_a_diagnosis_run_the_harness_wrote(tmp_path, capsys):
    _, (folder,) = _score(tmp_path, "--policy", "do-nothing", "--task", "lift", "--seeds", "list:0,1")
    capsys.readouterr()
    tool = Path(__file__).parents[1] / "tools" / "compare_table.py"
    done = subprocess.run([sys.executable, str(tool), str(folder)], capture_output=True, text=True, check=False)
    assert done.returncode == 1 and done.stdout.startswith("FAIL: ") and "diagnosis" in done.stdout
    assert "Traceback" not in done.stdout + done.stderr
