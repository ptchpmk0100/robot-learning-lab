"""S1/P1: `rll.policy_video` replays scored episodes of a policy and films them with a normal full-resolution camera. The policy
still sees its own 96x128 camera; each clip's label is the simulator's flag in the replay, and a replay that disagrees with the
harness is a FAIL."""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from teleop_il.env import Env
from teleop_il.expert import ExpertPolicy

from rll import policy_video
from rll.seeds import DEV_V2

GOOD, BAD = DEV_V2[0], DEV_V2[1]
POLICY = "pipe:stand-in"


def _checker():
    path = Path(__file__).parents[1] / "tools/check_videos.py"
    spec = importlib.util.spec_from_file_location("check_videos", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _harness(folder: Path, failed) -> Path:
    def cell(policy, failed_seeds):
        return {"policy": policy, "task": "lift", "paraphrase": 0, "sentence": "Pick up the green cube and lift it.",
                "scene": "standard", "n": 100, "successes": 100 - len(failed_seeds), "failed_seeds": failed_seeds,
                "latency_ms": {"p50": 1.0, "p95": 2.0, "calls": 10}}

    folder.mkdir(parents=True)
    (folder / "result.json").write_text(json.dumps({
        "seed_block": "dev", "seeds": [40000, 40099], "n": 100, "policies": ["do-nothing", POLICY],
        "cells": [cell("do-nothing", list(DEV_V2)), cell(POLICY, list(failed))],
        "null_checks": [{"task": "lift", "scene": "standard", "n": 100, "do_nothing": 0, "random": 0}],
        "null_problems": [], "passed": True}))
    return folder


class ExpertOnOneSeed:
    """The expert on the episode whose cube starts where seed GOOD puts it, and does nothing on any other."""
    needs_image = True

    def __init__(self):
        env = Env()
        self.good_xy = env.reset(GOOD)["cube_pose"][:2]
        self.image_shapes = set()
        self.reset()

    def reset(self):
        self.inner, self.first = None, True

    def __call__(self, obs):
        self.image_shapes.add(obs["image"].shape)
        if self.first:
            self.first = False
            if np.allclose(obs["cube_pose"][:2], self.good_xy):
                self.inner = ExpertPolicy()
                self.inner.reset()
        return np.array(obs["joint_pos"]) if self.inner is None else self.inner(obs)


class Policies:
    def __init__(self, policy):
        self.policy, self.closed = policy, 0

    def __call__(self):
        return self

    def get(self, spec, task, env):
        assert spec == POLICY
        return self.policy

    def close(self):
        self.closed += 1


def _size(path: Path) -> str:
    done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def test_the_seeds_filmed_are_the_lowest_that_succeeded_and_the_lowest_that_failed():
    assert policy_video.chosen_seeds([40000, 40001, 40003]) == (40002, 40000)
    assert policy_video.chosen_seeds([40005, 40001]) == (40000, 40001)


@pytest.mark.parametrize("failed", [[], list(DEV_V2)])
def test_a_policy_that_never_fails_or_never_succeeds_is_refused(failed):
    with pytest.raises(policy_video.Bad):
        policy_video.chosen_seeds(failed)


def test_clips_are_full_size_while_the_policy_sees_its_own_camera_and_the_checker_passes(tmp_path, capsys):
    harness = _harness(tmp_path / "harness", DEV_V2[1:])
    policies = Policies(ExpertOnOneSeed())

    code = policy_video.main(["--harness", str(harness), "--size", "320x240", "--runs-dir", str(tmp_path / "runs")],
                             policies_factory=policies)

    assert code == 0, capsys.readouterr().out
    (folder,) = (tmp_path / "runs").iterdir()
    assert folder.name.endswith("-policy-video")
    assert policies.policy.image_shapes == {(96, 128, 3)}
    assert policies.closed == 1
    manifest = json.loads((folder / "manifest-lift.json").read_text())
    assert [(c["seed"], c["label"], c["policy"], c["task"]) for c in manifest["clips"]] == [
        (GOOD, "success", POLICY, "lift"), (BAD, "failure", POLICY, "lift")]
    assert [_size(folder / c["file"]) for c in manifest["clips"]] == ["320,240", "320,240"]
    assert _checker().main([str(folder / "manifest-lift.json")]) == 0


def test_a_replay_that_disagrees_with_the_harness_fails_and_keeps_the_simulator_label(tmp_path, capsys):
    harness = _harness(tmp_path / "harness", [s for s in DEV_V2 if s != BAD])      # the harness says BAD succeeded

    code = policy_video.main(["--harness", str(harness), "--size", "64x48", "--runs-dir", str(tmp_path / "runs")],
                             policies_factory=Policies(ExpertOnOneSeed()))

    out = capsys.readouterr().out
    assert code == 1
    assert f"DISAGREE: lift seed {BAD}: replay failure, harness success" in out
    (folder,) = (tmp_path / "runs").iterdir()
    manifest = folder / "manifest-lift.json"
    assert {c["seed"]: c["label"] for c in json.loads(manifest.read_text())["clips"]}[BAD] == "failure"
    assert _checker().main([str(manifest)]) == 1


@pytest.mark.parametrize("text", ["{", "[]", json.dumps({"seed_block": "dev"})])
def test_a_malformed_harness_result_fails_without_a_traceback_or_a_run_folder(tmp_path, capsys, text):
    (tmp_path / "harness").mkdir()
    (tmp_path / "harness/result.json").write_text(text)

    code = policy_video.main(["--harness", str(tmp_path / "harness"), "--runs-dir", str(tmp_path / "runs")])

    captured = capsys.readouterr()
    assert code == 1 and captured.out.startswith("FAIL: ") and "Traceback" not in captured.out + captured.err
    assert not (tmp_path / "runs").exists()


def test_two_harness_folders_for_one_task_are_refused_before_anything_runs(tmp_path, capsys):
    first = _harness(tmp_path / "a", DEV_V2[1:])
    second = _harness(tmp_path / "b", DEV_V2[1:])

    code = policy_video.main(["--harness", str(first), "--harness", str(second), "--runs-dir", str(tmp_path / "runs")])

    assert code == 1 and capsys.readouterr().out.startswith("FAIL: ")
    assert not (tmp_path / "runs").exists()
