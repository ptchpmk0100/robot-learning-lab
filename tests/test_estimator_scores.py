"""E1 seam 3: the estimator_scores command: the camera estimator's error and what it does to the policies' lift rate."""
import json

import pytest
from teleop_il.expert import ExpertPolicy

from rll.estimator_scores import GATE_MAX_RMS, MIN_LIFTS_PER_100, main
from rll.seeds import DEV_V2

FEW = DEV_V2[:4]


def _run(tmp_path, factory=lambda path: ExpertPolicy(), policies=(), seeds=FEW):
    args = ["--runs-dir", str(tmp_path), *[a for p in policies for a in ("--policy", p)]]
    code = main(args, seeds=seeds, policy_factory=factory)
    return code, sorted(tmp_path.iterdir())


def test_the_gate_numbers_are_the_budget_and_the_lift_level_that_defined_it():
    assert GATE_MAX_RMS == 0.002 and MIN_LIFTS_PER_100 == 95


def test_the_command_writes_a_new_folder_with_errors_lifts_and_null_checks_and_exits_zero_when_all_hold(tmp_path, capsys):
    code, (folder,) = _run(tmp_path, policies=("some/policy",))
    assert code == 0 and folder.name.endswith("-estimator-scores")
    result = json.loads((folder / "result.json").read_text())
    assert (folder / "table.txt").read_text() in capsys.readouterr().out
    assert result["seeds"] == [DEV_V2[0], DEV_V2[3]] and result["passed"] is True
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert result["null_problems"] == []
    first = result["first_picture"]                       # the cube at rest, unhidden: the gate reads this
    assert set(first) >= {"rms_mm", "max_mm", "n"} and len(first["rms_mm"]) == 3 and max(first["rms_mm"][:2]) <= GATE_MAX_RMS * 1e3
    assert [p["path"] for p in result["policies"]] == ["expert", "some/policy"]       # the scripted expert is always scored
    for p in result["policies"]:
        assert p["on_camera"]["successes"] == 4 and p["true_state"]["successes"] == 4
        assert set(p["episode_error"]) >= {"rms_mm", "max_mm"}


def test_a_policy_that_lifts_too_rarely_through_the_camera_fails_the_command(tmp_path):
    from teleop_il.evaluation import HoldPolicy
    code, (folder,) = _run(tmp_path, factory=lambda path: HoldPolicy(), policies=("idle",))
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["passed"] is False
    assert result["policies"][1]["on_camera"]["successes"] == 0


def test_a_first_picture_error_above_the_budget_fails_the_command(tmp_path, monkeypatch):
    import rll.estimator_scores as scores
    monkeypatch.setattr(scores, "GATE_MAX_RMS", 1e-9)
    code, (folder,) = _run(tmp_path)
    assert code == 1 and json.loads((folder / "result.json").read_text())["passed"] is False


def test_the_null_checks_run_on_the_camera_env(tmp_path, monkeypatch):
    import rll.estimator_scores as scores
    seen = []
    monkeypatch.setattr(scores, "null_problems", lambda env, seeds: seen.append(type(env).__name__) or ["do-nothing lifted"])
    code, (folder,) = _run(tmp_path)
    assert code == 1 and seen == ["EstimatedEnv"]
    assert json.loads((folder / "result.json").read_text())["null_problems"] == ["do-nothing lifted"]
