"""D2: the latency_scores command: one policy scored at each injected delay on development v2 seeds, with null checks and
a check that delay 0 changes nothing."""
import json

import pytest
from teleop_il.evaluation import HoldPolicy
from teleop_il.expert import ExpertPolicy

import rll.latency_scores as ls
from rll.latency_scores import main
from rll.seeds import DEV_V2

FEW = DEV_V2[:3]
LEVELS = (0, 100, 300)


def expert_until(limit_ms):
    """A stand-in whose score falls with the delay: the expert up to `limit_ms`, then a policy that does nothing."""
    return lambda path, steps: ExpertPolicy() if steps * 50 <= limit_ms else HoldPolicy()


def run(tmp_path, factory, plain=lambda path: ExpertPolicy(), policies=("some/policy",), levels=LEVELS):
    code = main(["--runs-dir", str(tmp_path), *[a for p in policies for a in ("--policy", p)]],
                seeds=FEW, levels_ms=levels, policy_factory=factory, plain_factory=plain)
    return code, sorted(tmp_path.iterdir())


def test_each_delay_is_scored_and_written_to_a_new_folder(tmp_path, capsys):
    code, (folder,) = run(tmp_path, expert_until(100))
    assert code == 0 and folder.name.endswith("-latency-scores")
    result = json.loads((folder / "result.json").read_text())
    (policy,) = result["policies"]
    assert [(d["delay_ms"], d["successes"], d["n"]) for d in policy["delays"]] == [(0, 3, 3), (100, 3, 3), (300, 0, 3)]
    assert [d["delay_steps"] for d in policy["delays"]] == [0, 2, 6]
    assert result["seeds"] == [DEV_V2[0], DEV_V2[2]] and result["levels_ms"] == list(LEVELS) and result["passed"] is True
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    table = (folder / "table.txt").read_text()
    assert table in capsys.readouterr().out and "300" in table and "0/3" in table and "3/3" in table


def test_null_checks_are_recorded_and_a_failing_one_makes_the_command_fail(tmp_path, monkeypatch):
    code, (folder,) = run(tmp_path, expert_until(300))
    assert code == 0 and json.loads((folder / "result.json").read_text())["null_problems"] == []
    monkeypatch.setattr(ls, "null_problems", lambda env, seeds: ["do-nothing policy succeeded 1/3"])
    code, (second,) = run(tmp_path / "again", expert_until(300))
    result = json.loads((second / "result.json").read_text())
    assert code == 1 and result["passed"] is False and result["null_problems"] == ["do-nothing policy succeeded 1/3"]


def test_a_delay_zero_that_differs_from_the_plain_policy_fails_loudly(tmp_path):
    code, (folder,) = run(tmp_path, lambda path, steps: HoldPolicy())          # delay 0 does nothing; the plain policy lifts
    result = json.loads((folder / "result.json").read_text())
    assert code == 1 and result["policies"][0]["delay0_matches_plain"] is False and result["passed"] is False


def test_a_matching_delay_zero_is_recorded(tmp_path):
    _, (folder,) = run(tmp_path, expert_until(0))
    assert json.loads((folder / "result.json").read_text())["policies"][0]["delay0_matches_plain"] is True


def test_the_levels_must_start_at_zero_and_be_whole_control_steps(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, expert_until(0), levels=(50, 100))
    with pytest.raises(ValueError):
        run(tmp_path, expert_until(0), levels=(0, 75))


def test_several_policies_are_each_scored_at_every_delay(tmp_path):
    code, (folder,) = run(tmp_path, expert_until(100), policies=("a", "b"))
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and [p["path"] for p in result["policies"]] == ["a", "b"]
    assert all(len(p["delays"]) == 3 for p in result["policies"])


def test_the_default_levels_are_zero_to_300_ms_and_the_seeds_are_development_v2():
    assert ls.LEVELS_MS == (0, 50, 100, 150, 200, 250, 300)
    assert ls.DEV_V2 == tuple(range(40_000, 40_100))


def test_the_module_runs_as_a_command_without_pythonpath():
    import os
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-m", "rll.latency_scores", "--help"], check=False, capture_output=True,
                          text=True,
                          env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert done.returncode == 0 and "--policy" in done.stdout


def test_a_real_policy_folder_scores_through_the_real_delayed_policy(tmp_path):
    folder = "vendor/teleop-il/models/state_policy_v2/copies_seed0"      # shipped with the pinned foundation
    code = main(["--runs-dir", str(tmp_path), "--policy", folder], seeds=DEV_V2[:2], levels_ms=(0, 300))
    (out,) = tmp_path.iterdir()
    policy = json.loads((out / "result.json").read_text())["policies"][0]
    assert code == 0 and policy["delay0_matches_plain"] is True and policy["delays"][0]["successes"] == 2


def test_the_scene_option_scores_on_that_condition_and_records_it(tmp_path, monkeypatch):
    seen = []
    real = ls.ConditionEnv
    monkeypatch.setattr(ls, "ConditionEnv", lambda c: seen.append(c.name) or real(c))
    code = main(["--runs-dir", str(tmp_path), "--policy", "p", "--scene", "push"], seeds=FEW, levels_ms=(0,),
                policy_factory=expert_until(0), plain_factory=lambda path: ExpertPolicy())
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["condition"] == "push" and set(seen) == {"push"}
    assert "--scene" in result["command"]


def test_the_default_scene_is_standard_and_an_unknown_scene_is_refused(tmp_path):
    _, (folder,) = run(tmp_path, expert_until(0), levels=(0,))
    assert json.loads((folder / "result.json").read_text())["condition"] == "standard"
    with pytest.raises(SystemExit):
        main(["--runs-dir", str(tmp_path), "--policy", "p", "--scene", "conveyor"], seeds=FEW, levels_ms=(0,),
             policy_factory=expert_until(0), plain_factory=lambda path: ExpertPolicy())


def test_the_delay_option_chooses_the_levels_and_they_must_start_at_zero(tmp_path):
    code = main(["--runs-dir", str(tmp_path), "--policy", "p", "--delay-ms", "0", "--delay-ms", "200"], seeds=FEW,
                policy_factory=expert_until(100), plain_factory=lambda path: ExpertPolicy())
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["levels_ms"] == [0, 200]
    assert [d["successes"] for d in result["policies"][0]["delays"]] == [3, 0]
    with pytest.raises(ValueError):
        main(["--runs-dir", str(tmp_path / "x"), "--policy", "p", "--delay-ms", "100"], seeds=FEW,
             policy_factory=expert_until(100), plain_factory=lambda path: ExpertPolicy())
