"""H1 seam 8: the checkpoint command: held-out v2 (30000-30099) scored once for the configuration chosen on development v2."""
import json
from pathlib import Path

import pytest
from teleop_il.evaluation import HoldPolicy

from rll.reach_checkpoint import MIN_PER_100, MIN_POLICIES, main
from rll.reach_expert import ReachExpert
from rll.seeds import HELD_OUT_V2

FEW = HELD_OUT_V2[:4]


@pytest.fixture
def dev_result(tmp_path):
    path = tmp_path / "dev.json"
    path.write_text(json.dumps({"passed": True, "seeds": [40000, 40099], "n": 100,
                                "policies": [{"path": p} for p in ("a", "b", "c", "strong", "weak")]}))
    return path


def _run(tmp_path, dev, policies=("a", "b"), factory=lambda path: ReachExpert(), seeds=FEW):
    args = ["--runs-dir", str(tmp_path / "runs"), "--dev-result", str(dev)]
    for p in policies:
        args += ["--policy", p]
    return main(args, seeds=seeds, policy_factory=factory, min_policies=1)


def test_the_bar_is_the_roadmaps_90_of_100_and_the_default_seeds_are_the_held_out_v2_block():
    import inspect
    assert MIN_PER_100 == 90
    assert inspect.signature(main).parameters["seeds"].default == HELD_OUT_V2


def test_every_policy_at_or_above_the_bar_exits_zero_and_the_numbers_are_printed_for_each(tmp_path, dev_result, capsys):
    assert _run(tmp_path, dev_result) == 0
    (folder,) = (tmp_path / "runs").iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert folder.name.endswith("-reach-checkpoint") and result["passed"] is True
    assert [p["path"] for p in result["policies"]] == ["a", "b"] and [p["successes"] for p in result["policies"]] == [4, 4]
    assert result["dev_result"] == str(dev_result) and result["null_problems"] == []
    out = capsys.readouterr().out
    assert "a" in out and "4/4" in out


def test_one_policy_under_the_bar_fails_the_command_and_is_still_reported(tmp_path, dev_result):
    factory = lambda path: HoldPolicy() if path == "weak" else ReachExpert()
    assert _run(tmp_path, dev_result, policies=("strong", "weak"), factory=factory) == 1
    (folder,) = (tmp_path / "runs").iterdir()
    result = json.loads((folder / "result.json").read_text())
    assert result["passed"] is False and [p["successes"] for p in result["policies"]] == [4, 0]
    assert result["policies"][1]["failed_seeds"] == list(FEW)


def test_a_second_checkpoint_of_a_policy_that_was_already_scored_is_refused_however_the_folder_is_spelled(tmp_path, dev_result):
    assert _run(tmp_path, dev_result, policies=("a",)) == 0
    for again in (("a", "c"), ("./a",), (str(Path("a").resolve()),)):
        with pytest.raises(SystemExit):
            _run(tmp_path, dev_result, policies=again)
    assert len(list((tmp_path / "runs").iterdir())) == 1                  # nothing new was written


def test_seeds_that_are_not_the_held_out_v2_block_are_refused(tmp_path, dev_result):
    with pytest.raises(SystemExit):
        _run(tmp_path, dev_result, seeds=(40_000,))


def test_a_missing_or_failed_development_result_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        _run(tmp_path, tmp_path / "nope.json")
    failed = tmp_path / "failed.json"
    failed.write_text(json.dumps({"passed": False}))
    with pytest.raises(SystemExit):
        _run(tmp_path, failed)


def test_a_policy_the_development_result_never_scored_is_refused(tmp_path, dev_result):
    with pytest.raises(SystemExit):
        _run(tmp_path, dev_result, policies=("a", "never-scored"))
    assert not (tmp_path / "runs").exists() or list((tmp_path / "runs").iterdir()) == []


def test_the_checkpoint_needs_the_three_training_seeds_and_refuses_fewer(tmp_path, dev_result):
    assert MIN_POLICIES == 3
    args = ["--runs-dir", str(tmp_path / "runs"), "--dev-result", str(dev_result), "--policy", "a", "--policy", "b"]
    with pytest.raises(SystemExit):
        main(args, seeds=FEW, policy_factory=lambda path: ReachExpert())
    assert not (tmp_path / "runs").exists() or list((tmp_path / "runs").iterdir()) == []      # nothing was scored or written
    assert main(args + ["--policy", "c"], seeds=FEW, policy_factory=lambda path: ReachExpert()) == 0
