import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from teleop_il.evaluation import HoldPolicy, RandomPolicy

from rll import sort_expert

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sort_expert_reactive_check.py"
SPEC = importlib.util.spec_from_file_location("sort_expert_reactive_check", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_check_seeds_exclude_the_tuning_seeds_and_stay_in_the_tune_block():
    assert not set(MODULE.CHECK_SEEDS) & set(range(9900, 9920))
    assert set(MODULE.CHECK_SEEDS) <= set(range(9900, 10000))
    assert len(MODULE.CHECK_SEEDS) == 80


def test_longest_still_counts_the_longest_run_of_small_joint_moves():
    joints = np.zeros((10, 6))
    joints[0:3, 0] = [0, 1, 2]
    joints[3:, 0] = 2.0
    assert MODULE.longest_still(joints, steps=9) == 7


def test_bad_arguments_print_one_fail_line_and_exit_1(capsys):
    for argv in (["--count", "0"], ["--count", "81"], ["--count", "x"]):
        assert MODULE.main(argv) == 1
        assert capsys.readouterr().out.startswith("FAIL:")


def test_reduced_reactive_check_is_a_trial(tmp_path, monkeypatch, capsys):
    bounds = (np.full(6, -0.5), np.full(6, 0.5))
    monkeypatch.setattr(MODULE, "SortEnv", lambda: SimpleNamespace(action_bounds=bounds))
    monkeypatch.setattr(MODULE, "expert_trial", lambda env, seed, expert: (True, 1, 0))

    def null_score(env, seeds, policy):
        assert seeds == MODULE.CHECK_SEEDS[:2]
        if isinstance(policy, HoldPolicy):
            return 0
        assert isinstance(policy, RandomPolicy)
        expected = RandomPolicy(*bounds)
        np.testing.assert_array_equal(policy(None), expected(None))
        return 1

    monkeypatch.setattr(MODULE, "null_score", null_score)
    code = MODULE.main(["--count", "2", "--runs-dir", str(tmp_path)])
    (run,) = tmp_path.iterdir()
    result = json.loads((run / "result.json").read_text())
    assert code == 1 and result["trial"] is True and result["passed"] is False
    (failure,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL:")]
    assert "trial" in failure and "random policy succeeded 1/2" in failure


def test_reduced_closed_loop_check_is_a_trial(tmp_path, monkeypatch, capsys):
    bounds = (np.full(6, -0.5), np.full(6, 0.5))
    monkeypatch.setattr(sort_expert, "SortEnv", lambda: SimpleNamespace(action_bounds=bounds, target_tray="left"))

    def trial(env, seed, policy, noise_mm=0):
        assert seed in sort_expert.SORT_TUNE_SEEDS
        return isinstance(policy, sort_expert.SortExpert), np.zeros(3)

    monkeypatch.setattr(sort_expert, "_trial", trial)
    code = sort_expert.main(["check-closed-loop", "--count", "20", "--runs-dir", str(tmp_path)])
    (run,) = tmp_path.iterdir()
    result = json.loads((run / "run.json").read_text())
    assert code == 1 and result["trial"] is True and result["passed"] is False
    (failure,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL:")]
    assert "trial" in failure
