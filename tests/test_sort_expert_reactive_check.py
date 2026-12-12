import importlib.util
from pathlib import Path

import numpy as np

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
