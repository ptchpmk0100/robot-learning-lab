"""I1 T2-T4: the ROS 2 lock-step run must equal the vendor C++ rollout, and the check must fail loudly when it should.

Fast tests: the comparison function (S1) and the seed block (S5). Slow tests: the whole command on 10 seeds (S3) and with
a fault in the policy node (S4); the 100-seed run is by hand (README)."""
import dataclasses

import pytest
from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS

from rll import ros2_parity as rp
from rll import ros2_workspace as ws
from rll import seeds as rll_seeds

ROW = rp.Row(seed=20000, success=True, cube_z=0.123456789, lift=0.1, steps=77)


def rows(n=3, **change):
    out = [dataclasses.replace(ROW, seed=20000 + i) for i in range(n)]
    out[1] = dataclasses.replace(out[1], **change)
    return out


# ---- S1: the comparison -----------------------------------------------------------------------------------------------
def test_identical_results_are_equal():
    c = rp.compare_results(rows(), rows())
    assert c.problems == [] and c.equal == 3 and c.n == 3 and c.max_height_gap == 0.0


def test_a_flipped_success_is_a_problem():
    c = rp.compare_results(rows(), rows(success=False))
    assert c.equal == 2 and any("20001" in p and "success" in p for p in c.problems)


def test_height_gap_above_tolerance_is_a_problem_and_below_is_not():
    assert rp.compare_results(rows(), rows(cube_z=ROW.cube_z + 5e-7)).problems == []
    c = rp.compare_results(rows(), rows(cube_z=ROW.cube_z + 2e-6))
    assert c.equal == 2 and any("cube height" in p for p in c.problems)
    assert abs(c.max_height_gap - 2e-6) < 1e-12


def test_a_different_step_count_is_a_problem():
    c = rp.compare_results(rows(), rows(steps=78))
    assert c.equal == 2 and any("steps" in p for p in c.problems)


def test_a_missing_extra_or_duplicate_seed_is_a_problem():
    assert any("missing" in p for p in rp.compare_results(rows(3), rows(3)[:2]).problems)
    assert any("extra" in p for p in rp.compare_results(rows(3)[:2], rows(3)).problems)
    dup = rows(3) + [rows(3)[0]]
    assert any("twice" in p for p in rp.compare_results(rows(3), dup).problems)


def test_no_ros_results_at_all_is_a_problem_not_a_pass():
    c = rp.compare_results(rows(), [])
    assert c.equal == 0 and c.problems


def test_an_empty_vendor_side_cannot_pass():
    assert rp.compare_results([], []).problems


def test_nan_height_is_a_problem():
    assert rp.compare_results(rows(), rows(cube_z=float("nan"))).problems


# ---- S5: seeds ---------------------------------------------------------------------------------------------------------
def test_parity_seeds_are_the_development_block_and_touch_no_scored_or_training_block():
    assert tuple(rp.PARITY_SEEDS) == tuple(DEV_SEEDS)
    s = set(rp.PARITY_SEEDS)
    assert not s & set(HELD_OUT_SEEDS) and not s & set(rll_seeds.HELD_OUT_V2) and min(s) >= 10_000
    for name in dir(rll_seeds):
        block = getattr(rll_seeds, name)
        if name.isupper() and isinstance(block, tuple):
            assert not s & set(block), f"parity seeds overlap {name}"


# ---- S3 and S4: the real thing -----------------------------------------------------------------------------------------
needs_ros = pytest.mark.skipif(not ws.ros_available(),
                               reason="ROS 2 Jazzy (ros2, colcon) is not installed on this machine: ROS checks cannot run")


@pytest.mark.slow
@needs_ros
def test_ros_lock_step_equals_the_vendor_rollout_on_ten_seeds(tmp_path, capsys):
    code = rp.main(["--n", "10", "--runs-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "equal on 10/10 seeds" in out and "ROS 2 parity: PASS" in out
    assert "do-nothing 0/10" in out


@pytest.mark.slow
@needs_ros
def test_a_stale_command_fails_the_check_loudly(tmp_path, capsys):
    code = rp.main(["--n", "10", "--runs-dir", str(tmp_path), "--fault", "stale-command"])
    out = capsys.readouterr().out
    assert code != 0 and "ROS 2 parity: FAIL" in out


@pytest.mark.slow
@needs_ros
def test_a_dropped_command_fails_the_check_loudly_not_by_hanging(tmp_path, capsys):
    code = rp.main(["--n", "3", "--runs-dir", str(tmp_path), "--fault", "drop-command", "--step-timeout", "2"])
    out = capsys.readouterr().out
    assert code != 0 and "ROS 2 parity: FAIL" in out and "missing" in out
