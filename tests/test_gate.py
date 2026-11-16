"""S2: the expert gate, the halving rule and the null checks, through their public functions."""
import pytest
from teleop_il.evaluation import EvalResult, wilson_interval

from rll.condition import STANDARD, TURNED
from rll.condition_env import ConditionEnv
from rll.gate import GATE_MIN_SUCCESSES, calibrate, null_problems
from rll.seeds import DEV_V2


def _result(successes: int, n: int = 100) -> EvalResult:
    lo, hi = wilson_interval(successes, n)
    return EvalResult(successes, n, successes / n, lo, hi, (True,) * successes + (False,) * (n - successes))


def _solvable_when_yaw_at_most(limit: float):
    return lambda condition: _result(100 if condition.yaw_deg[1] <= limit else 40)


def test_the_gate_is_90_of_100_exactly():
    assert GATE_MIN_SUCCESSES == 90
    assert calibrate(TURNED, lambda c: _result(90)).status == "kept"
    answers = iter([_result(89), _result(100)])
    assert calibrate(TURNED, lambda c: next(answers)).halvings == 1      # 89 misses the gate, 100 after one halving


def test_a_condition_that_passes_first_time_is_kept_unchanged():
    report = calibrate(TURNED, _solvable_when_yaw_at_most(45.0))
    assert (report.status, report.halvings, report.condition) == ("kept", 0, TURNED)


def test_a_condition_failing_twice_is_halved_twice_and_the_final_range_is_recorded():
    report = calibrate(TURNED, _solvable_when_yaw_at_most(11.25))
    assert (report.status, report.halvings) == ("kept", 2)
    assert report.condition.yaw_deg == (-11.25, 11.25)
    assert report.initial == TURNED


def test_a_condition_failing_after_three_halvings_is_dropped_and_reported():
    report = calibrate(TURNED, _solvable_when_yaw_at_most(0.0))
    assert (report.status, report.halvings) == ("dropped", 3)
    assert report.condition.yaw_deg == (-5.625, 5.625)


def test_standard_is_never_halved_it_either_passes_or_fails_the_run():
    report = calibrate(STANDARD, lambda c: _result(10))
    assert (report.status, report.halvings) == ("failed", 0)


def test_null_checks_pass_on_a_turned_cube_small_sample():
    assert null_problems(ConditionEnv(TURNED), DEV_V2[:10]) == []


def test_a_broken_harness_that_calls_every_episode_a_success_fails_loudly():
    class AlwaysSucceeds(ConditionEnv):
        def success(self) -> bool:
            return True

    problems = null_problems(AlwaysSucceeds(TURNED), DEV_V2[:10])
    assert any("do-nothing" in p for p in problems) and any("random" in p for p in problems)
