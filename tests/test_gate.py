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


# ---- A1-03: the push-strength rule, written before the run ----
from rll.condition import PUSH
from rll.gate import PUSH_MAX_FOUNDATION, PUSH_MAX_RAISES, PUSH_RAISE_FACTOR, strengthen


def test_the_push_strength_rule_is_the_one_written_before_the_run():
    assert (PUSH_MAX_FOUNDATION, PUSH_RAISE_FACTOR, PUSH_MAX_RAISES) == (50, 1.5, 3)


def _foundation_lifts_below_speed(limit: float):
    return lambda c: _result(100 if c.push_speed[1] < limit else 10)


def test_a_push_the_foundation_expert_already_fails_is_kept_at_the_starting_strength():
    cond, raises, result = strengthen(PUSH, lambda c: _result(50))
    assert (cond, raises, result.successes) == (PUSH, 0, 50)             # 50 of 100 is allowed, 51 is not


def test_a_push_the_foundation_expert_still_lifts_is_raised_by_a_factor_of_1_5_until_it_does_not():
    cond, raises, _ = strengthen(PUSH, _foundation_lifts_below_speed(0.4))
    assert raises == 2 and cond.push_speed == pytest.approx((0.45, 0.45))     # 0.2, 0.3 lift; 0.45 does not


def test_the_raising_stops_after_three_raises_and_reports_the_last_strength_tried():
    cond, raises, result = strengthen(PUSH, lambda c: _result(100))
    assert raises == 3 and cond.push_speed == pytest.approx((0.675, 0.675)) and result.successes == 100


def test_the_rule_only_raises_it_never_loosens_the_gate():
    seen = []
    strengthen(PUSH, lambda c: seen.append(c.push_speed[1]) or _result(100))
    assert seen == sorted(seen) and len(seen) == 4
