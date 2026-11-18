"""S2: the condition-aware expert, judged through the harness (success read from simulator state)."""
import pytest
from teleop_il.evaluation import evaluate

from rll.condition import START_POSE, Condition
from rll.condition_env import ConditionEnv
from rll.experts import AwareExpert
from rll.seeds import DEV_V2

TWENTY = DEV_V2[:20]


def test_the_aware_expert_lifts_the_smallest_and_the_largest_cube_on_at_least_18_of_20_seeds():
    for half in (0.015, 0.025):
        env = ConditionEnv(Condition("extreme", half_edge=(half, half)))
        assert evaluate(AwareExpert(), seeds=TWENTY, env=env).successes >= 18


def test_the_aware_expert_lifts_from_the_widest_start_pose_on_at_least_18_of_20_seeds():
    env = ConditionEnv(START_POSE)
    assert evaluate(AwareExpert(), seeds=TWENTY, env=env).successes >= 18


def test_the_aware_expert_reads_the_cube_size_from_the_observation_not_from_the_condition():
    env, expert = ConditionEnv(Condition("small", half_edge=(0.015, 0.015))), AwareExpert()
    expert(env.reset(DEV_V2[0]))
    assert expert.cube_half_edge == 0.015


# ---- A1-03: the reactive expert ----
from teleop_il.expert import APPROACH_STEPS, DESCEND_STEPS, ExpertPolicy

from rll.condition import PUSH, STANDARD
from rll.experts import FOLLOW_UNTIL_STEP, ReactiveExpert

HARD = Condition("hard_push", push_step=(20, 60), push_speed=(0.675, 0.675))       # 0.2 raised by 1.5 three times
LATE = Condition("late_push", push_step=(70, 70), push_speed=(0.675, 0.675))       # lands during the descent


def test_the_reactive_expert_follows_the_cube_until_the_gripper_starts_closing():
    assert FOLLOW_UNTIL_STEP == APPROACH_STEPS + DESCEND_STEPS == 85


@pytest.mark.slow
def test_the_reactive_expert_lifts_a_strongly_pushed_cube_where_the_foundation_expert_mostly_does_not():
    env = ConditionEnv(HARD)
    assert evaluate(ReactiveExpert(), seeds=TWENTY, env=env).successes >= 18
    assert evaluate(ExpertPolicy(), seeds=TWENTY, env=env).successes <= 10


def test_the_reactive_expert_also_follows_a_cube_pushed_while_the_gripper_is_already_descending():
    assert evaluate(ReactiveExpert(), seeds=TWENTY, env=ConditionEnv(LATE)).successes >= 18


def test_the_reactive_expert_still_lifts_an_unpushed_cube():
    assert evaluate(ReactiveExpert(), seeds=TWENTY, env=ConditionEnv(STANDARD)).successes >= 18


def test_the_reactive_expert_reads_the_cube_size_from_the_observation_like_the_aware_expert():
    env, expert = ConditionEnv(Condition("small", half_edge=(0.015, 0.015))), ReactiveExpert()
    expert(env.reset(DEV_V2[0]))
    assert expert.cube_half_edge == 0.015


# ---- review fix: the size read must not be one noisy reading ----
def test_under_noise_the_reactive_expert_averages_the_resting_cubes_height_over_the_hover_instead_of_trusting_one_reading():
    noisy = Condition("small_noisy", half_edge=(0.015, 0.015), obs_noise=(0.01, 0.01))
    for seed in DEV_V2[:10]:
        env, expert = ConditionEnv(noisy), ReactiveExpert()
        obs = env.reset(seed)
        for _ in range(APPROACH_STEPS):
            obs = env.step(expert(obs))
        assert abs(expert.cube_half_edge - 0.015) < 0.005            # one reading is off by 10 mm (1 sigma) or more


def test_the_aware_expert_still_reads_the_size_from_the_first_observation_alone():
    env, expert = ConditionEnv(Condition("small", half_edge=(0.015, 0.015))), AwareExpert()
    obs = env.reset(DEV_V2[0])
    expert(obs)
    assert expert.cube_half_edge == 0.015
