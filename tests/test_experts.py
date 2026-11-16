"""S2: the condition-aware expert, judged through the harness (success read from simulator state)."""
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
