"""H1 seam 4: the gym-style wrapper. Observation 12 values, action 5 deltas, reward for training only; success is the
env's, read from simulator state."""
import numpy as np
import pytest
from teleop_il.evaluation import evaluate
from teleop_il.ik import ArmController

from rll.reach import HORIZON, ReachEnv
from rll.reach_gym import ACTION_SCALE, DeltaPolicy, ReachGym, features
from rll.seeds import DEV_V2, REACH_TRAIN_SEEDS

SEED = REACH_TRAIN_SEEDS[0]


def _delta_expert(gym, arm):
    """An action that moves the commanded arm joints towards the IK solution for the target, at most ACTION_SCALE a step."""
    q = arm.track(gym.env.target, iterations=8)[:5]
    return np.clip((q - gym.commanded) / ACTION_SCALE, -1.0, 1.0)


def test_the_observation_is_the_12_features_and_the_relative_vector_points_at_the_target():
    gym = ReachGym()
    obs = gym.reset(SEED)
    assert obs.shape == (12,) and gym.obs_size == 12 and gym.act_size == 5
    raw = gym.env._obs()
    assert np.array_equal(obs, features(raw))
    assert np.allclose(obs[9:12] / 10.0, raw["target"] - raw["ee"])           # the relative vector is scaled by 10


def test_a_zero_action_holds_the_commanded_pose_and_a_unit_action_moves_it_by_the_scale():
    gym = ReachGym()
    gym.reset(SEED)
    home = gym.commanded.copy()
    gym.step(np.zeros(5))
    assert np.allclose(gym.commanded, home)
    gym.step(np.array([1.0, 0, 0, 0, 0]))
    assert np.isclose(gym.commanded[0] - home[0], ACTION_SCALE)
    gym.step(np.full(5, 7.0))                                                  # out of range: clipped to 1
    assert np.isclose(gym.commanded[0] - home[0], 2 * ACTION_SCALE)


def test_the_commanded_pose_never_leaves_the_joint_limits():
    gym = ReachGym()
    gym.reset(SEED)
    low, high = gym.env.action_bounds
    for _ in range(60):
        gym.step(np.ones(5))
    assert np.all(gym.commanded <= high[:5] + 1e-12) and np.all(gym.commanded >= low[:5] - 1e-12)


def test_the_reward_is_higher_when_the_gripper_gets_closer_and_the_success_step_adds_the_bonus():
    gym = ReachGym()
    arm = ArmController()
    gym.reset(SEED)
    arm.reset()
    rewards, terminated = [], False
    for _ in range(HORIZON):
        _, r, terminated, truncated, _ = gym.step(_delta_expert(gym, arm))
        rewards.append(r)
        if terminated or truncated:
            break
    assert terminated, "the delta-action expert should reach the target inside the horizon"
    assert rewards[-1] > rewards[0]                                           # closer, and the bonus on the last step
    assert gym.env.success()                                                  # terminated means the env says reached


def test_a_do_nothing_episode_is_truncated_at_the_horizon_and_never_terminated():
    gym = ReachGym()
    gym.reset(SEED)
    for k in range(HORIZON):
        _, _, terminated, truncated, info = gym.step(np.zeros(5))
        assert not terminated
        assert truncated == (k == HORIZON - 1)
    assert info["success"] is False


@pytest.mark.parametrize("weights", [{"success_bonus": 1000.0, "dist_scale": 0.0}, {"success_bonus": 1e9, "dist_scale": 1e9},
                                     {"success_bonus": -1e9, "dist_scale": -1e9, "action_penalty": -1e9}])
def test_the_reward_weights_never_decide_success_or_termination(weights):
    gym = ReachGym(**weights)
    gym.reset(SEED)
    for _ in range(HORIZON):
        _, _, terminated, _, info = gym.step(np.zeros(5))
        assert not terminated and info["success"] is False


def test_the_same_actions_end_the_episode_at_the_same_step_whatever_the_weights():
    arm = ArmController()
    ends = []
    for weights in ({}, {"success_bonus": 1e6, "dist_scale": 0.0}, {"success_bonus": -50.0, "dist_scale": 500.0}):
        gym = ReachGym(**weights)
        gym.reset(SEED)
        arm.reset()
        for k in range(HORIZON):
            _, _, terminated, truncated, _ = gym.step(_delta_expert(gym, arm))
            if terminated or truncated:
                break
        ends.append((k, terminated))
    assert ends[0][1] and len(set(ends)) == 1


def test_the_delta_policy_sends_the_same_joint_targets_as_the_gym():
    gym = ReachGym()
    obs_vec = gym.reset(SEED)
    rng = np.random.default_rng(0)
    actions = [rng.uniform(-1, 1, 5) for _ in range(6)]
    env = ReachEnv()
    obs = env.reset(SEED)
    queue = iter(actions)
    policy = DeltaPolicy(lambda vec: next(queue))
    policy.reset()
    for a in actions:
        gym.step(a)
        env.step(policy(obs))
        obs = env._obs()
    assert np.allclose(env.data.ctrl[:5], gym.commanded)
    assert np.isclose(env.data.ctrl[5], gym.env.data.ctrl[5])
    assert obs_vec.shape == (12,)


def test_the_delta_policy_runs_in_the_foundation_scorer():
    policy = DeltaPolicy(lambda vec: np.zeros(5))
    result = evaluate(policy, seeds=DEV_V2[:2], env=ReachEnv())
    assert result.successes == 0 and result.n == 2
