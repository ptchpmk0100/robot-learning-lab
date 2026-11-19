"""J1 seam S3: faults on a policy's commands (what the safety filter is there to stop), reproducible per episode."""
import numpy as np
import pytest
from teleop_il.env import HOME_ARM, HOME_GRIPPER, Env
from teleop_il.expert import ExpertPolicy

from rll.command_faults import FAULTS, FaultedPolicy
from rll.limit_monitor import MonitoredEnv
from rll.limits import Limits

HOME = np.array([*HOME_ARM, HOME_GRIPPER])
LIMITS = Limits.default()


class Fixed:
    def __call__(self, obs):
        return HOME.copy()


def obs_at(joints):
    return {"joint_pos": np.asarray(joints, float), "cube_pose": np.zeros(7), "time": 0.0}


def commands(fault, episodes=2, steps=250, start=HOME, **kwargs):
    policy = FaultedPolicy(Fixed(), fault, LIMITS, **kwargs)
    out = []
    for _ in range(episodes):
        policy.reset()
        out.append(np.array([policy(obs_at(start)) for _ in range(steps)]))
    return out


def test_the_three_faults_are_named():
    assert FAULTS == ("noise", "spike", "gain")
    with pytest.raises(ValueError, match="unknown fault"):
        FaultedPolicy(Fixed(), "wobble", LIMITS)


@pytest.mark.parametrize("fault", FAULTS)
def test_a_fault_repeats_exactly_for_the_same_episode_and_differs_between_episodes(fault):
    again = commands(fault)
    first, second = commands(fault)
    assert np.array_equal(first, again[0]) and np.array_equal(second, again[1])
    assert fault == "gain" or not np.array_equal(first, second)          # gain is the same function of the observation


def test_noise_is_gaussian_on_all_six_targets():
    (episode,) = commands("noise", episodes=1, steps=2000)
    assert np.allclose((episode - HOME).std(axis=0), 0.05, atol=0.005)
    assert abs((episode - HOME).mean()) < 0.01


def test_a_spike_replaces_three_consecutive_commands_inside_the_range():
    (episode,) = commands("spike", episodes=1, steps=250)
    changed = np.flatnonzero(np.any(episode != HOME, axis=1))
    assert len(changed) == 3 and np.array_equal(changed, np.arange(changed[0], changed[0] + 3))
    assert 20 <= changed[0] <= 200
    assert np.all(episode[changed] >= np.array(LIMITS.low)) and np.all(episode[changed] <= np.array(LIMITS.high))


def test_gain_multiplies_the_arm_error_by_four_and_leaves_the_gripper_alone():
    start = HOME.copy()
    start[:5] -= 0.1
    (episode,) = commands("gain", episodes=1, steps=1, start=start)
    assert np.allclose(episode[0][:5], start[:5] + 4 * 0.1) and episode[0][5] == HOME[5]


def test_unfiltered_faults_break_the_speed_and_workspace_limits_of_a_policy_that_works():
    seen = {"speed": 0, "workspace": 0}
    for fault in ("spike", "gain"):
        env = MonitoredEnv(Env(), LIMITS)
        policy = FaultedPolicy(ExpertPolicy(), fault, LIMITS)
        for seed in (40_000, 40_001):
            obs = env.reset(seed)
            policy.reset()
            for _ in range(300):
                obs = env.step(policy(obs))
                if env.success():
                    break
        for key in seen:
            seen[key] += env.violations()[key]
    assert seen["speed"] > 0 and seen["workspace"] > 0
