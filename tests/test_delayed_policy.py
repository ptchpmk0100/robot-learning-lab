"""D2: a policy whose chunks arrive late. Seam: the harness policy (obs dict -> 6 joint targets), with the controller
and the network replaced by exact stand-ins so the timing can be read off the output."""
import numpy as np
import pytest
from teleop_il.env import CONTROL_DT
from teleop_il.policy_v2 import CHUNK, PolicyV2

from rll.delayed_policy import DelayedPolicyV2, delay_steps


class Stub:
    """The controller: the gripper frame is joints[:3], and a command is the target and the closed flag, readable."""

    def gripper_position(self, joints):
        return np.asarray(joints, float)[:3]

    def command(self, joints, target, closed):
        return np.r_[np.asarray(target, float), 3 * [float(closed)]]


def network(x):
    """A chunk that depends on the observation: move i is (i+1) times the observation's first value; closed logit from
    the second value. (B, 6) -> (B, CHUNK, 4)."""
    x = np.asarray(x, float)
    i = np.arange(1, CHUNK + 1)[None, :, None]
    moves = np.concatenate([i * x[:, None, :1], 0 * i * x[:, None, :1], 0 * i * x[:, None, :1]], axis=-1)
    logit = (x[:, None, 1:2] * np.ones((1, CHUNK, 1))) * 10
    return np.concatenate([moves, logit], axis=-1)


def obs_at(t):
    joints = np.array([0.01 + 0.001 * t, 0.5 * np.sin(t / 3 + 1), 0.1, 0.0, 0.0, 0.0])
    return {"joint_pos": joints, "cube_pose": np.array([0.2, 0.0, 0.02, 1, 0, 0, 0.0]), "time": t * CONTROL_DT}


def observe(obs, joints, ee):
    return (np.r_[joints[:2], 0, 0, 0, 0][None],)


def run(policy, steps=40):
    policy.reset()
    return np.array([policy(obs_at(t)) for t in range(steps)])


def make(cls, **kw):
    delay = kw.pop("delay_steps", None)
    args = (network,) if delay is None else (network, delay)
    return cls(*args, controller=Stub(), observe=observe, **kw)


@pytest.mark.parametrize("execute", ["ensemble", 5])
def test_with_no_delay_every_command_equals_the_plain_policys(execute):
    plain, delayed = make(PolicyV2, execute=execute), make(DelayedPolicyV2, delay_steps=0, execute=execute)
    assert np.array_equal(run(plain), run(delayed))


@pytest.mark.parametrize("execute", ["ensemble", 5])
def test_until_the_first_chunk_arrives_the_arm_holds_the_pose_it_started_in(execute):
    out = run(make(DelayedPolicyV2, delay_steps=3, execute=execute), steps=6)
    assert np.array_equal(out[:3], np.tile(obs_at(0)["joint_pos"], (3, 1)))
    assert not np.array_equal(out[3], out[0])


def test_the_chunk_requested_at_step_zero_is_played_from_index_k_when_it_arrives_at_step_k():
    k = 4
    out = run(make(DelayedPolicyV2, delay_steps=k, execute=100), steps=k + 2)       # one request only (re-plan every 100)
    o0 = obs_at(0)["joint_pos"]
    chunk = network(observe(None, o0, None)[0])[0]
    # the target is where the gripper was at the request plus the move at index k, not the move at index 0
    assert np.allclose(out[k, :3], o0[:3] + chunk[k, :3])
    assert np.allclose(out[k + 1, :3], o0[:3] + chunk[k + 1, :3])


def test_an_ensemble_blends_only_the_chunks_that_have_arrived():
    k = 2
    policy = make(DelayedPolicyV2, delay_steps=k, m=0.0)          # m = 0: a plain mean of the arrived chunks
    out = run(policy, steps=8)
    t = 6
    expected = np.mean([obs_at(s)["joint_pos"][:3] + network(observe(None, obs_at(s)["joint_pos"], None)[0])[0][t - s, :3]
                        for s in range(0, t - k + 1)], axis=0)       # requests from step 0 to t - k
    assert np.allclose(out[t, :3], expected)


def test_a_longer_delay_changes_the_commands_and_the_hysteresis_still_applies():
    a = run(make(DelayedPolicyV2, delay_steps=0))
    b = run(make(DelayedPolicyV2, delay_steps=4))
    assert not np.array_equal(a, b)
    assert set(np.unique(b[:, 3:])) <= {0.0, 1.0}                  # the closed flag is a flag


def test_reset_forgets_pending_chunks_and_the_held_pose():
    policy = make(DelayedPolicyV2, delay_steps=3)
    first = run(policy, steps=10)
    second = run(policy, steps=10)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("ms, steps", [(0, 0), (50, 1), (150, 3), (300, 6)])
def test_milliseconds_become_whole_control_steps(ms, steps):
    assert delay_steps(ms) == steps


@pytest.mark.parametrize("ms", [-50, 25, 75.5, 1000.0 / 3])
def test_a_delay_that_is_not_a_whole_number_of_control_steps_is_refused(ms):
    with pytest.raises(ValueError):
        delay_steps(ms)


def test_a_negative_step_count_is_refused():
    with pytest.raises(ValueError):
        make(DelayedPolicyV2, delay_steps=-1)


def test_the_control_step_is_fifty_milliseconds():
    assert round(CONTROL_DT * 1000) == 50          # the unit the delay levels are written in
