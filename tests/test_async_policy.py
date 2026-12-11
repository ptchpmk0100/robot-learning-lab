"""P5-04 (D3): the asynchronous executor. One inference in flight, the answer d control steps late, and at d = 0 the
same commands as the synchronous `PolicyV2(execute=s)`."""
import numpy as np
import pytest
from teleop_il.env import Env
from teleop_il.policy_v2 import CHUNK, PolicyV2

from rll.async_policy import MODES, AsyncPolicy


class FakeController:
    """The gripper position is the first three joints; a command is the target, then the gripper state, then 0, 0."""

    def gripper_position(self, joints):
        return np.asarray(joints, float)[:3]

    def command(self, joints, target, closed):
        return np.r_[target, float(closed), 0.0, 0.0]


class CountingChunks:
    """A network stand-in that records the step of each call; move i of every chunk is (i, call number, 0), closed."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        out = np.zeros((1, CHUNK, 4))
        out[0, :, 0] = np.arange(CHUNK)
        out[0, :, 1] = self.calls
        out[0, :, 3] = 10.0
        self.calls += 1
        return out


def obs_at(pos):
    return {"joint_pos": np.r_[pos, 0.0, 0.0, 0.0], "cube_pose": np.r_[0.2, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0]}


def play(policy, steps, pos=lambda t: (0.0, 0.0, 0.0)):
    policy.reset()
    return [policy(obs_at(pos(t))) for t in range(steps)]


def async_fake(d, s, mode, m=0.01):
    chunks = CountingChunks()
    return AsyncPolicy(chunks, d, s, mode, m=m, controller=FakeController()), chunks


def test_the_modes_are_named():
    assert set(MODES) >= {"sync", "naive", "ensemble"}


@pytest.mark.parametrize("d,s", [(0, 5), (2, 5), (4, 10), (6, 10)])
def test_naive_requests_every_s_steps_with_one_request_in_flight_and_holds_until_the_first_chunk(d, s):
    policy, chunks = async_fake(d, s, "naive")
    commands = play(policy, 3 * s + d)
    assert all(np.array_equal(c[:3], [0.0, 0.0, 0.0]) and c[3] == 0.0 for c in commands[:d])     # held start pose
    for t in range(d, len(commands)):
        k = (t - d) // s                       # the newest chunk that has arrived by step t
        assert commands[t][1] == k and commands[t][0] == t - k * s           # played at index t - request step
    assert chunks.calls == len(range(0, len(commands), s))


def test_naive_anchors_each_chunk_at_the_gripper_position_seen_at_the_request():
    policy, _ = async_fake(2, 5, "naive")
    commands = play(policy, 12, pos=lambda t: (0.0, 0.0, float(t)))
    assert commands[3][2] == 0.0 and commands[6][2] == 0.0      # chunk asked at step 0 (arrives at 2)
    assert commands[7][2] == 5.0 and commands[11][2] == 5.0     # chunk asked at step 5 (arrives at 7), z seen then was 5


def test_sync_blocking_holds_the_last_command_while_it_waits_then_plays_from_the_start_of_the_chunk():
    d, s = 3, 5
    policy, chunks = async_fake(d, s, "sync")
    commands = play(policy, 2 * (s + d) + 2)
    assert all(c[0] == 0.0 and c[3] == 0.0 for c in commands[:d])           # nothing yet: the start pose
    assert [c[0] for c in commands[d:d + s]] == [0.0, 1.0, 2.0, 3.0, 4.0]     # index 0 is played when the chunk lands
    assert all(np.array_equal(c, commands[d + s - 1]) for c in commands[d + s:2 * d + s])   # waits, holding
    assert commands[2 * d + s][0] == 0.0 and commands[2 * d + s][1] == 1.0
    assert chunks.calls == 3                                                   # requests at 0, s + d, 2 (s + d)


def test_ensemble_blends_every_live_chunk_that_has_arrived():
    m = 0.5
    policy, _ = async_fake(1, 2, "ensemble", m=m)
    commands = play(policy, 6)
    # at step 5 the chunks asked at 0, 2 have arrived (the one asked at 4 arrives at 5 too): indices 5, 3, 1
    w = np.exp(-m * np.arange(3))
    assert commands[5][0] == pytest.approx((w * [5.0, 3.0, 1.0]).sum() / w.sum())
    assert commands[5][1] == pytest.approx((w * [0.0, 1.0, 2.0]).sum() / w.sum())


@pytest.mark.parametrize("d,s,mode", [(5, 5, "naive"), (6, 5, "ensemble"), (0, CHUNK + 1, "naive"),
                                      (6, 15, "naive"), (0, 0, "sync"), (-1, 5, "naive"), (1.5, 5, "naive"),
                                      (2, 5, "conveyor")])
def test_impossible_settings_are_refused(d, s, mode):
    with pytest.raises(ValueError):
        AsyncPolicy(CountingChunks(), d, s, mode, controller=FakeController())


def test_sync_blocking_may_wait_longer_than_its_horizon():
    AsyncPolicy(CountingChunks(), 6, 5, "sync", controller=FakeController())     # no request overlaps: allowed


def _run_commands(policy, seed, steps=120):
    env = Env()
    obs = env.reset(seed)
    policy.reset()
    out = []
    for _ in range(steps):
        command = np.asarray(policy(obs), float).copy()
        out.append(command)
        obs = env.step(command)
    return out


def expert_shaped_chunks(x):
    """A deterministic network stand-in that depends on the observation, so a wrong schedule changes the commands."""
    x = np.asarray(x, float)
    out = np.zeros((x.shape[0], CHUNK, 4))
    out[:, :, :3] = 0.02 * np.tanh(x[:, None, :3]) * np.arange(1, CHUNK + 1)[None, :, None]
    out[:, :, 3] = np.where(np.abs(x[:, None, 0]) < 0.05, 5.0, -5.0)
    return out


@pytest.mark.parametrize("s", [1, 5, 10, CHUNK])
@pytest.mark.parametrize("mode", ["naive", "sync"])
def test_at_delay_zero_naive_and_sync_equal_policyv2_with_the_same_horizon_command_for_command(s, mode):
    for seed in (40_000, 40_001):
        ours = _run_commands(AsyncPolicy(expert_shaped_chunks, 0, s, mode), seed)
        theirs = _run_commands(PolicyV2(expert_shaped_chunks, execute=s), seed)
        assert all(np.array_equal(a, b) for a, b in zip(ours, theirs, strict=True))


def test_at_delay_zero_ensemble_with_horizon_one_equals_the_policyv2_ensemble():
    ours = _run_commands(AsyncPolicy(expert_shaped_chunks, 0, 1, "ensemble", m=0.3), 40_000)
    theirs = _run_commands(PolicyV2(expert_shaped_chunks, m=0.3, execute="ensemble"), 40_000)
    assert all(np.array_equal(a, b) for a, b in zip(ours, theirs, strict=True))


def test_reset_starts_a_new_episode():
    policy, chunks = async_fake(2, 5, "naive")
    first = play(policy, 9)
    second = play(policy, 9)
    assert [c[0] for c in first] == [c[0] for c in second] and chunks.calls == 4



class GuidedChunks(CountingChunks):
    """Records the previous tail and settings each guided request is given."""

    def __init__(self):
        super().__init__()
        self.guided_calls = []

    def guided(self, x, previous, d, s):
        self.guided_calls.append((np.array(previous), d, s))
        return self(x)


def test_rtc_requests_like_naive_and_hands_the_old_chunk_in_the_new_frame_to_the_guided_sampler():
    d, s = 2, 5
    chunks = GuidedChunks()
    policy = AsyncPolicy(chunks, d, s, "rtc", controller=FakeController())
    commands = play(policy, 11, pos=lambda t: (0.0, 0.0, float(t)))
    assert chunks.calls == 3 and len(chunks.guided_calls) == 2          # the first request has nothing to join
    previous, dd, ss = chunks.guided_calls[0]
    assert (dd, ss) == (d, s) and previous.shape == (CHUNK - s, 4)
    # the chunk asked at 0 (z seen 0), re-expressed at the request of step 5 (z seen 5), moves 5.. of it
    np.testing.assert_allclose(previous[:, 0], np.arange(s, CHUNK))
    np.testing.assert_allclose(previous[:, 2], -5.0)
    np.testing.assert_allclose(previous[:, 3], 10.0)                    # the closed logit is handed over unchanged
    assert commands[7][1] == 1 and commands[7][0] == 2                  # lands at 7, played from move d like naive


def test_rtc_needs_a_guided_sampler():
    with pytest.raises(ValueError):
        AsyncPolicy(CountingChunks(), 2, 5, "rtc", controller=FakeController())


def test_rtc_starts_each_episode_with_a_plain_request():
    chunks = GuidedChunks()
    policy = AsyncPolicy(chunks, 2, 5, "rtc", controller=FakeController())
    play(policy, 11)
    play(policy, 11)                    # play() resets: the old episode's chunk must not be joined
    assert chunks.calls == 6 and len(chunks.guided_calls) == 4
