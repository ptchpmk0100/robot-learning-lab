"""F1 seam 1: replaying a session log through Teleop and the simulator."""
import numpy as np

from rll.teleop_quality import load_log, replay_session


def _sweep(t):                                          # hand still for 1 s, then right by 0.15 of the image in 2 s, then still
    return (0.5 + 0.15 * min(max((t - 1.0) / 2.0, 0.0), 1.0), 0.5)


def test_replaying_a_session_reproduces_the_targets_the_live_loop_commanded(make_session_log):
    log = load_log(make_session_log(_sweep, secs=5.0))
    replay = replay_session(log)
    live = log["engaged"].astype(bool) & log["detected"].astype(bool)
    assert live.sum() > 100
    np.testing.assert_allclose(replay.targets[live], log["target"][live], atol=1e-9)


def test_replaying_a_session_puts_the_gripper_where_the_live_simulator_had_it(make_session_log):
    log = load_log(make_session_log(_sweep, secs=5.0))
    replay = replay_session(log)
    live = log["engaged"].astype(bool) & log["detected"].astype(bool)
    assert np.abs(replay.ee[live] - log["ee"][live]).max() < 1e-6      # metres: with the fake clock the physics slices are the same, so it is exact


def test_replaying_a_session_with_several_attempts_resets_the_teleop_at_each_new_attempt(make_session_log):
    log = load_log(make_session_log(_sweep, secs=7.0, attempt_secs=2.0))
    assert len(set(log["attempt"].tolist())) >= 3
    replay = replay_session(log)
    live = log["engaged"].astype(bool) & log["detected"].astype(bool)
    np.testing.assert_allclose(replay.targets[live], log["target"][live], atol=1e-9)
    np.testing.assert_allclose(replay.ee[live], log["ee"][live], atol=1e-6)
