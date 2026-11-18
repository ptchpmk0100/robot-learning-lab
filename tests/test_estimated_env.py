"""E1 seam 2: the simulator whose cube pose comes from the camera. Everything else, and success, stays true simulator state."""
import numpy as np
import pytest
from teleop_il.env import Env

from rll.estimated_env import EstimatedEnv
from rll.seeds import ESTIMATOR_TUNE_SEEDS

SEED = ESTIMATOR_TUNE_SEEDS[0]


@pytest.fixture(scope="module")
def env():
    return EstimatedEnv()


def test_the_observed_cube_position_is_the_cameras_estimate_close_to_the_truth(env):
    obs = env.reset(SEED)
    assert not np.array_equal(obs["cube_pose"][:3], env.cube_position())      # an estimate, not the simulator's number
    assert np.abs(obs["cube_pose"][:3] - env.cube_position()).max() <= 0.005


def test_the_observed_orientation_carries_no_information(env):
    obs = env.reset(SEED)
    assert np.array_equal(obs["cube_pose"][3:], [1, 0, 0, 0])


def test_joints_and_time_are_the_plain_simulators(env):
    plain = Env()
    a, b = plain.reset(SEED), env.reset(SEED)
    target = np.array(a["joint_pos"])
    a, b = plain.step(target), env.step(target)
    assert np.array_equal(a["joint_pos"], b["joint_pos"]) and a["time"] == b["time"]


def test_each_episode_starts_afresh_from_its_own_first_picture(env):
    first = env.reset(SEED)["cube_pose"][:3]
    second = env.reset(ESTIMATOR_TUNE_SEEDS[1])["cube_pose"][:3]
    assert np.abs(first - second).max() > 0.005
    assert np.abs(second - env.cube_position()).max() <= 0.005


def test_a_cube_lifted_by_the_gripper_is_seen_rising(env):
    from teleop_il.expert import ExpertPolicy
    obs, expert, seen = env.reset(SEED), ExpertPolicy(), []
    for _ in range(140):                                 # approach, grasp and lift
        obs = env.step(expert(obs))
        if env.cube_position()[2] > 0.05:
            seen.append(abs(obs["cube_pose"][2] - env.cube_position()[2]))
    assert len(seen) > 10 and max(seen) <= 0.012


def test_success_is_read_from_the_simulator_not_from_the_estimate(env, monkeypatch):
    monkeypatch.setattr(env._estimator, "update", lambda image, gripper, jaws_closed: np.array([0.2, 0.0, 0.02]))     # the camera says: on the table
    env.reset(SEED)
    x, y, _ = env.cube_position()
    for _ in range(25):                                  # 1 s above 5 cm is the success rule
        env.place_cube([x, y, 0.10])                     # the cube really is held up (no gripper here)
        obs = env.step(env.data.ctrl)
    assert obs["cube_pose"][2] == 0.02 and env.success()


def test_a_restored_snapshot_replays_the_same_observations(env):
    env.reset(SEED)
    action = env.data.ctrl.copy()
    saved = env.snapshot()
    first = [env.step(action)["cube_pose"] for _ in range(3)]
    env.restore(saved)
    again = [env.step(action)["cube_pose"] for _ in range(3)]
    assert all(np.array_equal(a, b) for a, b in zip(first, again))


def test_a_snapshot_restored_after_another_episode_sees_its_own_cube_again(env):
    env.reset(SEED)
    action, saved, truth = env.data.ctrl.copy(), env.snapshot(), env.cube_position()
    env.reset(ESTIMATOR_TUNE_SEEDS[1])                   # the estimator now keeps the other episode's cube
    env.restore(saved)
    assert np.abs(env.step(action)["cube_pose"][:3] - truth).max() <= 0.005


def test_the_env_keeps_the_estimation_error_of_every_observation_of_the_episode(env):
    env.reset(SEED)
    for _ in range(3):
        env.step(env.data.ctrl)
    assert len(env.errors) == 4 and np.abs(np.array(env.errors)).max() <= 0.005       # reset picture, then three steps
    env.reset(SEED)
    assert len(env.errors) == 1                                                       # a new episode starts a new log


def test_the_estimate_stays_within_budget_while_the_gripper_descends_and_within_8_mm_as_the_jaw_pushes_the_cube(env):
    """Steps 0-79 are approach and descent (the gripper hides part of the cube); the jaw closes from about step 85 and
    slides the cube a few millimetres, which the kept resting position does not follow (measured: about 5 mm in y)."""
    from teleop_il.expert import ExpertPolicy
    obs, expert, before_close, through_close = env.reset(SEED), ExpertPolicy(), [], []
    for t in range(100):                                 # the cube has not risen yet
        obs = env.step(expert(obs))
        assert env.cube_position()[2] < 0.025
        (before_close if t < 80 else through_close).append(np.abs(obs["cube_pose"][:3] - env.cube_position()).max())
    assert max(before_close) <= 0.002
    assert max(through_close) <= 0.008


def test_the_jaw_threshold_lies_between_a_held_cube_and_the_home_pose():
    from teleop_il.env import HOME_GRIPPER

    from rll.estimated_env import JAWS_CLOSED_BELOW
    assert 0.52 < JAWS_CLOSED_BELOW < HOME_GRIPPER            # 0.31-0.52: readings traced on a held cube (a turned one is widest)
