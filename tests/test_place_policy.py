"""G1 seam 4: what a place policy sees (9 values: the foundation's 6 plus the gripper relative to the place point) and the
MLP design built for it."""
import numpy as np
import pytest
from teleop_il import policy_v2 as pv
from teleop_il.dataset import record_episode

from rll import designs
from rll.place import PlaceEnv
from rll.place_expert import PlaceExpert
from rll.place_policy import OBS_SIZE, episode_features, place_features
from rll.seeds import PLACE_DEMO_SEEDS


def test_the_target_part_is_the_gripper_minus_the_place_point_worked_by_hand():
    # target straight ahead at (0.2, 0): the jaw offset is 1 cm along +y against the closing axis, so the place point for the
    # gripper frame is (0.2, -0.01, 0.025); a gripper at (0.2, 0, 0.09) is (0, +0.01, +0.065) from it
    f = place_features(np.zeros(6), [0.25, 0.1, 0.02, 1, 0, 0, 0], [0.2, 0.0], [0.2, 0.0, 0.09])
    assert f.shape == (OBS_SIZE,) == (9,) and f.dtype == np.float32
    assert np.allclose(f[6:], [0.0, 0.01, 0.065], atol=1e-6)


def test_the_first_six_values_are_the_foundations_cube_relative_features_unchanged():
    joints, cube, ee = np.array([0, 0, 0, 0, 0, 0.7]), [0.25, 0.1, 0.02, 1, 0, 0, 0], [0.2, 0.0, 0.09]
    assert np.array_equal(place_features(joints, cube, [0.2, 0.0], ee)[:6], pv.features(joints, cube, ee))


@pytest.fixture(scope="module")
def episode():
    return record_episode(PlaceEnv(), PlaceExpert(), PLACE_DEMO_SEEDS[0], "expert")


def test_an_expert_episode_has_one_nine_value_row_per_step_with_the_target_read_from_its_start_state(episode):
    x = episode_features(episode)
    assert x.shape == (episode.steps, 9) and episode.success
    target = episode.initial_state["target"]
    assert np.allclose(target, PlaceEnv().reset(PLACE_DEMO_SEEDS[0])["target_xy"])
    assert abs(x[0, 8] - 0.065) < 0.005                                  # the arm starts at home height 0.09, place point 0.025
    assert np.abs(x[:, 6:]).sum(axis=1).min() < 0.02                     # at some step the gripper is at the place point
    assert x[-1, 8] > 0.01                                               # the episode ends at success, in the retreat: already rising


def test_the_mlp_design_takes_any_observation_size_and_keeps_the_foundations_for_six():
    x6, x9 = np.random.default_rng(0).normal(size=(64, 6)), np.random.default_rng(0).normal(size=(64, 9))
    y = np.random.default_rng(1).normal(size=(64, 20, 4)).astype(np.float32)
    assert designs.train("mlp", x9, y, epochs=1, hidden=16).model(__import__("torch").zeros(3, 9)).shape == (3, 20, 4)
    assert designs.train("mlp", x6, y, epochs=1, hidden=16).model(__import__("torch").zeros(3, 6)).shape == (3, 20, 4)
