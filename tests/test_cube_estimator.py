"""E1 seam 1: the cube estimator reads a policy-camera image and returns the cube centre; truth comes from MuJoCo state."""
import numpy as np
import pytest
from teleop_il.env import CUBE_HALF, Env

from rll.cube_estimator import CubeEstimator
from rll.estimator_scores import GATE_MAX_RMS
from rll.seeds import ESTIMATOR_TUNE_SEEDS

BUDGET = GATE_MAX_RMS               # A1 camera accuracy budget: 2 mm of noise per axis still lifts 100/100 (README)
SEEDS = ESTIMATOR_TUNE_SEEDS[:20]


@pytest.fixture(scope="module")
def env():
    return Env()


def _estimator(env):
    return CubeEstimator.for_env(env)


def test_a_resting_unoccluded_cube_is_found_within_the_budget_on_every_axis(env):
    errors = []
    for seed in SEEDS:
        truth = env.reset(seed)["cube_pose"][:3]
        errors.append(_estimator(env).update(env.render()) - truth)
    rms = np.sqrt((np.array(errors) ** 2).mean(axis=0))
    assert (rms <= BUDGET).all(), f"rms error per axis (mm): {rms * 1e3}"
    assert np.abs(np.array(errors)).max() <= 2.5 * BUDGET     # no single seed is far off either


def test_the_first_estimate_puts_the_cube_on_the_table(env):
    env.reset(SEEDS[0])
    assert _estimator(env).update(env.render())[2] == pytest.approx(CUBE_HALF)


def test_an_image_without_the_cube_is_refused_at_the_first_frame(env):
    env.reset(SEEDS[0])
    blank = np.zeros_like(env.render())
    with pytest.raises(ValueError, match="cube"):
        _estimator(env).update(blank)


def test_a_yellow_arm_is_not_mistaken_for_the_cube(env):
    env.reset(SEEDS[0])
    image = env.render().copy()
    cube = (image[..., 1] > 60) & (image[..., 0] < 0.25 * image[..., 1])      # paint the cube out of the picture
    image[cube] = (200, 180, 0)                                               # arm yellow
    with pytest.raises(ValueError, match="cube"):
        _estimator(env).update(image)


def test_when_the_cube_is_hidden_later_the_last_estimate_is_kept(env):
    env.reset(SEEDS[1])
    est = _estimator(env)
    first = est.update(env.render())
    assert np.array_equal(est.update(np.zeros_like(env.render())), first)


def test_reset_forgets_the_cube_so_the_next_episode_is_found_afresh(env):
    est = _estimator(env)
    truths = []
    for seed in SEEDS[:2]:
        truths.append(env.reset(seed)["cube_pose"][:3])
        est.reset()
        assert np.abs(est.update(env.render()) - truths[-1]).max() <= 2.5 * BUDGET
    assert np.abs(truths[0] - truths[1]).max() > 0.01          # the two episodes really differ


@pytest.mark.parametrize("height", [0.05, 0.10])
def test_a_cube_lifted_straight_up_keeps_its_position_and_gains_its_height(env, height):
    env.reset(SEEDS[2])
    est = _estimator(env)
    est.update(env.render())
    x, y, _ = env.cube_position()
    got = _ramp(env, est, (x, y), height)
    assert np.abs(got[:2] - [x, y]).max() <= 2.5 * BUDGET
    assert abs(got[2] - height) <= 0.006                      # height is the weak axis: one pixel is about 6 mm


def test_a_cube_that_slides_along_the_table_is_followed_when_the_gripper_is_not_at_the_risen_position(env):
    env.reset(SEEDS[3])
    est = _estimator(env)
    gripper_far = np.array([0.2, 0.0, 0.25])
    est.update(env.render(), gripper_far)
    x, y, _ = env.cube_position()
    env.place_cube([x + 0.04, y - 0.03, CUBE_HALF])
    got = est.update(env.render(), gripper_far)
    assert np.abs(got - env.cube_position()).max() <= 2.5 * BUDGET


def test_a_small_shift_while_the_gripper_is_at_the_cube_is_kept_out_of_the_estimate(env):
    env.reset(SEEDS[5])
    est = _estimator(env)
    first = est.update(env.render(), np.array([0.2, 0.0, 0.25]))
    x, y, _ = env.cube_position()
    env.place_cube([x, y - 0.005, CUBE_HALF])                              # the jaw slides the cube 5 mm: under the 8 mm tolerance
    assert np.array_equal(est.update(env.render(), np.array([x, y, 0.03])), first)


def test_a_shifted_centroid_of_a_half_hidden_cube_is_not_mistaken_for_a_slide(env):
    env.reset(SEEDS[6])
    est = _estimator(env)
    gripper_near = np.array([0.2, 0.0, 0.05])
    first = est.update(env.render(), gripper_near)
    x, y, _ = env.cube_position()
    image = env.render().copy()
    green = (image[..., 1] > 60) & (image[..., 0] < 0.25 * image[..., 1])
    cols = np.nonzero(green)[1]
    image[green & (np.arange(image.shape[1])[None, :] > np.median(cols))] = (200, 180, 0)    # the right half is hidden by the arm
    assert np.array_equal(est.update(image, gripper_near), first)


def test_a_held_cube_that_swings_sideways_while_carried_is_followed(env):
    env.reset(SEEDS[7])
    est = _estimator(env)
    est.update(env.render(), np.array([0.2, 0.0, 0.25]))
    x, y, _ = env.cube_position()
    _ramp(env, est, (x, y), 0.07, gripper=lambda z: np.array([x, y, z + 0.012]))
    carried = np.array([x + 0.005, y + 0.015, 0.085])                       # then slips 1.5 cm sideways in the jaw, held 8.5 cm up
    env.place_cube(carried)
    got = est.update(env.render(), carried + [0.0, 0.0, 0.012])            # the gripper frame is 12 mm above the cube centre
    assert np.abs(got - carried).max() <= 0.008


def _ramp(env, est, xy, top, gripper=None, step=0.008, jaws_closed=True):
    """The cube rises straight up from the table to `top` in `step` increments, one picture each; the last estimate."""
    got = None
    for z in np.arange(CUBE_HALF + step, top + 1e-9, step):
        env.place_cube([*xy, z])
        got = est.update(env.render(), None if gripper is None else gripper(z), jaws_closed)
    return got


def test_a_rise_of_several_centimetres_in_one_picture_is_not_believed(env):
    env.reset(SEEDS[8])
    est = _estimator(env)
    first = est.update(env.render(), np.array([0.2, 0.0, 0.25]))
    x, y, _ = env.cube_position()
    env.place_cube([x, y, 0.07])
    assert np.array_equal(est.update(env.render(), np.array([x, y, 0.07 + 0.012])), first)      # a hand hiding the cube, not a lift


def test_a_cube_lifted_steadily_by_the_gripper_is_followed_to_its_top(env):
    env.reset(SEEDS[9])
    est = _estimator(env)
    est.update(env.render(), np.array([0.2, 0.0, 0.25]))
    x, y, _ = env.cube_position()
    got = _ramp(env, est, (x, y), 0.10, gripper=lambda z: np.array([x, y, z + 0.012]))
    assert abs(got[2] - 0.10) <= 0.006 and np.abs(got[:2] - [x, y]).max() <= 2.5 * BUDGET


def test_a_cube_is_not_believed_risen_while_the_jaws_are_open(env):
    env.reset(SEEDS[10])
    est = _estimator(env)
    est.update(env.render(), np.array([0.2, 0.0, 0.25]), jaws_closed=False)
    x, y, _ = env.cube_position()
    got = _ramp(env, est, (x, y), 0.06, gripper=lambda z: np.array([x, y, z + 0.012]), jaws_closed=False)
    assert got[2] == CUBE_HALF                                               # the hand is there, but open: nothing is held
