"""G1 seam 1: the simulator with a marked target. Success is read from simulator state: the cube rests on the target, and
nothing but the floor touches it."""
import numpy as np
import pytest
from teleop_il.env import CUBE_HALF, SPAWN_X, SPAWN_Y, Env
from teleop_il.evaluation import HoldPolicy, evaluate
from teleop_il.expert import ExpertPolicy

from rll.place import MIN_SEPARATION, TOLERANCE, PlaceEnv
from rll.seeds import PLACE_DEMO_SEEDS

SEED = PLACE_DEMO_SEEDS[0]


@pytest.fixture(scope="module")
def env():
    return PlaceEnv()


def _target(env, seed):
    return np.array(env.reset(seed)["target_xy"])


def test_the_cube_starts_where_the_frozen_simulator_puts_it(env):
    for seed in PLACE_DEMO_SEEDS[:20]:
        assert np.array_equal(env.reset(seed)["cube_pose"], Env().reset(seed)["cube_pose"])


def test_the_target_is_a_pure_function_of_the_seed_inside_the_spawn_rectangle_and_away_from_the_cube(env):
    targets = []
    for seed in PLACE_DEMO_SEEDS:
        obs = env.reset(seed)
        t = np.array(obs["target_xy"])
        assert t.shape == (2,)
        assert SPAWN_X[0] <= t[0] <= SPAWN_X[1] and SPAWN_Y[0] <= t[1] <= SPAWN_Y[1]
        assert np.linalg.norm(t - obs["cube_pose"][:2]) >= MIN_SEPARATION
        assert np.array_equal(t, _target(env, seed))                     # same seed, same target
        targets.append(t)
    assert len({tuple(t) for t in targets}) == len(targets)              # different seeds, different targets


def test_the_marker_is_in_the_policy_camera_and_the_cube_still_is_the_only_green_object(env):
    env.reset(SEED)
    image = env.render().astype(int)
    blue = (image[..., 2] - image[..., 0] > 25) & (image[..., 2] > 60)           # the shaded disc is about (9, 18, 81)
    green = (image[..., 1] - image[..., 0] > 60) & (image[..., 1] - image[..., 2] > 60)
    assert blue.sum() >= 20
    assert green.sum() >= 20
    assert not (blue & green).any()


def test_the_marker_has_no_collision_and_the_rest_of_the_model_is_the_frozen_one(env):
    plain = Env().model
    m = env.model
    assert (m.nbody, m.ngeom, m.nq, m.nv, m.ncam, m.nlight) == (plain.nbody + 1, plain.ngeom + 1, plain.nq, plain.nv,
                                                                  plain.ncam, plain.nlight)
    import mujoco
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target")
    assert m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0


def test_a_cube_resting_on_the_target_succeeds_after_a_second_and_not_before(env):
    t = _target(env, SEED)
    arm = env.reset(SEED)["joint_pos"]
    env.place_cube([*t, CUBE_HALF])
    for step in range(30):
        env.step(arm)
        assert not env.success() or step >= 19                           # 1 s is 20 control steps
    assert env.success()


def test_a_cube_3_cm_off_the_target_does_not_succeed(env):
    t = _target(env, SEED)
    arm = env.reset(SEED)["joint_pos"]
    env.place_cube([t[0] + 0.03, t[1], CUBE_HALF])
    for _ in range(60):
        env.step(arm)
    assert np.linalg.norm(env.cube_position()[:2] - t) > TOLERANCE
    assert not env.success()


def test_a_cube_inside_the_tolerance_succeeds_and_one_outside_does_not(env):
    t = _target(env, SEED)
    arm = env.reset(SEED)["joint_pos"]
    env.place_cube([t[0] + 0.019, t[1], CUBE_HALF])
    for _ in range(40):
        env.step(arm)
    assert env.success()
    env.reset(SEED)
    env.place_cube([t[0] + 0.022, t[1], CUBE_HALF])
    for _ in range(40):
        env.step(arm)
    assert not env.success()


def _grasp_cube_on_target(env, seed, hold_steps=0):
    """The foundation expert's approach, descent and close (100 control steps) aimed at a cube that was put on the target,
    then `hold_steps` more of the same closed pose (the expert itself would lift now). Returns the target and the obs."""
    t = _target(env, seed)
    env.place_cube([*t, CUBE_HALF])
    expert = ExpertPolicy()
    obs = env._obs()
    for _ in range(40 + 45 + 15):
        action = expert(obs)
        obs = env.step(action)
    for _ in range(hold_steps):
        obs = env.step(action)
    return t, obs


def test_a_cube_held_in_the_closed_gripper_on_the_target_does_not_succeed_even_though_it_rests_there(env):
    t, _ = _grasp_cube_on_target(env, SEED, hold_steps=25)              # then more than 1 s of holding it closed
    assert np.linalg.norm(env.cube_position()[:2] - t) < TOLERANCE        # it is on the target ...
    assert env.cube_position()[2] < CUBE_HALF + 0.005                     # ... on the table ...
    assert np.linalg.norm(env.data.qvel[env._cube_dofadr:env._cube_dofadr + 3]) < 0.01     # ... and at rest
    assert not env.is_placed()                          # only the jaws touching it say no (success itself latched
                                                        # earlier: the cube sat on the target while the arm approached)


def test_opening_the_gripper_and_lifting_away_turns_the_same_state_into_a_placed_cube(env):
    t, obs = _grasp_cube_on_target(env, SEED)
    high = np.array(obs["joint_pos"])
    high[5] = 1.2                                                         # open the jaws
    for _ in range(30):
        env.step(high)
    # now raise the open gripper clear of the cube with the same IK as the expert
    from teleop_il.ik import GRIPPER_OPEN, ArmController
    arm = ArmController()
    arm.reset(obs["joint_pos"])
    for _ in range(40):
        q = arm.track(np.array([t[0], t[1], 0.12]), 8)
        q[5] = GRIPPER_OPEN
        env.step(q)
    for _ in range(30):
        env.step(q)
    assert np.linalg.norm(env.cube_position()[:2] - t) < TOLERANCE
    assert env.is_placed()


@pytest.mark.slow
def test_do_nothing_scores_zero_of_100_and_the_foundation_lift_expert_zero_of_100_on_dev_style_seeds(env):
    seeds = PLACE_DEMO_SEEDS
    assert evaluate(HoldPolicy(), seeds=seeds, env=env).successes == 0
    assert evaluate(ExpertPolicy(), seeds=seeds[:20], env=env).successes == 0


def test_a_snapshot_restores_the_target_and_the_success_progress(env):
    t = _target(env, SEED)
    arm = env.reset(SEED)["joint_pos"]
    env.place_cube([*t, CUBE_HALF])
    for _ in range(10):
        env.step(arm)
    snap = env.snapshot()
    env.reset(PLACE_DEMO_SEEDS[1])                                        # another episode, another target
    env.restore(snap)
    assert np.array_equal(env.target_xy, t)
    for _ in range(15):
        env.step(arm)
    assert env.success()


# --- S1/A2 FIX: the image a policy sees must show the target marker, where this episode's target is -----------------

def _blue_pixels(image):
    r, g, b = (image[..., i].astype(int) for i in range(3))
    return (b > r + 60) & (b > g + 40)


def test_the_rendered_image_shows_the_marker_at_this_episodes_target():
    env = PlaceEnv()
    env.reset(seed=5000)
    first = env.render()
    assert _blue_pixels(first).sum() > 5, "no marker in the policy camera image"
    env.reset(seed=5001)                                    # a different target
    second = env.render()
    assert _blue_pixels(second).sum() > 5
    a, b = np.argwhere(_blue_pixels(first)).mean(axis=0), np.argwhere(_blue_pixels(second)).mean(axis=0)
    assert np.abs(a - b).max() > 2, "the marker did not move in the image when the target moved"


def test_the_marker_in_the_image_follows_the_target_without_a_reset():
    env = PlaceEnv()
    env.reset(seed=5000)
    before = env.render()
    env._set_target(env.target_xy + np.array([0.0, 0.05]))      # the same scene, the target moved
    after = env.render()
    assert (np.abs(before.astype(int) - after.astype(int)) > 2).any()
