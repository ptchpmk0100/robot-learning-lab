"""G1 seam 2: the scripted place expert, judged only by the placed rule of the simulator."""
import numpy as np
import pytest

from rll.place import PlaceEnv
from rll.place_expert import PlaceExpert
from rll.seeds import PLACE_DEMO_SEEDS

SEEDS = PLACE_DEMO_SEEDS[:10]


@pytest.fixture(scope="module")
def env():
    return PlaceEnv()


def _episode(env, expert, seed, max_steps=300):
    obs = env.reset(seed)
    expert.reset()
    for step in range(max_steps):
        obs = env.step(expert(obs))
        if env.success():
            return step + 1
    return None


def test_the_expert_places_the_cube_on_the_target_and_finishes_with_room_in_the_episode(env):
    expert = PlaceExpert()
    steps = [_episode(env, expert, s) for s in SEEDS]
    assert sum(s is not None for s in steps) >= 9
    assert max(s for s in steps if s is not None) <= 270            # the harness stops at 300 control steps


def test_the_cube_ends_on_the_target_not_where_it_started(env):
    expert = PlaceExpert()
    for seed in SEEDS[:3]:
        start = env.reset(seed)["cube_pose"][:2]
        _episode(env, expert, seed)
        assert np.linalg.norm(env.cube_position()[:2] - env.target_xy) < 0.02
        assert np.linalg.norm(env.cube_position()[:2] - start) > 0.07


def test_a_reused_expert_acts_the_same_as_a_fresh_one_on_the_next_seed(env):
    reused = PlaceExpert()
    _episode(env, reused, SEEDS[0])
    obs = env.reset(SEEDS[1])
    reused.reset()
    fresh = PlaceExpert()
    for _ in range(150):
        a = reused(obs)
        assert np.array_equal(a, fresh(obs))
        obs = env.step(a)


def test_the_expert_closes_on_the_cube_then_opens_over_the_target(env):
    expert = PlaceExpert()
    obs = env.reset(SEEDS[0])
    from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN
    grips = []
    for _ in range(250):
        action = expert(obs)
        grips.append(action[5])
        obs = env.step(action)
    grips = np.array(grips)
    assert grips[0] == GRIPPER_OPEN and GRIPPER_CLOSED in grips and grips[-1] == GRIPPER_OPEN
    closed = np.flatnonzero(grips == GRIPPER_CLOSED)
    assert closed.min() < 110 and closed.max() > 150                 # closed over the cube, still closed while carrying
