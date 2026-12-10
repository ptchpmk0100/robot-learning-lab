"""G2 seam 1: two cubes. Success is read from simulator state: the green cube rests on the red base for 1 s, both still, and
nothing but the base touches it, so a held cube and a cube beside the base do not count."""
import numpy as np
import pytest
from teleop_il.env import CUBE_HALF, SPAWN_X, SPAWN_Y, Env

from rll.seeds import STACK_DEMO_SEEDS
from rll.stack import MIN_SEPARATION, StackEnv

SEED = STACK_DEMO_SEEDS[0]


@pytest.fixture(scope="module")
def env():
    return StackEnv()


def _settle(env, steps=40):
    q = env._home
    for _ in range(steps):
        env.step(q)


def test_the_green_cube_starts_where_the_frozen_simulator_puts_it_and_the_base_is_a_function_of_the_seed(env):
    for seed in STACK_DEMO_SEEDS[:20]:
        obs = env.reset(seed)
        assert np.array_equal(obs["cube_pose"], Env().reset(seed)["cube_pose"])
        base = obs["base_pose"][:3]
        assert SPAWN_X[0] <= base[0] <= SPAWN_X[1] and SPAWN_Y[0] <= base[1] <= SPAWN_Y[1]
        assert base[2] == pytest.approx(CUBE_HALF)
        assert np.linalg.norm(base[:2] - obs["cube_pose"][:2]) >= MIN_SEPARATION
        assert np.array_equal(base, env.reset(seed)["base_pose"][:3])


def test_the_base_is_not_green_and_the_cubes_collide(env):
    import mujoco
    m = env.model
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "base_cube")
    cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    assert not (m.geom_rgba[base][1] > 0.5 and m.geom_rgba[base][0] < 0.5)
    assert (m.geom_contype[cube] & m.geom_conaffinity[base]) or (m.geom_contype[base] & m.geom_conaffinity[cube])


def test_a_cube_set_on_the_base_counts_after_one_second(env):
    env.reset(SEED)
    base = env.base_position()
    env.place_cube([base[0] + 0.005, base[1], base[2] + 2 * CUBE_HALF])
    _settle(env, 10)
    assert env.is_stacked()
    assert not env.success()
    _settle(env, 25)
    assert env.success()


def test_a_cube_beside_the_base_does_not_count(env):
    env.reset(SEED)
    base = env.base_position()
    env.place_cube([base[0] + 2 * CUBE_HALF + 0.002, base[1], CUBE_HALF])
    _settle(env, 40)
    assert not env.is_stacked() and not env.success()


def test_a_cube_off_centre_by_more_than_half_an_edge_does_not_count(env):
    env.reset(SEED)
    base = env.base_position()
    env.place_cube([base[0] + CUBE_HALF + 0.003, base[1], base[2] + 2 * CUBE_HALF])
    env.data.qvel[:] = 0.0
    assert not env.is_stacked()


def test_doing_nothing_never_counts(env):
    for seed in STACK_DEMO_SEEDS[:3]:
        env.reset(seed)
        _settle(env, 40)
        assert not env.success()


def test_snapshot_and_restore_keep_the_base(env):
    env.reset(SEED)
    snap = env.snapshot()
    base = env.base_position()
    env.reset(STACK_DEMO_SEEDS[1])
    env.restore(snap)
    assert np.array_equal(env.base_position(), base)
