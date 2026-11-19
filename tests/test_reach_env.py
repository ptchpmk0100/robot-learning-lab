"""H1 seam 1: the simulator with a 3D reach target. Success is read from simulator state: the gripper frame stays within
2 cm of the target for 10 control steps in a row, inside the first 100 control steps."""
import mujoco
import numpy as np
import pytest
from teleop_il.env import SPAWN_X, SPAWN_Y, Env
from teleop_il.evaluation import HoldPolicy, evaluate
from teleop_il.ik import ArmController

from rll.reach import (
    HOLD_STEPS,
    HORIZON,
    MIN_SEPARATION,
    TARGET_Z,
    TOLERANCE,
    ReachEnv,
)
from rll.seeds import DEV_V2, REACH_TRAIN_SEEDS


@pytest.fixture(scope="module")
def env():
    return ReachEnv()


def _solve(target):
    """Joint values (6) that put the gripper frame on `target`, from the IK."""
    arm = ArmController()
    return arm.track(target, iterations=200)


def _go_to(env, q, steps):
    for _ in range(steps):
        env.step(q)


def test_the_rule_constants_are_the_decided_ones():
    assert (TOLERANCE, HOLD_STEPS, HORIZON, MIN_SEPARATION, TARGET_Z) == (0.02, 10, 100, 0.08, (0.05, 0.15))


def test_the_target_is_a_pure_function_of_the_seed_inside_the_box_and_away_from_the_home_position(env):
    targets = []
    for seed in REACH_TRAIN_SEEDS:
        obs = env.reset(seed)
        t = np.array(obs["target"])
        assert t.shape == (3,)
        assert SPAWN_X[0] <= t[0] <= SPAWN_X[1] and SPAWN_Y[0] <= t[1] <= SPAWN_Y[1]
        assert TARGET_Z[0] <= t[2] <= TARGET_Z[1]
        assert np.linalg.norm(t - env.ee_position()) >= MIN_SEPARATION
        assert np.array_equal(t, env.reset(seed)["target"])              # same seed, same target
        targets.append(t)
    assert len({tuple(t) for t in targets}) == len(targets)              # different seeds, different targets


def test_the_observation_carries_the_ee_position_and_the_target(env):
    obs = env.reset(REACH_TRAIN_SEEDS[0])
    assert np.allclose(obs["ee"], env.ee_position())
    assert obs["ee"].shape == (3,)


def test_the_cube_is_parked_outside_the_reachable_workspace_and_the_marker_collides_with_nothing(env):
    env.reset(REACH_TRAIN_SEEDS[0])
    assert np.linalg.norm(env.cube_position()[:2]) > 0.5
    m = env.model
    plain = Env().model
    assert (m.nbody, m.ngeom, m.nq, m.nv) == (plain.nbody + 1, plain.ngeom + 1, plain.nq, plain.nv)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target")
    assert m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0


def test_the_marker_sits_on_the_target(env):
    obs = env.reset(REACH_TRAIN_SEEDS[3])
    gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "target")
    assert np.allclose(env.data.geom_xpos[gid], obs["target"])


def test_holding_the_gripper_on_the_target_succeeds_only_after_ten_control_steps_in_a_row(env):
    obs = env.reset(REACH_TRAIN_SEEDS[0])
    q = _solve(obs["target"])
    env.data.qpos[env._arm_qadr] = q
    mujoco.mj_forward(env.model, env.data)
    assert np.linalg.norm(env.ee_position() - obs["target"]) < TOLERANCE      # teleported on the target
    for k in range(HOLD_STEPS - 1):
        env.step(q)
        assert not env.success(), f"succeeded after {k + 1} steps"
    env.step(q)
    assert env.success()


def test_passing_through_the_target_without_staying_does_not_count(env):
    obs = env.reset(REACH_TRAIN_SEEDS[1])
    on_target = _solve(obs["target"])
    env.data.qpos[env._arm_qadr] = on_target
    mujoco.mj_forward(env.model, env.data)
    for _ in range(HOLD_STEPS - 3):
        env.step(on_target)
    away = np.array(env._home)                                                # the hold is broken
    _go_to(env, away, 30)
    assert not env.success()


def test_success_is_latched_and_only_the_first_hundred_control_steps_count(env):
    obs = env.reset(REACH_TRAIN_SEEDS[2])
    on_target = _solve(obs["target"])
    _go_to(env, np.array(env._home), HORIZON)                                  # a whole horizon elsewhere
    assert not env.success()
    env.data.qpos[env._arm_qadr] = on_target
    mujoco.mj_forward(env.model, env.data)
    _go_to(env, on_target, HOLD_STEPS + 5)                                     # on the target, but too late
    assert not env.success()


def test_snapshot_and_restore_replay_identically(env):
    env.reset(REACH_TRAIN_SEEDS[4])
    q = _solve(env.reset(REACH_TRAIN_SEEDS[4])["target"])
    _go_to(env, q, 5)
    snap = env.snapshot()
    a = [env.step(q)["ee"] for _ in range(5)]
    env.restore(snap)
    b = [env.step(q)["ee"] for _ in range(5)]
    assert np.array_equal(np.array(a), np.array(b))


def test_doing_nothing_never_succeeds(env):
    result = evaluate(HoldPolicy(), seeds=DEV_V2[:20], env=env)
    assert result.successes == 0


def test_the_observed_ee_is_the_current_one_not_one_substep_old(env):
    obs = env.reset(REACH_TRAIN_SEEDS[5])
    q = _solve(obs["target"])
    obs = env.step(q)
    fresh = mujoco.MjData(env.model)
    fresh.qpos[:], fresh.qvel[:] = env.data.qpos, env.data.qvel
    mujoco.mj_forward(env.model, fresh)
    assert np.allclose(obs["ee"], fresh.site_xpos[env._ee_site], atol=1e-12)
