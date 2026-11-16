"""S1: ConditionEnv through reset and step only. Expected values come from the frozen Env, the condition's own draw
and a hand computation, never from ConditionEnv's internals."""
import math

import numpy as np
import pytest
from teleop_il.env import CUBE_HALF, Env
from teleop_il.evaluation import DEV_SEEDS, evaluate
from teleop_il.expert import ExpertPolicy

from rll.condition import STANDARD, TURNED
from rll.condition_env import ConditionEnv
from rll.seeds import DEV_V2


def _yaw_deg(pose) -> float:
    return math.degrees(2 * math.atan2(pose[6], pose[3]))


def test_a_turned_reset_gives_the_cube_the_drawn_yaw_where_the_frozen_env_puts_it():
    env, plain = ConditionEnv(TURNED), Env()
    for seed in DEV_V2[:10]:
        pose = env.reset(seed)["cube_pose"]
        assert _yaw_deg(pose) == pytest.approx(TURNED.draw(seed).yaw_deg, abs=1e-9)
        assert np.allclose(pose[:3], plain.reset(seed)["cube_pose"][:3], atol=0)


def test_a_turned_cube_still_rests_on_the_table_so_its_lift_height_is_zero():
    env = ConditionEnv(TURNED)
    for seed in DEV_V2[:10]:
        env.reset(seed)
        assert env.lift_height() == pytest.approx(0.0, abs=1e-9)


def test_a_cube_tipped_45_degrees_about_x_has_its_lowest_corner_at_the_hand_computed_height():
    env = ConditionEnv(STANDARD)
    env.reset(DEV_V2[0])
    snap = env.snapshot()
    cube = snap["qpos"][-7:]                            # the cube's free joint is the last 7 values of the state
    cube[2] = 0.05
    cube[3:7] = [math.cos(math.pi / 8), math.sin(math.pi / 8), 0.0, 0.0]
    env.restore(snap)
    assert env.lift_height() == pytest.approx(0.05 - CUBE_HALF * math.sqrt(2), abs=1e-9)


def test_standard_gives_the_frozen_envs_outcome_on_every_development_v1_seed():
    mine = evaluate(ExpertPolicy(), seeds=DEV_SEEDS, env=ConditionEnv(STANDARD))
    frozen = evaluate(ExpertPolicy(), seeds=DEV_SEEDS, env=Env())
    assert mine.per_seed == frozen.per_seed


def test_standard_cube_pose_traces_equal_the_frozen_envs_bit_for_bit():
    mine, frozen = ConditionEnv(STANDARD), Env()
    for seed in DEV_SEEDS[:5]:
        a, b = mine.reset(seed), frozen.reset(seed)
        pa, pb = ExpertPolicy(), ExpertPolicy()
        for _ in range(150):
            a, b = mine.step(pa(a)), frozen.step(pb(b))
            assert a["cube_pose"].tobytes() == b["cube_pose"].tobytes()
            assert a["joint_pos"].tobytes() == b["joint_pos"].tobytes()


# ---- A1-02: size, mass and friction, arm start pose ----
import mujoco
from teleop_il.env import HOME_ARM, HOME_GRIPPER

from rll.condition import HEAVY_SLIPPERY, SIZE, START_POSE, Condition

DENSITY = 1000.0                                      # kg/m3: the frozen cube is 0.064 kg at 4 cm (0.064 / 0.04**3)


def _cube_mass_and_inertia(env):
    b = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    return float(env.model.body_mass[b]), env.model.body_inertia[b].copy()


def test_a_resized_cube_sits_on_the_table_at_its_drawn_size_and_stays_there():
    env = ConditionEnv(SIZE)
    for seed in DEV_V2[:6]:
        half = SIZE.draw(seed).half_edge
        obs = env.reset(seed)
        assert obs["cube_pose"][2] == pytest.approx(half, abs=1e-12)
        assert env.lift_height() == pytest.approx(0.0, abs=1e-9)
        for _ in range(20):
            obs = env.step(obs["joint_pos"])
        assert obs["cube_pose"][2] == pytest.approx(half, abs=1e-3)       # no sinking, no hopping


def test_a_tipped_resized_cube_has_its_lowest_corner_at_the_hand_computed_height_for_its_own_size():
    env = ConditionEnv(SIZE)
    for seed in DEV_V2[:4]:
        half = SIZE.draw(seed).half_edge
        env.reset(seed)
        snap = env.snapshot()
        cube = snap["qpos"][-7:]
        cube[2] = 0.05
        cube[3:7] = [math.cos(math.pi / 8), math.sin(math.pi / 8), 0.0, 0.0]
        env.restore(snap)
        assert env.lift_height() == pytest.approx(0.05 - half * math.sqrt(2), abs=1e-9)


def test_mass_follows_volume_at_constant_density_and_the_drawn_mass_scale():
    mixed = Condition("mixed", half_edge=(0.015, 0.025), mass_scale=(0.5, 3.0))
    env = ConditionEnv(mixed)
    for seed in DEV_V2[:6]:
        d = mixed.draw(seed)
        env.reset(seed)
        mass, inertia = _cube_mass_and_inertia(env)
        expected = DENSITY * (2 * d.half_edge) ** 3 * d.mass_scale
        assert mass == pytest.approx(expected, rel=1e-9)
        assert inertia == pytest.approx(np.full(3, expected * (2 * d.half_edge) ** 2 / 6), rel=1e-9)


def test_the_gripper_cube_contact_has_the_drawn_friction_not_the_cube_geoms_own():
    """The gripper's geoms outrank the cube's, so MuJoCo uses their friction; the condition must act there."""
    env = ConditionEnv(Condition("slippery", friction_scale=(0.4, 0.4)))
    obs, expert = env.reset(DEV_V2[0]), ExpertPolicy()
    cube = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    floor = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    seen = set()
    for _ in range(110):
        obs = env.step(expert(obs))
        for c in env.data.contact[:env.data.ncon]:
            if cube in (c.geom1, c.geom2) and floor not in (c.geom1, c.geom2):
                seen.add(round(float(c.friction[0]), 6))
    assert seen == {0.4}


def test_a_start_pose_offsets_the_five_arm_joints_and_leaves_the_gripper_and_the_cube_alone():
    env, plain = ConditionEnv(START_POSE), Env()
    low, high = env.action_bounds
    for seed in DEV_V2[:6]:
        obs = env.reset(seed)
        expected = np.clip(np.array(HOME_ARM) + np.array(START_POSE.draw(seed).start_offset), low[:5], high[:5])
        assert obs["joint_pos"][:5] == pytest.approx(expected, abs=1e-9)
        assert obs["joint_pos"][5] == pytest.approx(HOME_GRIPPER, abs=1e-9)
        assert obs["cube_pose"].tobytes() == plain.reset(seed)["cube_pose"].tobytes()
