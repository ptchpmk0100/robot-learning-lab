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
