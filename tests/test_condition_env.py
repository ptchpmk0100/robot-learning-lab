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


@pytest.mark.slow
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

from rll.condition import SIZE, START_POSE, Condition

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


# ---- A1-03: push ----
from teleop_il.env import CONTROL_DT

from rll.condition import PUSH


def _hold_trace(condition, seed, steps):
    """Cube poses after each of `steps` control steps with the arm held where it starts (the cube is the only mover)."""
    env = ConditionEnv(condition)
    obs = env.reset(seed)
    hold, poses = obs["joint_pos"].copy(), []
    for _ in range(steps):
        poses.append(env.step(hold)["cube_pose"].copy())
    return poses


def _no_push(condition):
    return Condition(condition.name, push_step=condition.push_step, push_speed=(0.0, 0.0))


def test_a_push_moves_the_cube_at_the_drawn_step_and_at_no_other_step():
    seed = DEV_V2[3]
    d = PUSH.draw(seed)
    pushed, rest = _hold_trace(PUSH, seed, d.push_step + 15), _hold_trace(_no_push(PUSH), seed, d.push_step + 15)
    for k in range(d.push_step):                                        # before the drawn step: the same, bit for bit
        assert pushed[k].tobytes() == rest[k].tobytes()
    assert np.linalg.norm(pushed[d.push_step][:2] - rest[d.push_step][:2]) > 1e-3
    settled = pushed[d.push_step + 5]
    for later in pushed[d.push_step + 6:]:                              # one push only: afterwards the cube stays put
        assert np.allclose(later[:2], settled[:2], atol=1e-6)


def test_the_push_goes_in_the_drawn_horizontal_direction_and_stays_on_the_table():
    for seed in DEV_V2[:6]:
        d = PUSH.draw(seed)
        trace = _hold_trace(PUSH, seed, d.push_step + 8)
        start = trace[d.push_step - 1]
        moved = trace[d.push_step + 7][:2] - start[:2]
        assert math.atan2(moved[1], moved[0]) == pytest.approx(d.push_angle - 2 * math.pi * (d.push_angle > math.pi),
                                                                abs=0.15)
        assert abs(trace[d.push_step + 7][2] - start[2]) < 1e-3


def test_a_stronger_push_moves_the_cube_further_but_never_faster_than_the_pushed_speed_allows():
    seed = DEV_V2[0]
    d = PUSH.draw(seed)
    reach = {}
    for speed in (0.2, 0.4, 0.8):
        trace = _hold_trace(Condition("p", push_step=(d.push_step,) * 2, push_speed=(speed, speed)), seed, d.push_step + 8)
        reach[speed] = float(np.linalg.norm(trace[-1][:2] - trace[d.push_step - 1][:2]))
        assert 0 < reach[speed] <= speed * 8 * CONTROL_DT
    assert reach[0.2] < reach[0.4] < reach[0.8]


def test_the_same_seed_replays_the_same_push_and_a_reset_clears_the_step_count():
    env = ConditionEnv(PUSH)
    runs = []
    for _ in range(2):
        obs = env.reset(DEV_V2[1])
        runs.append([env.step(obs["joint_pos"])["cube_pose"].tobytes() for _ in range(PUSH.draw(DEV_V2[1]).push_step + 5)])
    assert runs[0] == runs[1]


def test_restoring_a_snapshot_replays_the_push_when_it_is_still_to_come_and_never_repeats_it():
    seed = DEV_V2[2]
    k = PUSH.draw(seed).push_step
    env = ConditionEnv(PUSH)
    obs = env.reset(seed)
    hold = obs["joint_pos"].copy()
    for _ in range(k - 2):
        env.step(hold)
    before = env.snapshot()
    first = [env.step(hold)["cube_pose"].tobytes() for _ in range(6)]
    after = env.snapshot()                                              # the push has already happened
    env.restore(before)
    assert [env.step(hold)["cube_pose"].tobytes() for _ in range(6)] == first
    env.restore(after)
    settled = env.step(hold)["cube_pose"]
    assert np.allclose(env.step(hold)["cube_pose"][:2], settled[:2], atol=1e-6)


def test_a_push_never_changes_whether_success_is_read_from_state():
    env = ConditionEnv(PUSH)
    obs = env.reset(DEV_V2[0])
    for _ in range(60):
        obs = env.step(obs["joint_pos"])
    assert env.success() is False and env.lift_height() == pytest.approx(0.0, abs=1e-3)


# ---- A1-04: observation noise and delay ----
from rll.condition import NOISE

N_STEPS = 20


def _observed_and_true(condition, seed, steps=N_STEPS, hold=True):
    """(what the policy sees, what the simulator holds) for the cube position after reset and each control step."""
    env = ConditionEnv(condition)
    obs = env.reset(seed)
    arm = obs["joint_pos"].copy()
    seen, true = [obs["cube_pose"].copy()], [env.cube_pose()]
    for _ in range(steps):
        seen.append(env.step(arm)["cube_pose"].copy())
        true.append(env.cube_pose())
    return np.array(seen), np.array(true)


def test_noise_has_the_stated_standard_deviation_on_every_axis_and_is_centred():
    errors = []
    for seed in DEV_V2[:100]:
        seen, true = _observed_and_true(NOISE, seed)
        errors.append(seen[:, :3] - true[:, :3])
    errors = np.concatenate(errors)                                   # 100 episodes x 21 observations x 3 axes
    assert errors.std(axis=0) == pytest.approx([0.01] * 3, rel=0.05)
    assert np.abs(errors.mean(axis=0)).max() < 0.001


def test_noise_touches_the_cube_position_only_and_the_same_seed_gives_the_same_noise():
    env = ConditionEnv(NOISE)
    obs = env.reset(DEV_V2[0])
    truth = env.cube_pose()
    assert np.array_equal(obs["cube_pose"][3:], truth[3:])
    assert obs["joint_pos"].tobytes() == Env().reset(DEV_V2[0])["joint_pos"].tobytes()
    a, _ = _observed_and_true(NOISE, DEV_V2[0])
    b, _ = _observed_and_true(NOISE, DEV_V2[0])
    c, _ = _observed_and_true(NOISE, DEV_V2[1])
    assert a.tobytes() == b.tobytes() and a.tobytes() != c.tobytes()


def test_a_delay_shows_the_cube_pose_from_k_control_steps_earlier_and_holds_the_first_one_until_then():
    moving = Condition("moving", push_step=(5, 5), push_speed=(0.6, 0.6))      # the cube must move for a delay to show
    for k in (1, 2, 4):
        seen, _ = _observed_and_true(replace_delay(moving, k), DEV_V2[0])
        _, true = _observed_and_true(moving, DEV_V2[0])
        assert np.abs(true[7, :2] - true[0, :2]).max() > 1e-3                  # it really moved
        for t in range(N_STEPS + 1):
            assert seen[t].tobytes() == true[max(t - k, 0)].tobytes()


def replace_delay(condition, k):
    return Condition(condition.name, push_step=condition.push_step, push_speed=condition.push_speed, obs_delay=(k, k))


def test_noise_is_added_before_the_delay_so_the_delayed_view_is_an_earlier_noisy_view():
    both = Condition("both", obs_noise=(0.01, 0.01), obs_delay=(2, 2))
    noisy, _ = _observed_and_true(NOISE, DEV_V2[0])
    delayed, _ = _observed_and_true(both, DEV_V2[0])
    for t in range(N_STEPS + 1):
        assert delayed[t].tobytes() == noisy[max(t - 2, 0)].tobytes()


def test_noise_zero_and_delay_zero_equal_the_frozen_environment_exactly():
    zero = Condition("zero", obs_noise=(0.0, 0.0), obs_delay=(0, 0))
    mine, frozen = ConditionEnv(zero), Env()
    for seed in DEV_SEEDS[:3]:
        a, b = mine.reset(seed), frozen.reset(seed)
        pa, pb = ExpertPolicy(), ExpertPolicy()
        for _ in range(100):
            a, b = mine.step(pa(a)), frozen.step(pb(b))
            for key in ("cube_pose", "joint_pos", "time"):
                assert np.asarray(a[key]).tobytes() == np.asarray(b[key]).tobytes()


def test_a_delay_does_not_carry_over_into_the_next_episode():
    env = ConditionEnv(Condition("d", push_step=(5, 5), push_speed=(0.6, 0.6), obs_delay=(2, 2)))
    for seed in (DEV_V2[0], DEV_V2[1]):
        obs = env.reset(seed)
        assert obs["cube_pose"].tobytes() == env.cube_pose().tobytes()          # the first view is this episode's


def test_restoring_a_snapshot_replays_the_same_noisy_delayed_observations():
    env = ConditionEnv(Condition("both", obs_noise=(0.01, 0.01), obs_delay=(2, 2)))
    arm = env.reset(DEV_V2[0])["joint_pos"].copy()
    for _ in range(4):
        env.step(arm)
    snap = env.snapshot()
    first = [env.step(arm)["cube_pose"].tobytes() for _ in range(5)]
    env.restore(snap)
    assert [env.step(arm)["cube_pose"].tobytes() for _ in range(5)] == first


# ---- L1: physics axes applied per episode ----
from dataclasses import replace

from rll.condition import PHYSICS, PHYSICS_SOFTNESS, PHYSICS_SOLVER, PHYSICS_TIMESTEP


def _seed_with_substeps(condition, wanted: int) -> int:
    return next(s for s in DEV_V2 if condition.draw(s).substeps == wanted)


@pytest.mark.parametrize("substeps", [5, 10, 20])
def test_whatever_timestep_is_drawn_one_control_step_is_50_ms_of_simulated_time(substeps):
    env = ConditionEnv(PHYSICS_TIMESTEP)
    obs = env.reset(_seed_with_substeps(PHYSICS_TIMESTEP, substeps))
    t0 = obs["time"]
    obs = env.step(obs["joint_pos"])                         # hold the joints where they are
    assert obs["time"] - t0 == pytest.approx(0.05, abs=1e-9)
    assert env.model.opt.timestep == pytest.approx(0.05 / substeps, abs=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("substeps", [5, 20])
def test_the_expert_still_needs_a_full_second_of_simulated_time_to_succeed_at_any_timestep(substeps):
    env = ConditionEnv(PHYSICS_TIMESTEP)
    obs, policy = env.reset(_seed_with_substeps(PHYSICS_TIMESTEP, substeps)), ExpertPolicy()
    for _ in range(300):
        obs = env.step(policy(obs))
        if env.success():
            break
    assert env.success() and obs["time"] > 1.0


def test_the_solver_iterations_of_the_model_are_the_drawn_ones():
    env = ConditionEnv(PHYSICS_SOLVER)
    for seed in DEV_V2[:10]:
        env.reset(seed)
        assert env.model.opt.iterations == PHYSICS_SOLVER.draw(seed).solver_iters


def _resting_height(condition, seed) -> float:
    env = ConditionEnv(condition)
    obs = env.reset(seed)
    rest = obs["joint_pos"]
    for _ in range(10):
        obs = env.step(rest)
    return float(obs["cube_pose"][2])


def test_a_softer_contact_lets_the_resting_cube_sink_deeper_than_a_stiffer_one():
    soft, stiff = replace(PHYSICS_SOFTNESS, softness=(3.0, 3.0)), replace(PHYSICS_SOFTNESS, softness=(0.5, 0.5))
    assert _resting_height(soft, DEV_V2[0]) < _resting_height(stiff, DEV_V2[0])


def test_an_env_reused_over_two_physics_episodes_traces_the_second_one_like_a_fresh_env():
    seeds = (_seed_with_substeps(PHYSICS, 5), _seed_with_substeps(PHYSICS, 20))
    reused, fresh = ConditionEnv(PHYSICS), ConditionEnv(PHYSICS)
    obs, policy = reused.reset(seeds[0]), ExpertPolicy()
    for _ in range(5):
        obs = reused.step(policy(obs))
    a, b = reused.reset(seeds[1]), fresh.reset(seeds[1])
    pa, pb = ExpertPolicy(), ExpertPolicy()
    for _ in range(40):
        a, b = reused.step(pa(a)), fresh.step(pb(b))
        assert a["cube_pose"].tobytes() == b["cube_pose"].tobytes()
    assert reused.model.opt.timestep == fresh.model.opt.timestep


def test_standard_still_has_the_frozen_physics_after_a_physics_condition_was_built_elsewhere():
    ConditionEnv(PHYSICS).reset(DEV_V2[0])
    env = ConditionEnv(STANDARD)
    env.reset(DEV_V2[0])
    assert env.model.opt.timestep == 0.005 and env.model.opt.iterations == 10
