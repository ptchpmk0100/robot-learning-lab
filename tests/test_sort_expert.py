"""T2 seams: the home-aware controller and observation-only sorting expert."""
import copy
import math

import mujoco
import numpy as np
import pytest
from teleop_il.ik import _align_axis_down

from rll.seeds import SORT_TUNE_SEEDS
from rll.sort_expert import SortArmController, SortExpert, _trial
from rll.sort_scene import (
    EPISODE_STEPS,
    SORT_HOME,
    SOURCE_TRAY,
    TRAYS,
    SortEnv,
    build_sort_model,
)


def test_controller_home_and_orientation_follow_sort_home():
    controller = SortArmController()
    model = build_sort_model()
    data = mujoco.MjData(model)
    data.qpos[:6] = SORT_HOME
    data.qpos[4] = SORT_HOME[4]
    mujoco.mj_forward(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    expected = _align_axis_down(data.site_xmat[site].reshape(3, 3))

    assert np.allclose(controller.home_joints, SORT_HOME)
    assert np.allclose(controller._home_rotation, expected)
    assert math.isclose(controller.home_joints[4], SORT_HOME[4])


def test_controller_reaches_every_tray():
    controller = SortArmController()
    model = controller._model
    data = mujoco.MjData(model)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    centres = [tray.center_xy for tray in TRAYS.values()] + [SOURCE_TRAY.center_xy]

    for xy in centres:
        controller.reset()
        target = np.array([*xy, 0.10])
        for fraction in np.linspace(0.1, 1.0, 10):
            joints = controller.track(
                controller.home_position + fraction * (target - controller.home_position), 40
            )
        joints = controller.track(target, 300)
        data.qpos[:] = joints
        mujoco.mj_forward(model, data)

        assert np.linalg.norm(data.site_xpos[site] - target) < 0.005
        assert joints[4] < -0.5


def test_expert_reads_only_the_observation():
    obs = SortEnv().reset(9_900, tray="middle")
    copied = copy.deepcopy(obs)
    expert = SortExpert()

    action = expert(copied)

    assert action.shape == (6,)
    assert np.isfinite(action).all()


def _episode(env, expert, seed, tray, instruction_tray=None):
    obs = env.reset(seed, tray=tray)
    expert.reset()
    for step in range(EPISODE_STEPS):
        policy_obs = copy.deepcopy(obs)
        if instruction_tray is not None:
            policy_obs["target_tray"] = instruction_tray
            policy_obs["task"] = f"Put the green cube in the {instruction_tray} tray."
        obs = env.step(expert(policy_obs))
        if env.success():
            return step + 1
    return None


def test_expert_sorts_into_each_tray():
    env = SortEnv()
    expert = SortExpert()

    steps = {
        tray: [_episode(env, expert, seed, tray) for seed in SORT_TUNE_SEEDS[:5]]
        for tray in TRAYS
    }

    assert all(step is not None for tray_steps in steps.values() for step in tray_steps)


def test_expert_sent_to_other_tray_scores_zero():
    env = SortEnv()

    steps = _episode(env, SortExpert(), SORT_TUNE_SEEDS[2], "left", instruction_tray="right")

    assert steps is None
    assert np.linalg.norm(env.object_pose("green cube")[:2] - TRAYS["right"].center_xy) < 0.04


def test_closed_loop_zero_noise_matches_or_beats_open_loop():
    env = SortEnv()
    opened = SortExpert()
    closed = SortExpert(closed_loop=True)
    opened_successes = closed_successes = 0
    for seed in SORT_TUNE_SEEDS[:5]:
        open_success, open_pick = _trial(env, seed, opened)
        closed_success, closed_pick = _trial(env, seed, closed)
        opened_successes += open_success
        closed_successes += closed_success
        assert np.linalg.norm(closed_pick - open_pick) <= 0.001
    assert closed_successes >= opened_successes


@pytest.mark.parametrize("reactive", [False, True])
def test_closed_loop_ik_starts_from_latest_joint_measurement(reactive):
    obs = SortEnv().reset(SORT_TUNE_SEEDS[0])
    closed = SortExpert(closed_loop=True, reactive=reactive)
    closed(obs)
    moved = {**obs, "joint_pos": obs["joint_pos"] + [0.2, 0, 0, 0, 0, 0]}
    observed_starts = []
    track = closed._arm.track

    def observe_start(target, iterations):
        observed_starts.append(closed._arm._cfg.q.copy())
        return track(target, iterations)

    closed._arm.track = observe_start
    closed.actions(moved, np.array([0.005, 0, 0]))
    np.testing.assert_array_equal(observed_starts, [moved["joint_pos"]] * 2)


@pytest.mark.parametrize("closed_loop", [False, True])
@pytest.mark.parametrize("seed", SORT_TUNE_SEEDS[:5])
def test_reactive_expert_sorts_without_an_early_still_run(seed, closed_loop):
    env = SortEnv()
    expert = SortExpert(reactive=True, closed_loop=closed_loop)
    obs = env.reset(seed)
    still_run = longest_still = 0
    for step in range(EPISODE_STEPS):
        previous_joints = obs["joint_pos"]
        obs = env.step(expert(obs))
        if step < 100:
            joint_move = np.abs(obs["joint_pos"] - previous_joints).max()
            still_run = still_run + 1 if joint_move < 0.002 else 0
            longest_still = max(longest_still, still_run)
        if env.success():
            break
    assert longest_still <= 5
    assert env.success()
