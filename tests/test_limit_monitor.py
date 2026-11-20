"""J1 seam S2: the monitor reads limit violations from simulator state, with nothing taken from the filter."""
import subprocess
import sys
from dataclasses import replace

import mujoco
import numpy as np
from teleop_il.env import HOME_ARM, HOME_GRIPPER, Env

from rll.limit_monitor import MonitoredEnv
from rll.limits import Limits

HOME = np.array([*HOME_ARM, HOME_GRIPPER])
LIMITS = Limits.default()


def run(command, steps=20, env=None):
    env = MonitoredEnv(Env(), LIMITS) if env is None else env
    env.reset(0)
    for _ in range(steps):
        env.step(command)
    return env



def test_holding_still_breaks_no_limit():
    env = run(HOME)
    assert env.violations() == {"steps": 20, "joint": 0, "speed": 0, "workspace": 0, "seeds": 0}


def test_a_fast_swing_of_the_pan_joint_is_a_speed_and_workspace_violation():
    command = HOME.copy()
    command[0] = 1.9                                         # measured in the simulator: 4.8 rad/s, gripper at x = -0.006
    v = run(command).violations()
    assert v["speed"] > 0 and v["workspace"] > 0 and v["seeds"] == 1


def test_a_gripper_pulled_back_through_the_base_is_a_workspace_violation():
    command = HOME.copy()
    command[1] += 0.8
    command[2] += 0.8                                        # gripper frame at x = 0.005 m, behind the box's 0.14 m edge
    assert run(command).violations()["workspace"] > 0


def test_a_joint_state_past_its_range_is_a_joint_violation():
    env = MonitoredEnv(Env(), replace(LIMITS, joint_tolerance=0.0))
    env.reset(0)
    joint = env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_flex")]
    env.data.qpos[env._arm_qadr[3]] = LIMITS.high[3]
    env.data.qvel[joint] = 10.0                                  # driven into its limit: the soft limit lets the joint go past (+0.02 rad)
    mujoco.mj_forward(env.model, env.data)
    env.step(HOME)
    assert env.violations()["joint"] > 0


def test_a_joint_state_past_its_range_by_less_than_the_tolerance_is_not_counted_but_is_recorded():
    env = MonitoredEnv(Env(), replace(LIMITS, joint_tolerance=0.05))
    env.reset(0)
    joint = env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_flex")]
    env.data.qpos[env._arm_qadr[3]] = LIMITS.high[3]
    env.data.qvel[joint] = 10.0
    mujoco.mj_forward(env.model, env.data)
    env.step(HOME)
    assert env.violations()["joint"] == 0 and env.episodes[0]["joint_max"] > 0.01


def test_each_episode_is_recorded_with_its_seed_and_worst_excess():
    env = run(HOME, steps=3)
    command = HOME.copy()
    command[1] += 0.8
    command[2] += 0.8
    env.reset(7)
    for _ in range(20):
        env.step(command)
    clean, bad = env.episodes
    assert clean["seed"] == 0 and clean["workspace"] == 0 and bad["seed"] == 7 and bad["workspace"] > 0
    assert bad["workspace_max"] > 0.03 and bad["steps"] == 20


def test_the_environment_still_works_through_the_wrapper():
    env = MonitoredEnv(Env(), LIMITS)
    assert env.reset(0)["joint_pos"].shape == (6,) and env.success() is False
    low, high = env.action_bounds
    assert low.shape == (6,) and high.shape == (6,)


def test_the_monitor_does_not_import_the_filter():
    code = "import sys, rll.limit_monitor; sys.exit(1 if 'rll.safety_filter' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
