"""J1 seam S1: the safety filter as a harness policy (obs -> 6 joint targets)."""
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from teleop_il.env import CONTROL_DT, HOME_ARM, HOME_GRIPPER, Env

from rll.safety_filter import Limits, SafetyFilter

HOME = np.array([*HOME_ARM, HOME_GRIPPER])
MID = HOME.copy()
MID[3] = 1.6                      # the home pose itself sits 2 mrad from the wrist_flex limit, inside the inset band


class Fixed:
    """A policy that always returns the same command."""

    def __init__(self, command):
        self.command = np.asarray(command, float)

    def __call__(self, obs):
        return self.command.copy()


def obs_at(joints):
    return {"joint_pos": np.asarray(joints, float), "cube_pose": np.array([0.2, 0, 0.02, 1, 0, 0, 0]), "time": 0.0}


@pytest.fixture(scope="module")
def limits():
    return Limits.default()


def test_the_default_range_is_the_robots_joint_range(limits):
    assert limits.low[3] == pytest.approx(-1.658, abs=1e-3) and limits.high[3] == pytest.approx(1.658, abs=1e-3)
    assert limits.low[5] == pytest.approx(-0.175, abs=1e-3) and limits.high[5] == pytest.approx(1.745, abs=1e-3)


def test_a_command_inside_every_limit_is_returned_unchanged(limits):
    command = MID + np.array([0.01, -0.02, 0.01, 0.0, 0.0, 0.1])
    out = SafetyFilter(Fixed(command), limits)(obs_at(MID))
    assert np.array_equal(out, command)


def test_an_arm_command_past_the_range_is_held_the_inset_inside_it(limits):
    start = HOME.copy()
    start[3] = limits.high[3] - 0.04                 # wrist_flex near its upper limit, 0.04 rad below it
    command = start.copy()
    command[3] = limits.high[3] + 0.5                # asks for far beyond the limit
    out = SafetyFilter(Fixed(command), limits)(obs_at(start))
    assert out[3] == pytest.approx(limits.high[3] - limits.inset)
    assert np.array_equal(out[[0, 1, 2, 4, 5]], command[[0, 1, 2, 4, 5]])


def test_the_gripper_is_held_the_inset_inside_its_range_too(limits):
    start = HOME.copy()
    start[5] = limits.low[5] + 0.1                      # nearly closed, so the gripper's own speed cap does not apply
    command = start.copy()
    command[5] = limits.low[5] - 0.3
    out = SafetyFilter(Fixed(command), limits)(obs_at(start))
    assert out[5] == pytest.approx(limits.low[5] + limits.inset)


def test_an_arm_step_faster_than_the_speed_limit_is_cut_to_it(limits):
    reach = limits.speed_fraction * limits.arm_speed * CONTROL_DT      # the farthest an arm joint may be sent in one control step
    command = HOME.copy()
    command[1] += 3 * reach
    command[2] -= 3 * reach
    out = SafetyFilter(Fixed(command), limits)(obs_at(HOME))
    assert out[1] == pytest.approx(HOME[1] + reach) and out[2] == pytest.approx(HOME[2] - reach)
    assert np.array_equal(out[[0, 3, 4, 5]], np.clip(command, *_inset(limits))[[0, 3, 4, 5]])


def test_the_gripper_command_moves_at_most_its_own_speed_per_step_and_none_means_no_cap(limits):
    command = HOME.copy()
    command[5] = limits.low[5] + limits.inset                   # a full close from the open home value in one step
    out = SafetyFilter(Fixed(command), limits)(obs_at(HOME))
    assert out[5] == pytest.approx(HOME[5] - limits.gripper_speed * CONTROL_DT)
    uncapped = replace(limits, gripper_speed=None)
    assert SafetyFilter(Fixed(command), uncapped)(obs_at(HOME))[5] == pytest.approx(command[5])


def _inset(limits):
    return np.array(limits.low) + limits.inset, np.array(limits.high) - limits.inset


# ---- workspace: the gripper frame stays inside the box (forward kinematics read from the simulator, not the filter's) ----
@pytest.fixture(scope="module")
def sim():
    return Env()


def gripper_at(sim, joints):
    sim.reset(0)
    sim.data.qpos[sim._arm_qadr[:len(joints)]] = joints
    mujoco.mj_forward(sim.model, sim.data)
    return sim.ee_position()


def inside_box(limits, p):
    return bool(np.all(p >= np.array(limits.box_low)) and np.all(p <= np.array(limits.box_high)))


def play(filt, sim, start, steps):
    """Kinematic playback (no physics): each step the filter sees the joints it returned the step before."""
    joints, path = np.array(start, float), []
    for _ in range(steps):
        joints = filt(obs_at(joints))
        path.append(gripper_at(sim, joints))
    return joints, path


def test_the_home_pose_is_inside_the_box(limits, sim):
    assert inside_box(limits, gripper_at(sim, HOME))


def test_every_start_pose_draw_starts_inside_the_region_the_filter_keeps(limits):
    from rll.condition import START_POSE
    from rll.condition_env import ConditionEnv
    from rll.seeds import DEV_V2
    env = ConditionEnv(START_POSE)
    low, high = np.array(limits.box_low) + limits.box_slack, np.array(limits.box_high) - limits.box_slack
    for seed in DEV_V2:
        env.reset(seed)
        p = env.ee_position()
        assert np.all(p >= low) and np.all(p <= high), (seed, p)


def test_a_command_toward_the_edge_is_stopped_at_the_box(limits, sim):
    command = HOME.copy()
    command[1] += 1.0
    command[2] += 1.0                           # the gripper would go back through the base (x below 0.14)
    _, path = play(SafetyFilter(Fixed(command), limits), sim, HOME, 40)
    assert all(inside_box(limits, p) for p in path)
    assert path[-1][0] < limits.box_low[0] + limits.box_slack[0] + 0.02       # it did go to the edge, not stall at home


def test_from_outside_the_box_the_arm_is_sent_back_toward_the_last_pose_seen_inside(limits, sim):
    out = HOME.copy()
    out[1] += 0.8
    out[2] += 0.8                               # the gripper is at x = 0.005, outside the box
    assert not inside_box(limits, gripper_at(sim, out))
    farther = out.copy()
    farther[1] += 0.2
    farther[2] += 0.2
    filt = SafetyFilter(Fixed(farther), limits)
    filt.reset()
    assert np.array_equal(filt(obs_at(out))[:5], out[:5])            # nothing seen inside yet: it holds, no farther out
    filt._policy.command = HOME                                      # a first sighting inside the box (the home pose)
    filt(obs_at(HOME))
    filt._policy.command = farther
    sent = filt(obs_at(out))
    assert gripper_at(sim, sent[:5])[0] > gripper_at(sim, out)[0]    # it moved toward home, not farther out


def test_a_command_back_toward_the_box_is_allowed_from_outside_it(limits, sim):
    out = HOME.copy()
    out[1] += 0.8
    out[2] += 0.8
    back = out.copy()
    back[1] -= 0.1
    back[2] -= 0.1
    moved = SafetyFilter(Fixed(back), limits)(obs_at(out))
    assert gripper_at(sim, moved[:5])[0] > gripper_at(sim, out)[0]


def test_the_workspace_cut_leaves_the_gripper_command_alone(limits):
    command = HOME.copy()
    command[1] += 1.0
    command[2] += 1.0
    command[5] = HOME[5] - 0.05
    assert SafetyFilter(Fixed(command), limits)(obs_at(HOME))[5] == pytest.approx(HOME[5] - 0.05)


# ---- counted per run ----
def test_each_episode_counts_its_steps_and_the_interventions_by_type(limits):
    filt = SafetyFilter(Fixed(MID), limits)
    filt.reset()
    filt(obs_at(MID))                                                       # nothing to do
    far = MID.copy()
    far[3] = limits.high[3] + 0.5
    filt._policy.command = far
    filt(obs_at(MID))                                                       # a range clip only: the clip leaves a 0.03 rad step
    quick = MID.copy()
    quick[0] += 0.3                                                          # 6 rad/s on the pan joint: a speed cut only
    filt._policy.command = quick
    filt(obs_at(MID))
    filt.reset()
    filt._policy.command = MID
    filt(obs_at(MID))
    first, second = filt.episodes
    assert first == {"steps": 3, "joint": 1, "speed": 1, "workspace": 0}
    assert second == {"steps": 1, "joint": 0, "speed": 0, "workspace": 0}


def test_a_clip_under_a_milliradian_is_not_counted(limits):
    command = MID.copy()
    command[5] = limits.low[5] + limits.inset - 0.0005      # 0.5 mrad past the inset: not counted
    start = MID.copy()
    start[5] = limits.low[5] + 0.1
    command[:5] = start[:5]
    filt = SafetyFilter(Fixed(command), limits)
    filt.reset()
    out = filt(obs_at(start))
    assert out[5] == pytest.approx(limits.low[5] + limits.inset) and filt.episodes[0]["joint"] == 0


def test_a_workspace_cut_is_counted(limits):
    command = MID.copy()
    command[1] += 1.0
    command[2] += 1.0
    filt = SafetyFilter(Fixed(command), limits)
    filt.reset()
    joints = MID
    for _ in range(40):
        joints = filt(obs_at(joints))
    assert filt.episodes[0]["workspace"] > 0 and filt.episodes[0]["steps"] == 40


# ---- the margin grows with the speed toward a limit; a joint resting at its limit keeps the small one ----
def test_a_joint_moving_into_its_limit_is_stopped_earlier_than_one_resting_there(limits):
    pinned = MID.copy()
    pinned[3] = limits.high[3] - limits.inset                  # resting at the filter's edge: allowed to stay
    command = pinned.copy()
    command[3] = limits.high[3]
    still = SafetyFilter(Fixed(command), limits)
    still.reset()
    still(obs_at(pinned))
    assert still(obs_at(pinned))[3] == pytest.approx(limits.high[3] - limits.inset)
    moving = SafetyFilter(Fixed(command), limits)
    moving.reset()
    before = pinned.copy()
    before[3] -= 0.1                                           # it was 0.1 rad lower one step ago: 2 rad/s toward the limit
    moving(obs_at(before))
    expected = limits.high[3] - limits.inset - limits.inset_gain * 2.0
    assert moving(obs_at(pinned))[3] == pytest.approx(expected)


def test_a_joint_moving_away_from_a_limit_gets_no_extra_margin(limits):
    start = MID.copy()
    start[3] = limits.high[3] - 0.1
    command = start.copy()
    command[3] = limits.high[3]
    filt = SafetyFilter(Fixed(command), limits)
    filt.reset()
    before = start.copy()
    before[3] += 0.05                                          # one step ago it was higher: moving down, away from the limit
    filt(obs_at(before))
    out = filt(obs_at(start))
    assert out[3] == pytest.approx(min(limits.high[3] - limits.inset, start[3] + limits.speed_fraction * limits.arm_speed * CONTROL_DT))
