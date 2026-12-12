from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from teleop_il.env import build_model

from rll.limits import N_ARM, Limits


def test_default_bounds_follow_the_models_actuator_targets_including_the_gripper():
    ranges = build_model(with_cube=False).actuator_ctrlrange
    limits = Limits.default()

    assert N_ARM == 5
    assert isinstance(limits.low, tuple) and isinstance(limits.high, tuple)
    assert len(limits.low) == len(limits.high) == N_ARM + 1
    np.testing.assert_array_equal(limits.low, ranges[:, 0])
    np.testing.assert_array_equal(limits.high, ranges[:, 1])


def test_shared_defaults_define_joint_speed_and_workspace_limits():
    limits = Limits.default()

    assert (limits.inset, limits.inset_gain, limits.joint_tolerance) == (0.003, 0.02, 0.02)
    assert (limits.arm_speed, limits.gripper_speed, limits.speed_fraction) == (3.5, 2.0, 0.5)
    assert limits.box_low == (0.12, -0.20, 0.0)
    assert limits.box_high == (0.34, 0.20, 0.24)
    assert limits.box_slack == (0.02, 0.02, 0.01)


def test_a_limits_profile_can_disable_the_gripper_cap_without_mutating_the_default():
    default = Limits.default()
    uncapped = replace(default, gripper_speed=None)

    assert uncapped.gripper_speed is None
    assert uncapped.low == default.low and uncapped.high == default.high
    with pytest.raises(FrozenInstanceError, match="gripper_speed"):
        default.gripper_speed = None
    assert default.gripper_speed == 2.0


def test_limits_requires_both_bounds():
    with pytest.raises(TypeError, match="required positional argument: 'high'"):
        Limits(low=(-1.0,) * (N_ARM + 1))
