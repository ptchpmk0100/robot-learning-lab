"""S1: a condition and a seed fully determine what is drawn; ranges are literals Khoi accepted at G1."""
from dataclasses import replace

import pytest

from rll.condition import Condition, STANDARD, TURNED
from rll.seeds import DEV_V2


def test_turned_starts_at_plus_minus_45_degrees_and_standard_changes_nothing():
    assert TURNED.yaw_deg == (-45.0, 45.0)
    assert all(STANDARD.draw(seed).yaw_deg == 0.0 for seed in DEV_V2)


def test_a_draw_is_a_pure_function_of_the_seed():
    assert TURNED.draw(40_007) == TURNED.draw(40_007)
    assert TURNED.draw(40_007) != TURNED.draw(40_008)


def test_every_draw_lies_inside_the_range_and_covers_most_of_it():
    yaws = [TURNED.draw(seed).yaw_deg for seed in DEV_V2]
    assert all(-45.0 <= y <= 45.0 for y in yaws)
    assert min(yaws) < -35.0 and max(yaws) > 35.0


def test_halving_halves_the_distance_from_the_default_and_names_the_same_condition():
    half = TURNED.halved()
    assert half.name == "turned"
    assert half.yaw_deg == (-22.5, 22.5)
    assert half.halved().yaw_deg == (-11.25, 11.25)


# ---- A1-02: size, mass and friction, arm start pose ----
from rll.condition import HEAVY_SLIPPERY, SIZE, START_POSE


def test_the_physical_conditions_start_at_the_ranges_khoi_accepted():
    assert SIZE.half_edge == (0.015, 0.025)
    assert HEAVY_SLIPPERY.mass_scale == (0.5, 3.0) and HEAVY_SLIPPERY.friction_scale == (0.5, 1.5)
    assert START_POSE.start_offset_rad == (-0.2, 0.2)


def test_every_physical_draw_lies_inside_its_range_and_start_offsets_cover_five_joints():
    for seed in DEV_V2:
        assert 0.015 <= SIZE.draw(seed).half_edge <= 0.025
        d = HEAVY_SLIPPERY.draw(seed)
        assert 0.5 <= d.mass_scale <= 3.0 and 0.5 <= d.friction_scale <= 1.5
        offsets = START_POSE.draw(seed).start_offset
        assert len(offsets) == 5 and all(-0.2 <= o <= 0.2 for o in offsets)


def test_an_axis_a_condition_leaves_alone_stays_at_its_default_and_axes_are_drawn_independently():
    d = SIZE.draw(40_003)
    assert (d.yaw_deg, d.mass_scale, d.friction_scale, d.start_offset) == (0.0, 1.0, 1.0, (0.0,) * 5)
    assert HEAVY_SLIPPERY.draw(40_003).mass_scale != HEAVY_SLIPPERY.draw(40_003).friction_scale
    assert TURNED.draw(40_003).yaw_deg == replace(TURNED, name="x", half_edge=(0.01, 0.03)).draw(40_003).yaw_deg


def test_halving_moves_every_axis_halfway_back_to_its_default():
    assert SIZE.halved().half_edge == (0.0175, 0.0225)
    assert HEAVY_SLIPPERY.halved().mass_scale == (0.75, 2.0)
    assert HEAVY_SLIPPERY.halved().friction_scale == (0.75, 1.25)
    assert START_POSE.halved().start_offset_rad == (-0.1, 0.1)


# ---- A1-03: push ----
import math

from rll.condition import PUSH


def test_adding_the_push_axes_left_every_earlier_draw_where_it_was():
    """Golden values printed by the code before the push axes existed (command: Condition.draw on seed 40003)."""
    assert TURNED.draw(40_003).yaw_deg == -27.174816285817325
    assert SIZE.draw(40_003).half_edge == 0.024279320557541652
    d = HEAVY_SLIPPERY.draw(40_003)
    assert (d.mass_scale, d.friction_scale) == (1.0334693996917026, 0.8400633288465443)
    assert START_POSE.draw(40_003).start_offset[0] == -0.0426120479164942


def test_push_starts_at_the_strength_khoi_accepted_and_standard_has_no_push():
    assert PUSH.push_speed == (0.2, 0.2) and PUSH.push_step == (20, 60)
    assert all(STANDARD.draw(seed).push_speed == 0.0 for seed in DEV_V2)
    assert not STANDARD.pushes and not TURNED.pushes and PUSH.pushes


def test_every_push_draw_is_a_whole_step_inside_the_range_with_any_horizontal_direction():
    draws = [PUSH.draw(seed) for seed in DEV_V2]
    assert all(isinstance(d.push_step, int) and 20 <= d.push_step <= 60 for d in draws)
    assert min(d.push_step for d in draws) < 25 and max(d.push_step for d in draws) > 55
    assert all(0.0 <= d.push_angle < 2 * math.pi and d.push_speed == 0.2 for d in draws)
    assert min(d.push_angle for d in draws) < 0.5 and max(d.push_angle for d in draws) > 5.8


def test_halving_a_push_halves_its_speed_and_leaves_the_step_range_alone():
    half = PUSH.halved()
    assert half.push_speed == (0.1, 0.1) and half.push_step == (20, 60)


def test_raising_a_push_multiplies_its_speed_and_nothing_else():
    harder = PUSH.raised(1.5)
    assert harder.push_speed == pytest.approx((0.3, 0.3)) and harder.push_step == (20, 60) and harder.name == "push"


# ---- A1-04: observation noise and delay ----
from rll.condition import DELAY, NOISE


def test_noise_and_delay_start_at_the_strengths_khoi_accepted_and_only_they_corrupt_the_observation():
    assert NOISE.obs_noise == (0.01, 0.01) and DELAY.obs_delay == (2, 2)
    assert NOISE.corrupts_observation and DELAY.corrupts_observation
    assert not any(c.corrupts_observation for c in (STANDARD, TURNED, SIZE, HEAVY_SLIPPERY, START_POSE, PUSH))
    d = STANDARD.draw(40_003)
    assert (d.obs_noise, d.obs_delay) == (0.0, 0)


def test_a_delay_is_drawn_as_a_whole_number_of_control_steps():
    assert all(DELAY.draw(seed).obs_delay == 2 and isinstance(DELAY.draw(seed).obs_delay, int) for seed in DEV_V2[:10])
    mixed = Condition("mixed", obs_delay=(0, 4))
    assert {mixed.draw(seed).obs_delay for seed in DEV_V2} == {0, 1, 2, 3, 4}


def test_halving_moves_noise_and_delay_toward_none():
    assert NOISE.halved().obs_noise == (0.005, 0.005)
    assert DELAY.halved().obs_delay == (1.0, 1.0) and DELAY.halved().halved().draw(40_000).obs_delay == 0
