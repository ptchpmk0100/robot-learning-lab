"""S1: a condition and a seed fully determine what is drawn; ranges are literals Khoi accepted at G1."""
from dataclasses import replace

from rll.condition import STANDARD, TURNED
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
