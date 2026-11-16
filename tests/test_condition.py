"""S1: a condition and a seed fully determine what is drawn; ranges are literals Khoi accepted at G1."""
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
