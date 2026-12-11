"""K1 seam S1: the task registry. A predicate reads only an episode's arrays; it must tell lift from place."""
import numpy as np
import pytest
from synthetic_episodes import TARGET, episode, lift_episode, place_episode
from teleop_il.env import LIFT_THRESHOLD

from rll.place import MAX_BOTTOM, TOLERANCE
from rll.sort_scene import CUBE_HALF as SORT_CUBE_HALF
from rll.sort_scene import TRAYS
from rll.sort_scene import sentence_for as sort_sentence
from rll.tasks import TASKS, performs, sentence_for


def test_registry_has_lift_place_and_sort_with_three_distinct_sentences_each():
    assert set(TASKS) == {"lift", "place", "sort"}
    for task in TASKS.values():
        assert len(task.sentences) == 3 and len(set(task.sentences)) == 3
    assert not set(TASKS["lift"].sentences) & set(TASKS["place"].sentences)
    assert TASKS["sort"].sentences == tuple(sort_sentence(tray) for tray in TRAYS)


def test_sort_sentence_checks_the_named_tray_from_the_cube_array():
    e = episode(1, final_bottom=0.0)
    for tray, spec in TRAYS.items():
        pose = e.cube_pose.copy()
        pose[-1, :3] = (*spec.center_xy, spec.floor_top + SORT_CUBE_HALF)
        placed = type(e)(**{**e.__dict__, "cube_pose": pose})
        assert performs("sort", placed, sort_sentence(tray))
        for other in set(TRAYS) - {tray}:
            assert not performs("sort", placed, sort_sentence(other))


def test_a_lifted_cube_performs_lift_and_not_place():
    e = lift_episode(1)
    assert performs("lift", e) and not performs("place", e)


def test_a_placed_cube_performs_place_and_not_lift():
    e = place_episode(1)
    assert performs("place", e) and not performs("lift", e)


def test_lift_needs_the_cube_held_up_in_the_last_row_not_just_once():
    """A place path that goes up and comes down again must not count as a lift."""
    e = place_episode(1)
    z = e.cube_pose.copy()
    z[10, 2] += LIFT_THRESHOLD + 0.05
    assert not performs("lift", type(e)(**{**e.__dict__, "cube_pose": z}))


def test_a_lift_just_under_the_threshold_is_not_a_lift():
    assert not performs("lift", episode(1, final_bottom=LIFT_THRESHOLD - 0.001))


def test_a_cube_left_on_the_table_away_from_the_target_is_not_a_place():
    e = episode(1, final_bottom=0.0, final_xy=(0.2, 0.0), target=TARGET)
    assert not performs("place", e)


def test_place_tolerance_is_the_place_environments_own():
    inside = episode(1, final_bottom=0.0, final_xy=(TARGET[0] + TOLERANCE - 0.001, TARGET[1]), target=TARGET)
    outside = episode(1, final_bottom=0.0, final_xy=(TARGET[0] + TOLERANCE + 0.001, TARGET[1]), target=TARGET)
    assert performs("place", inside) and not performs("place", outside)


def test_a_cube_held_above_its_target_is_not_a_place():
    assert not performs("place", episode(1, final_bottom=MAX_BOTTOM + 0.01, final_xy=tuple(TARGET), target=TARGET))


def test_a_cube_held_above_the_target_is_not_a_lift_where_a_target_is_stored():
    """Lift means held up and away from any target: held over the target it is a place that was not finished."""
    over_target = episode(1, final_bottom=LIFT_THRESHOLD + 0.03, final_xy=tuple(TARGET), target=TARGET)
    elsewhere = episode(1, final_bottom=LIFT_THRESHOLD + 0.03, final_xy=(0.2, 0.0), target=TARGET)
    assert not performs("lift", over_target) and performs("lift", elsewhere)


def test_an_episode_with_no_stored_target_does_not_perform_place():
    assert not performs("place", episode(1, final_bottom=0.0, final_xy=tuple(TARGET)))


def test_an_unknown_task_name_is_an_error():
    with pytest.raises(KeyError):
        performs("stack", lift_episode(1))
    with pytest.raises(KeyError):
        sentence_for("stack", 1, 0)


def test_the_sentence_of_an_episode_is_fixed_by_task_seed_and_index():
    assert sentence_for("lift", 600, 3) == sentence_for("lift", 600, 3)
    assert sentence_for("lift", 600, 3) in TASKS["lift"].sentences
    assert sentence_for("place", 600, 3) in TASKS["place"].sentences


def test_over_many_episodes_every_paraphrase_is_used_and_none_dominates():
    for name, task in TASKS.items():
        chosen = [sentence_for(name, 5000 + i, i) for i in range(300)]
        counts = [chosen.count(s) for s in task.sentences]
        assert all(c > 60 for c in counts), (name, counts)


def test_the_choice_depends_on_the_seed_and_the_index():
    by_seed = {sentence_for("lift", s, 0) for s in range(50)}
    by_index = {sentence_for("lift", 7, i) for i in range(50)}
    assert len(by_seed) == 3 and len(by_index) == 3
    assert np.all([sentence_for("lift", 7, i) == sentence_for("lift", 7, i) for i in range(5)])
