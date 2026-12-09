"""K1 hold-out behavior at the task registry and task-sentence CLI seams."""

from rll.tasks import TASKS, sentence_for

_CAPTURED_SENTENCE_INDEXES = {
    "lift": (
        "22002221011220212100211000221221121100010212101122120022010100200002110101100221021011220100100011111120"
        "122000121112202002200110102122021111220210101120200101002220201200200011000210211012022202100000"
    ),
    "place": (
        "01212110111010220001020201111001200120220221012200122121101122120211220220201221002212201200202120112111"
        "122221020112211021000110001102120110021120100221220101200100111022100120122220202211010020100111"
    ),
}


def test_default_sentence_choices_match_the_pre_change_mapping_for_400_pairs():
    for task, expected in _CAPTURED_SENTENCE_INDEXES.items():
        sentences = TASKS[task].sentences
        actual = "".join(
            str(sentences.index(sentence_for(task, seed, index)))
            for seed in range(10)
            for index in range(20)
        )
        assert actual == expected


def test_hold_out_never_selects_that_sentence_and_uses_both_others_deterministically():
    for task, registered in TASKS.items():
        for hold_out in range(3):
            first = [sentence_for(task, 5000 + index, index, hold_out=hold_out) for index in range(300)]
            second = [sentence_for(task, 5000 + index, index, hold_out=hold_out) for index in range(300)]
            assert first == second
            assert set(first) == set(registered.sentences) - {registered.sentences[hold_out]}


def test_an_out_of_range_hold_out_is_an_error_not_a_silent_no_op():
    import pytest

    for bad in (3, -1, 7, "1", 1.0):
        with pytest.raises(ValueError):
            sentence_for("lift", 1, 0, hold_out=bad)
