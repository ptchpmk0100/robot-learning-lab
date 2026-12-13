"""The tray one-hot written into the training data and the one the policy server feeds at scoring must be the same numbers.

scripts/add_tray_state.py writes the training one-hot; tools/lerobot_policy_server.py builds it from the sentence at scoring.
A swapped order in either file would train on one one-hot and score on another with every other test green.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # scripts/ imports as a package
from scripts import add_tray_state as ats

_spec = importlib.util.spec_from_file_location("lerobot_policy_server_order", ROOT / "tools" / "lerobot_policy_server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


@pytest.mark.parametrize("tray", ats.TRAYS)
def test_server_one_hot_equals_the_training_one_hot(tray):
    sentence = f"Put the green cube in the {tray} tray."
    assert server.state_for([0.0] * 6, sentence, 9)[6:] == [float(x) for x in ats.one_hot(sentence)]


def test_both_files_know_the_same_trays_in_the_same_order_and_sentences():
    assert server.TRAY_SENTENCES == tuple(f"Put the green cube in the {tray} tray." for tray in ats.TRAYS)
    assert [ats.one_hot(s).argmax() for s in server.TRAY_SENTENCES] == [0, 1, 2]


def test_a_sentence_one_file_accepts_the_other_refuses_too():
    for sentence in ("Put the green cube in the top tray.", "", "put the green cube in the left tray."):
        with pytest.raises(ats.BadDataset):
            ats.one_hot(sentence)
        with pytest.raises(ValueError):
            server.state_for([0.0] * 6, sentence, 9)
