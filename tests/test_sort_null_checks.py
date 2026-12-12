"""Check the exit status at and beyond the existing null thresholds."""

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from rll.seeds import SORT_DEMO_SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import sort_null_checks


class SortFixture:
    action_bounds = (np.zeros(1), np.ones(1))

    def reset(self, seed):
        self.seed = seed
        self.sorted = False
        return {"joint_pos": np.zeros(1)}

    def step(self, action):
        self.sorted = self.seed == SORT_DEMO_SEEDS[0] and action[0] > 0
        return {"joint_pos": action}

    def success(self):
        return self.sorted


def test_counts_only_success_from_environment_state(monkeypatch, capsys):
    monkeypatch.setattr(sort_null_checks, "SortEnv", SortFixture)
    monkeypatch.setattr(sort_null_checks, "EPISODE_STEPS", 2)
    monkeypatch.setattr(sort_null_checks, "null_counts", partial(sort_null_checks.null_counts, SORT_DEMO_SEEDS[:2]))

    assert sort_null_checks.main([]) == 0
    captured = capsys.readouterr()
    assert captured.out == "do-nothing 0/100, random 1/100\n"
    assert captured.err == ""


@pytest.mark.parametrize(("counts", "expected"), [((0, 2), 0), ((1, 0), 1), ((0, 3), 1)])
def test_cli_gates_hold_and_random_counts(monkeypatch, capsys, counts, expected):
    monkeypatch.setattr(sort_null_checks, "null_counts", lambda: counts)

    assert sort_null_checks.main([]) == expected
    captured = capsys.readouterr()
    assert captured.out == f"do-nothing {counts[0]}/100, random {counts[1]}/100\n"
    assert captured.err == ""
