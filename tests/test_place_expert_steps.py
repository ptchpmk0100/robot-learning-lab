"""Check the CLI's step statistics with two controlled place episodes."""

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from rll import place, place_expert, seeds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class PlaceFixture:
    def reset(self, seed):
        self.steps = 0
        self.success_step = 2 if seed == seeds.SORT_TUNE_SEEDS[0] else 4

    def step(self, action):
        self.steps += 1

    def success(self):
        return self.steps == self.success_step


def test_cli_summarises_first_success_steps(monkeypatch, capsys):
    monkeypatch.setattr(place, "PlaceEnv", PlaceFixture)
    monkeypatch.setattr(place_expert, "PlaceExpert", Mock)
    monkeypatch.setattr(seeds, "PLACE_DEMO_SEEDS", seeds.SORT_TUNE_SEEDS[:2])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(ROOT / "scripts" / "place_expert_steps.py"), run_name="__main__")

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == "2 of 2 placed; steps min 2, median 3, max 4\n"
