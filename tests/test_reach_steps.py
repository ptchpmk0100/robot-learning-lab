"""Check the reach diagnostic's CLI with a short, controlled episode."""

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from rll import reach, reach_expert, reach_policy, seeds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "scripts" / "reach_steps.py"


class ReachFixture:
    target = np.array([0.25, 0.0, 0.0])

    def reset(self, seed):
        assert seed == seeds.SORT_TUNE_SEEDS[0]
        self.steps = 0

    def step(self, action):
        self.steps += 1

    def success(self):
        return self.steps == 2

    def ee_position(self):
        return np.array([0.245, 0.0, 0.0])


def test_cli_reports_first_success_step_and_distance(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    monkeypatch.setattr(reach, "ReachEnv", ReachFixture)
    monkeypatch.setattr(reach_expert, "ReachExpert", Mock)
    monkeypatch.setattr(seeds, "DEV_V2", seeds.SORT_TUNE_SEEDS[:1])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == "expert: 1 of 1 reached; step min 2, median 2, max 2; largest distance at success 0.50 cm\n"


@pytest.mark.xfail(
    strict=True, raises=FileNotFoundError, reason="scripts/reach_steps.py:33 does not handle a missing policy.pt"
)
def test_missing_policy_exits_with_one_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path / "missing")])
    monkeypatch.setattr(reach, "ReachEnv", ReachFixture)
    monkeypatch.setattr(reach_expert, "ReachExpert", Mock)
    monkeypatch.setattr(reach_policy, "ActorCritic", Mock(return_value=Mock()))

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith("FAIL:")
    assert len(captured.out.splitlines()) == 1
    assert "Traceback" not in captured.out
