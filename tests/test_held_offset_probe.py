"""Check the held offset computed from a known occlusion window."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import held_offset_probe


def test_reports_only_occluded_offsets_in_millimetres(monkeypatch, capsys):
    env = object()
    ee = np.full((3, 3), 0.25)
    truth = ee + [[0.10, 0.10, 0.10], [0.001, -0.003, -0.010], [0.003, -0.001, -0.006]]
    scenario = SimpleNamespace(ee=ee, truth=truth, occlusion=slice(1, 3))
    lift_scenario = Mock(return_value=scenario)
    monkeypatch.setattr(held_offset_probe, "Env", lambda: env)
    monkeypatch.setattr(held_offset_probe.ct, "lift_scenario", lift_scenario)

    assert held_offset_probe.main() == 0
    assert [call.args for call in lift_scenario.call_args_list] == [(seed, env) for seed in range(10)]
    assert capsys.readouterr().out.splitlines() == [
        "x: mean +2.0 mm, range +1.0 to +3.0 mm (HELD_OFFSET +0.0 mm)",
        "y: mean -2.0 mm, range -3.0 to -1.0 mm (HELD_OFFSET +0.0 mm)",
        "z: mean -8.0 mm, range -10.0 to -6.0 mm (HELD_OFFSET -10.0 mm)",
    ]
