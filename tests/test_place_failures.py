"""Check the place result reader against known start geometry."""

import json
import runpy
import sys
from pathlib import Path

import pytest

from rll import place
from rll.seeds import PLACE_DEMO_SEEDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "scripts" / "place_failures.py"


class PlaceFixture:
    def reset(self, seed):
        distant = seed != PLACE_DEMO_SEEDS[0]
        return {"target_xy": (0.12 if distant else 0.08, 0.0), "cube_pose": (0.0, 0.0, 0.02)}


def test_cli_reports_failed_seed_and_population_geometry(tmp_path, monkeypatch, capsys):
    first, second = PLACE_DEMO_SEEDS[:2]
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"seeds": [first, second], "policies": [{"path": "policy", "failed_seeds": [second]}]}))
    monkeypatch.setattr(place, "PlaceEnv", PlaceFixture)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(result)])

    runpy.run_path(str(SCRIPT), run_name="__main__")

    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        f"policy {second}:12.0",
        "median separation of all 2 seeds: 10.0 cm; minimum 8.0 cm; seeds under 10 cm: 1",
    ]
    assert captured.err == ""


@pytest.mark.parametrize("contents", [
    "{",
    '{"seeds": [-1, 0], "policies": []}',
    '{"seeds": [false, 0], "policies": []}',
    '{"seeds": [0, true], "policies": []}',
    '{"seeds": [0, 1.5], "policies": []}',
])
def test_malformed_result_exits_with_one_failure(tmp_path, monkeypatch, capsys, contents):
    result = tmp_path / "result.json"
    result.write_text(contents)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(result)])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith("FAIL:")
    assert len(captured.out.splitlines()) == 1
    assert "Traceback" not in captured.out
