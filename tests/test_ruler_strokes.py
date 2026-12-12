"""Check displacement and workspace clipping from a two-press session."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import ruler_strokes


def test_reports_settled_pose_displacement_and_clipped_target(tmp_path, capsys):
    session = tmp_path / "session.npz"
    ee = np.zeros((6, 3))
    ee[1:, 1] = 0.12
    filtered = np.tile([0.75, 0.5], (6, 1))
    filtered[0, 0] = 0.25
    filtered[2] = np.nan
    target = np.tile([0.20, 0.0, 0.10], (6, 1))
    target[3, 1] = 0.17
    np.savez(session, key=["1", "", "", "", "", "2"], ee=ee, filtered=filtered, target=target)

    assert ruler_strokes.main(str(session)) is None
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "left_right presses: 12",
        "      0->    5  arm  12.0 cm  hand 0.50 of image width  clipped=True",
        "up_down presses: ",
    ]
    assert captured.err == ""


@pytest.mark.xfail(strict=True, reason="scripts/ruler_strokes.py:26 lets a missing log raise FileNotFoundError")
def test_missing_session_exits_with_one_failure(tmp_path):
    result = subprocess.run(
        [sys.executable, str(Path(ruler_strokes.__file__)), str(tmp_path / "missing.npz")],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 1
    assert result.stderr == ""
    assert result.stdout.startswith("FAIL:")
    assert len(result.stdout.splitlines()) == 1
    assert "Traceback" not in result.stdout
