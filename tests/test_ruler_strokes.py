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


@pytest.mark.parametrize("field", ["key", "ee", "filtered", "target"])
def test_truncated_frame_array_reports_one_failure(tmp_path, capsys, field):
    session = tmp_path / "session.npz"
    arrays = {
        "key": np.array(["1", "", "", "", "", "2"]),
        "ee": np.zeros((6, 3)),
        "filtered": np.full((6, 2), 0.5),
        "target": np.tile([0.20, 0.0, 0.10], (6, 1)),
    }
    arrays[field] = arrays[field][:1]
    np.savez(session, **arrays)

    assert ruler_strokes.main(str(session)) == 1
    captured = capsys.readouterr()
    line, = captured.out.splitlines()
    assert line.startswith("FAIL:")
    assert captured.err == ""
