"""scripts/smolvla_loss_check.py: bad inputs print one FAIL line and exit 1 before anything heavy is loaded.

The model part needs LeRobot (tools/lerobot_check), which the main environment never imports, so only the checks that run
first are tested here.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package
from scripts import smolvla_loss_check as slc


def _run(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["smolvla_loss_check.py", *argv])
    code = slc.main()
    return code, capsys.readouterr().out.strip().splitlines()


def test_missing_dataset_or_checkpoint_is_one_fail_line(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "there"
    folder.mkdir()
    for dataset, checkpoint in ((tmp_path / "none", folder), (folder, tmp_path / "none")):
        code, lines = _run(monkeypatch, capsys, str(dataset), str(checkpoint))
        assert code == 1 and len(lines) == 1 and lines[0].startswith("FAIL:")


@pytest.mark.parametrize("batches, batch_size", [(0, 4), (4, 0), (1, 1), (-3, 4)])
def test_too_few_frames_is_one_fail_line_not_a_traceback(tmp_path, monkeypatch, capsys, batches, batch_size):
    folder = tmp_path / "there"
    folder.mkdir()
    code, lines = _run(monkeypatch, capsys, str(folder), str(folder), "--batches", str(batches),
                       "--batch-size", str(batch_size), "--device", "cpu")
    assert code == 1 and len(lines) == 1 and lines[0].startswith("FAIL:") and "frames" in lines[0]


def test_unknown_device_is_refused_by_the_parser(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smolvla_loss_check.py", str(tmp_path), str(tmp_path), "--device", "tpu"])
    with pytest.raises(SystemExit) as stop:
        slc.main()
    assert stop.value.code == 2
