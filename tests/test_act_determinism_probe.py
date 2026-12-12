import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package
from scripts import act_determinism_probe as probe


def test_compare_reports_identical_and_different_bytes(tmp_path, capsys):
    a, b, c = tmp_path / "a.npy", tmp_path / "b.npy", tmp_path / "c.npy"
    np.save(a, np.ones((1, 4, 6), np.float32))
    np.save(b, np.ones((1, 4, 6), np.float32))
    np.save(c, np.ones((1, 4, 6), np.float32) + np.float32(1e-7))
    assert probe.main(["--compare", str(a), str(b)]) == 0
    assert "identical bytes" in capsys.readouterr().out
    assert probe.main(["--compare", str(a), str(c)]) == 0
    assert "different bytes" in capsys.readouterr().out


def test_bad_inputs_print_one_fail_line(tmp_path, capsys):
    assert probe.main(["--compare", str(tmp_path / "missing.npy"), str(tmp_path / "missing2.npy")]) == 1
    assert probe.main(["--checkpoint", str(tmp_path), "--out", str(tmp_path / "o.npy")]) == 1
    assert probe.main([]) == 1
    out = capsys.readouterr().out
    assert out.count("FAIL:") == 3
