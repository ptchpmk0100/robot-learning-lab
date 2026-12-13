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
    out = capsys.readouterr().out
    assert "identical bytes" in out and "0.000e+00" in out
    assert probe.main(["--compare", str(a), str(c)]) == 0
    out = capsys.readouterr().out
    assert "different bytes" in out and "0.000e+00" not in out and "e-07" in out


def test_bad_inputs_print_one_fail_line(tmp_path, capsys):
    assert probe.main(["--compare", str(tmp_path / "missing.npy"), str(tmp_path / "missing2.npy")]) == 1
    assert probe.main(["--checkpoint", str(tmp_path), "--out", str(tmp_path / "o.npy")]) == 1
    assert probe.main([]) == 1
    out = capsys.readouterr().out
    assert out.count("FAIL:") == 3


def test_malformed_files_print_one_fail_line(tmp_path, capsys):
    good = tmp_path / "good.npy"
    np.save(good, np.ones((2, 2), np.float32))
    empty_file = tmp_path / "empty.npy"
    empty_file.write_bytes(b"")
    zero_size = tmp_path / "zero.npy"
    np.save(zero_size, np.zeros((0,), np.float32))
    text = tmp_path / "text.npy"
    np.save(text, np.array(["a", "b"]))
    archive = tmp_path / "archive.npz"
    np.savez(archive, x=np.ones(2))
    other_shape = tmp_path / "shape.npy"
    np.save(other_shape, np.ones((3,), np.float32))
    truncated = tmp_path / "truncated.npz"
    truncated.write_bytes(archive.read_bytes()[:30])
    def npy(header: bytes) -> bytes:
        header = header + b" " * (-(10 + len(header) + 1) % 64) + b"\n"
        return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header

    unfinished = tmp_path / "unfinished.npy"
    unfinished.write_bytes(npy(b"{'descr': '<f8', 'fortran_order': False, 'shape': (2,"))
    empty_descr = tmp_path / "empty_descr.npy"
    empty_descr.write_bytes(npy(b"{'descr': (), 'fortran_order': False, 'shape': (2,), }"))
    huge = tmp_path / "huge.npy"
    huge.write_bytes(b"\x93NUMPY\x01\x00" + (65000).to_bytes(2, "little") + b" " * 65000 + b"\n")
    for bad in (empty_file, zero_size, text, archive, other_shape, truncated, unfinished, empty_descr, huge):
        assert probe.main(["--compare", str(good), str(bad)]) == 1, bad
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 9 and all(line.startswith("FAIL:") for line in out)
