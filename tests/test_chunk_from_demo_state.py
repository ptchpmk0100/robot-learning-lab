import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/ imports as a package
from scripts import chunk_from_demo_state as chunk


def test_max_start_below_one_is_one_fail_line(tmp_path, capsys):
    assert chunk.main(["--checkpoint", str(tmp_path), "--demos", str(tmp_path), "--max-start", "0"]) == 1
    out = capsys.readouterr().out
    assert out.count("FAIL:") == 1 and "--max-start must be at least 1" in out


def test_device_must_be_cuda_or_cpu(tmp_path, capsys):
    try:
        chunk.main(["--checkpoint", str(tmp_path), "--demos", str(tmp_path), "--device", "tpu"])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("an unknown device was accepted")
