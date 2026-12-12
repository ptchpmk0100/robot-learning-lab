import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "early_trace_expert_z.py"


def run(folder, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--demos", str(folder), *extra],
                          capture_output=True, text=True, timeout=120, check=False)


def one_line_fail(result):
    assert result.returncode == 1, result.stderr
    assert len(result.stdout.splitlines()) == 1 and result.stdout.startswith("FAIL:")
    assert "Traceback" not in result.stdout + result.stderr


def test_missing_folder_fails_in_one_line(tmp_path):
    one_line_fail(run(tmp_path / "missing"))


def test_a_demo_file_that_is_not_an_archive_fails_in_one_line(tmp_path):
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "e.npz").write_bytes(b"not a zip file at all")
    entry = {"file": "e.npz", "seed": 9400, "sentence": "Put the green cube in the left tray."}
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [entry]}))
    one_line_fail(run(tmp_path, "--episodes", "0"))


def test_a_seed_of_10000_or_more_is_refused(tmp_path):
    entry = {"file": "e.npz", "seed": 10000, "sentence": "Put the green cube in the left tray."}
    (tmp_path / "tasks.json").write_text(json.dumps({"episodes": [entry]}))
    one_line_fail(run(tmp_path, "--episodes", "0"))
