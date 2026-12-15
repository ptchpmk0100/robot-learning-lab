"""scripts/check_trainable_dtypes.py: a missing or malformed checkpoint prints ONE FAIL line and exits 1, never a traceback.
The dtype counts themselves need LeRobot (a separate environment) and are checked by the command in the script's docstring."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_trainable_dtypes.py"


def _run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, check=False)


def test_missing_checkpoint_is_one_fail_line(tmp_path):
    done = _run(str(tmp_path / "nope"))
    assert done.returncode == 1 and done.stderr.count("FAIL") == 1 and "Traceback" not in done.stderr


def test_malformed_config_is_one_fail_line(tmp_path):
    (tmp_path / "config.json").write_text("{")
    done = _run(str(tmp_path))
    assert done.returncode == 1 and done.stderr.count("FAIL") == 1 and "Traceback" not in done.stderr


def test_served_dtypes_missing_checkpoint_is_one_fail_line(tmp_path):
    served = SCRIPT.with_name("check_served_dtypes.py")
    done = subprocess.run([sys.executable, served, str(tmp_path / "nope")], capture_output=True, text=True, check=False)
    assert done.returncode == 1 and done.stderr.count("FAIL") == 1 and "Traceback" not in done.stderr
