"""Check the quantile diagnostic in its offline LeRobot environment."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "tools" / "lerobot_check"
pytestmark = pytest.mark.skipif(
    not (PROJECT / ".venv" / "bin" / "python").is_file(),
    reason="the offline LeRobot environment is unavailable",
)

SCRIPT_SETUP = """
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts import lerobot_quantile_difference as diagnostic

diagnostic.LENGTHS = (7,)
"""


def run_diagnostic(extra="", *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    env.pop("VIRTUAL_ENV", None)
    return subprocess.run(
        ["uv", "run", "--offline", "--no-sync", "--project", str(PROJECT), "python", "-c",
         SCRIPT_SETUP + extra + "\nraise SystemExit(diagnostic.main())\n", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )


def test_reports_quantile_error_for_one_short_episode():
    result = run_diagnostic()

    assert result.returncode == 0, result.stderr
    heading, row = result.stdout.splitlines()[-2:]
    assert heading.split() == ["frames", "min", "max", "mean", "std", "q01", "q50", "q99"]
    frames, *numbers = row.split()
    assert frames == "7"
    minimum, maximum, mean, std, q01, q50, q99 = map(float, numbers)
    assert minimum == maximum == 0
    assert max(mean, std) < 1e-6
    assert max(q01, q50, q99) > 1e-3


@pytest.mark.xfail(strict=True, reason="scripts/lerobot_quantile_difference.py:37 lets invalid Parquet raise ArrowInvalid")
def test_malformed_parquet_exits_with_one_failure(tmp_path):
    malformed = tmp_path / "bad.parquet"
    malformed.write_bytes(b"invalid parquet")
    result = run_diagnostic(
        """
from types import SimpleNamespace
import pyarrow.parquet as pq

diagnostic.pq = SimpleNamespace(read_table=lambda path: pq.read_table(sys.argv[1]))
""",
        str(malformed),
    )

    assert result.returncode == 1
    assert "Traceback" not in result.stdout + result.stderr, result.stderr
    assert len(result.stdout.splitlines()) == 1
    assert result.stdout.startswith("FAIL:")
