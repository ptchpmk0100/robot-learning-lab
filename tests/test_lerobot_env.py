"""N1, T1: the separate environment that checks the LeRobot export (tools/lerobot_check) is the one the plan relies on.

LeRobot 0.7.0 needs numpy<2.3 and this project uses numpy 2.5, so the round-trip check runs in its own uv project. These tests
pin the three facts the exporter was written against: the dataset format version LeRobot reads, a numpy below 2.3, and
LeRobot's own writer producing the files the exporter copies. They run the other environment in a subprocess, so they need
`env -u PYTHONPATH uv sync --project tools/lerobot_check` to have been run once; without it they skip and say so.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools" / "lerobot_check"

pytestmark = pytest.mark.slow


def _in_check_env(code: str) -> subprocess.CompletedProcess:
    if not (TOOLS / ".venv").exists():
        pytest.skip("tools/lerobot_check is not synced: run `env -u PYTHONPATH uv sync --project tools/lerobot_check`")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(["uv", "run", "--project", str(TOOLS), "python", "-I", "-c", code],
                          check=False, capture_output=True, text=True, env=env, timeout=300)


def test_check_env_has_lerobot_0_7_0_on_dataset_v3_and_old_numpy():
    code = ("import json, numpy, importlib.metadata as m\n"
            "from lerobot.datasets import CODEBASE_VERSION\n"
            "print(json.dumps({'lerobot': m.version('lerobot'), 'codebase': CODEBASE_VERSION, 'numpy': numpy.__version__}))")
    run = _in_check_env(code)
    assert run.returncode == 0, run.stderr[-2000:]
    got = json.loads(run.stdout.strip().splitlines()[-1])
    assert got["lerobot"] == "0.7.0"
    assert got["codebase"] == "v3.0"
    assert tuple(int(x) for x in got["numpy"].split(".")[:2]) < (2, 3)


def test_check_env_uses_the_cuda_torch_its_project_pins():
    """CUDA torch since 70244e9: scoring SmolVLA on this CPU would take about 4 hours per cell."""
    run = _in_check_env("import torch; print(torch.__version__)")
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().endswith("+cu126")


def test_lerobot_writer_layout_is_the_one_the_exporter_copies(tmp_path):
    """LeRobot's own writer makes a tiny dataset; the files and columns the exporter must reproduce are exactly these."""
    code = f"""
import json, numpy as np, pyarrow.parquet as pq
from pathlib import Path
from lerobot.datasets import LeRobotDataset
root = Path({str(tmp_path / 'ref')!r})
feats = {{"observation.state": {{"dtype": "float32", "shape": (6,), "names": None}},
         "action": {{"dtype": "float32", "shape": (6,), "names": None}}}}
ds = LeRobotDataset.create("local/ref", fps=20, features=feats, root=root, use_videos=False)
for _ in range(3):
    ds.add_frame({{"observation.state": np.zeros(6, "float32"), "action": np.zeros(6, "float32"), "task": "t"}})
ds.save_episode(); ds.finalize()
files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
cols = pq.read_table(root / "data/chunk-000/file-000.parquet").column_names
print(json.dumps({{"files": files, "cols": cols}}))
"""
    run = _in_check_env(code)
    assert run.returncode == 0, run.stderr[-2000:]
    got = json.loads(run.stdout.strip().splitlines()[-1])
    assert got["files"] == ["data/chunk-000/file-000.parquet", "meta/episodes/chunk-000/file-000.parquet",
                            "meta/info.json", "meta/stats.json", "meta/tasks.parquet"]
    assert got["cols"] == ["observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"]
