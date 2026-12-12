"""N1 diagnostic: how far LeRobot 0.7.0's own episode stats are from numpy's, and why the exporter writes exact quantiles.

    env -u PYTHONPATH uv run --project tools/lerobot_check python scripts/lerobot_quantile_difference.py

Runs in the LeRobot environment (it needs LeRobot's writer). For one episode of random data at each length it lets LeRobot write
a dataset, reads LeRobot's per-episode stats back, and prints the largest absolute difference from numpy on the same stored
float32 values: min, max, mean and population std (they agree to float rounding), and the quantiles q01, q50, q99, which LeRobot
estimates from a 5000-bin histogram (they do not, for short episodes). Writes only into a temporary folder. Exit 0 if it ran.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets import LeRobotDataset
from pyarrow import ArrowInvalid

LENGTHS = (7, 100, 300)
QUANTILES = {"q01": 0.01, "q50": 0.50, "q99": 0.99}


def one(length: int) -> dict[str, float]:
    rng = np.random.default_rng(0)
    features = {"observation.state": {"dtype": "float32", "shape": (6,), "names": None}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "ds"
        ds = LeRobotDataset.create("local/diag", fps=20, features=features, root=root, use_videos=False)
        for _ in range(length):
            ds.add_frame({"observation.state": rng.normal(size=6).astype("float32"), "task": "t"})
        ds.save_episode()
        ds.finalize()
        data = np.array(pq.read_table(root / "data/chunk-000/file-000.parquet").column("observation.state").to_pylist(),
                        dtype=np.float32).astype(np.float64)
        row = pq.read_table(next((root / "meta/episodes").rglob("*.parquet"))).to_pylist()[0]
    out = {}
    for key, want in {"min": data.min(0), "max": data.max(0), "mean": data.mean(0), "std": data.std(0),
                      **{k: np.quantile(data, q, axis=0) for k, q in QUANTILES.items()}}.items():
        out[key] = float(np.abs(np.asarray(row[f"stats/observation.state/{key}"]) - want).max())
    return out


def main() -> int:
    try:
        differences = [(length, one(length)) for length in LENGTHS]
    except (ArrowInvalid, OSError, ValueError, KeyError, IndexError, TypeError, StopIteration) as error:
        print(f"FAIL: cannot read episode statistics: {error!r}")
        return 1
    print("largest absolute difference, LeRobot's stored stat minus numpy's, over the six state columns")
    print(f"{'frames':>7} " + " ".join(f"{k:>9}" for k in ("min", "max", "mean", "std", *QUANTILES)))
    for length, d in differences:
        print(f"{length:>7} " + " ".join(f"{d[k]:9.2e}" for k in ("min", "max", "mean", "std", *QUANTILES)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
