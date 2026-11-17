"""`python -m rll.policy_latency --policy DIR`: time of one ONNX call (a single observation to a chunk) of a policy
folder from `rll.train_design`, on the CPU provider, after a warm-up. Prints the median and 95th percentile in
milliseconds and writes a new folder under runs/."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rll.run_folder import new_run_folder

WARM_UP = 20


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rll.policy_latency", description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--calls", type=int, default=1000)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args(argv)
    from teleop_il.policy_v2 import OnnxPolicyV2
    policy = Path(args.policy)
    run = json.loads((policy / "run.json").read_text())
    net = OnnxPolicyV2(policy / "policy.onnx")
    x = np.array([[0.01, 0.15, 0.065, 0.09, 0.0, 0.73]], np.float32)
    for _ in range(WARM_UP):
        net.actions(x)
    times = []
    for _ in range(args.calls):
        t = time.perf_counter()
        net.actions(x)
        times.append((time.perf_counter() - t) * 1000)
    median, p95 = float(np.median(times)), float(np.percentile(times, 95))
    folder = new_run_folder(Path(args.runs_dir), "policy-latency")
    (folder / "result.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.policy_latency",
                     *(argv if argv is not None else sys.argv[1:])],
         "policy": args.policy, "design": run["design"], "parameters": run["parameters"], "calls": args.calls,
         "median_ms": median, "p95_ms": p95}, indent=2) + "\n")
    print(f"{run['design']} ({run['parameters']} parameters): median {median:.3f} ms, 95th percentile {p95:.3f} ms "
          f"over {args.calls} calls; written to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
