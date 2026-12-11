"""P5 risk spike (P5-01, I6): is the dynamically INT8-quantised velocity graph faster than FP32 on this CPU?

    env -u PYTHONPATH uv run python scripts/spike_int8_velocity.py [--velocity DIR/velocity.onnx] [--calls 2000]

Quantises velocity.onnx (from a trained flow-policy folder, or, without --velocity, an untrained ACT-size `FlowNet`
exported to a temporary directory) with `onnxruntime.quantization.quantize_dynamic` (INT8 weights), then times one call at
batch 1 on one intra-op thread, `--calls` calls after 100 warm-up calls each, FP32 and INT8 alternating in blocks of 100
so a change in machine load hits both. Prints p50 and p99 of each and the largest INT8 - FP32 output difference on the
timed inputs. PASS (exit 0) if INT8's p50 is below FP32's; FAIL (exit 1) if it is not, or if either graph cannot be built
or run (the answer is then "INT8 does not pay here"). Speed only: outcome parity is P5-11. Nothing is written outside a
temporary directory."""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

CHUNK, ACTION, OBS = 20, 4, 6


def _untrained_velocity(folder: Path) -> Path:
    import torch

    from rll.flow_design import Flow, FlowNet
    torch.manual_seed(0)
    net = FlowNet(np.zeros(OBS), np.ones(OBS), np.zeros(3), np.ones(3), CHUNK).eval()
    Flow.export_extra(net, folder)
    return folder / "velocity.onnx"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--velocity", default=None)
    ap.add_argument("--calls", type=int, default=2000)
    args = ap.parse_args(argv)
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            if args.velocity:
                fp32 = tmp / "velocity.onnx"
                shutil.copy(args.velocity, fp32)
            else:
                fp32 = _untrained_velocity(tmp)
            int8 = tmp / "velocity.int8.onnx"
            quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            sessions = {name: ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"])
                        for name, p in (("fp32", fp32), ("int8", int8))}
        except Exception as err:  # noqa: BLE001  any failure to build is the spike's answer
            print(f"FAIL: could not build or load the graphs ({type(err).__name__}: {err})")
            return 1
        rng = np.random.default_rng(0)
        inputs = [{"observation": rng.standard_normal((1, OBS)).astype(np.float32),
                   "noisy_actions": rng.standard_normal((1, CHUNK, ACTION)).astype(np.float32),
                   "time": rng.uniform(0, 1, 1).astype(np.float32)} for _ in range(100)]
        times = {"fp32": [], "int8": []}
        worst = 0.0
        for name, s in sessions.items():
            for feed in inputs:                                  # warm-up
                s.run(["velocity"], feed)
        for block in range(max(1, args.calls // 100)):
            for name, s in sessions.items():
                for feed in inputs:
                    t0 = time.perf_counter()
                    s.run(["velocity"], feed)
                    times[name].append(time.perf_counter() - t0)
            if block == 0:
                for feed in inputs:
                    a = sessions["fp32"].run(["velocity"], feed)[0]
                    b = sessions["int8"].run(["velocity"], feed)[0]
                    worst = max(worst, float(np.abs(a - b).max()))
        size = {n: p.stat().st_size for n, p in (("fp32", fp32), ("int8", int8))}
    stats = {n: (np.percentile(t, 50) * 1e3, np.percentile(t, 99) * 1e3) for n, t in times.items()}
    print(f"onnxruntime {ort.__version__}, one intra-op thread, batch 1, {len(times['fp32'])} timed calls each"
          f"{', untrained ACT-size FlowNet' if not args.velocity else ', ' + args.velocity}")
    for n in ("fp32", "int8"):
        print(f"{n}: p50 {stats[n][0]:.3f} ms, p99 {stats[n][1]:.3f} ms, file {size[n] / 1e6:.2f} MB")
    print(f"largest INT8 - FP32 velocity difference on 100 inputs: {worst:.3e}")
    faster = stats["int8"][0] < stats["fp32"][0]
    print(f"{'PASS' if faster else 'FAIL'}: INT8 p50 is {'below' if faster else 'not below'} FP32 p50 "
          f"({stats['int8'][0]:.3f} vs {stats['fp32'][0]:.3f} ms)")
    return 0 if faster else 1


if __name__ == "__main__":
    sys.exit(main())
