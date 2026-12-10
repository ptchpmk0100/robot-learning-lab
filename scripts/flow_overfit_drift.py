"""P5 risk 3, before any gate cycle: does the flow design fit 3 demos, does its closed channel come out right, and does
the unrolled 10-step graph drift from PyTorch by more than 1e-4 under ONNX Runtime?

    env -u PYTHONPATH uv run python scripts/flow_overfit_drift.py [--epochs 40]

Prints (a) the mean move error over the mean predictor's error on the 3 training demos (the ACT overfit test asks < 0.75),
(b) the closed-flag accuracy of the logit's sign, (c) the largest ONNX-PyTorch difference of policy.onnx and of the host
sampler over velocity.onnx, both on all rows of the 3 demos. PASS (exit 0) only if (a) < 0.75 and (c) <= 1e-4 for both;
otherwise FAIL, exit 1. Folders go to a temporary directory; nothing under runs/ is written."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

DEMOS = "vendor/teleop-il/datasets/human_demos_100"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args(argv)
    import torch
    from teleop_il import policy_v2 as pv
    from teleop_il.dataset import read_dataset, split

    from rll import designs, flow_design, flow_sampler
    ds = read_dataset(DEMOS)
    train_files, _ = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
    episodes = [by_file[f] for f in train_files[:3]]
    x = np.vstack([pv.episode_features(e) for e in episodes])
    y = np.vstack([pv.episode_labels(e) for e in episodes])
    model = designs.train("flow", x, y, epochs=args.epochs, seed=0, batch_size=32).model
    pred = pv.torch_actions(model, x)
    moves = y[..., :3]
    ratio = np.abs(pred[..., :3] - moves).mean() / np.abs(moves - moves.reshape(-1, 3).mean(0)).mean()
    closed_acc = float(((pred[..., 3] > 0) == (y[..., 3] > 0.5)).mean())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        pv.export_onnx(model, folder / "policy.onnx")
        info = flow_design.Flow.export_extra(model, folder)
        policy_diff = float(np.abs(pv.OnnxPolicyV2(folder / "policy.onnx").actions(x) - pred).max())
        noise = np.broadcast_to(np.load(folder / "noise.npy"), (len(x), *model.noise.shape[1:]))
        host = flow_sampler.to_actions(flow_sampler.sample(flow_sampler.OnnxVelocity(folder / "velocity.onnx"), x, noise,
                                                           info["steps"]), info["y_mean"], info["y_std"], info["closed_scale"])
        host_diff = float(np.abs(host - pred).max())
    print(f"rows {len(x)}, epochs {args.epochs}, steps {flow_design.STEPS}, torch {torch.__version__}")
    print(f"(a) move error / mean-predictor error: {ratio:.3f} (limit 0.75)")
    print(f"(b) closed-flag accuracy: {closed_acc:.4f}")
    print(f"(c) ONNX max difference: policy.onnx {policy_diff:.2e}, host sampler over velocity.onnx {host_diff:.2e} (limit 1e-4)")
    passed = ratio < 0.75 and policy_diff <= 1e-4 and host_diff <= 1e-4
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
