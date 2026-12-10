"""`python -m rll.train_design --design {mlp,act,flow} --data DIR --seed N`: trains one design on the training demos of DIR
(the 80 of the teleop_il split, seed 0) and writes policy.pt, policy.onnx (and a design's extra files, the flow design's velocity.onnx) and run.json to a NEW folder under runs/. Scoring
is the job of `rll.policy_scores`, the expert-clone gate that of `rll.design_gate`; this command trains only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from rll import designs
from rll.run_folder import new_run_folder


def training_arrays(data, limit=None):
    """Features and labels of the training demos of `data`, and how many demos that is."""
    from teleop_il import policy_v2 as pv
    from teleop_il.dataset import read_dataset, split
    ds = read_dataset(data)
    train_files, _ = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
    episodes = [by_file[f] for f in train_files][:limit]
    return (np.vstack([pv.episode_features(e) for e in episodes]),
            np.vstack([pv.episode_labels(e) for e in episodes]), len(episodes))


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rll.train_design", description=__doc__)
    parser.add_argument("--design", required=True, choices=designs.NAMES)
    parser.add_argument("--data", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--width", type=int, default=None, help="hidden width (MLP) or model width (ACT); default per design")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-episodes", type=int, default=None, help="use at most this many training demos")
    parser.add_argument("--runs-dir", default="runs")
    return parser


def threads() -> int:
    """Training threads: OMP_NUM_THREADS when it is a positive whole number (a shared machine asks for fewer), else 4."""
    value = os.environ.get("OMP_NUM_THREADS", "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else 4


def train_folder(args, argv=None):
    """Train as `args` say and write the folder; returns (folder, trained model, run dict)."""
    import torch
    torch.set_num_threads(threads())
    from teleop_il import policy_v2 as pv
    from teleop_il.dataset import MANIFEST

    x, y, n_demos = training_arrays(args.data, args.train_episodes)
    t0 = time.time()

    def progress(epoch, loss):
        if epoch % 10 == 0:
            print(f"epoch {epoch}/{args.epochs} loss {loss:.4f} {time.time() - t0:.0f} s", file=sys.stderr, flush=True)

    result = designs.train(args.design, x, y, epochs=args.epochs, seed=args.seed, hidden=args.width,
                           batch_size=args.batch_size, lr=args.lr, progress=progress)
    seconds = time.time() - t0
    folder = new_run_folder(Path(args.runs_dir), f"{args.design}-policy")
    torch.save(result.model.state_dict(), folder / "policy.pt")
    pv.export_onnx(result.model, folder / "policy.onnx")
    extra = designs.export_extra(args.design, result.model, folder)
    if extra is not None:
        extra["policy_onnx_sha256"] = hashlib.sha256((folder / "policy.onnx").read_bytes()).hexdigest()
    run = {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.train_design",
                       *(argv if argv is not None else sys.argv[1:])],
           "design": args.design, "data": str(args.data),
           "data_manifest_sha256": hashlib.sha256((Path(args.data) / MANIFEST).read_bytes()).hexdigest(),
           "train_episodes": n_demos, "rows": len(x), "seed": args.seed, "epochs": args.epochs,
           "batch_size": args.batch_size, "lr": args.lr, "width": args.width, "chunk": pv.CHUNK,
           "m": pv.ENSEMBLE_M, "execute": "ensemble",
           "parameters": int(sum(p.numel() for p in result.model.parameters())),
           "threads": torch.get_num_threads(), "seconds": seconds, "losses": result.losses}
    if extra is not None:
        run[args.design] = extra
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return folder, result.model, run


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    folder, _, run = train_folder(args, argv)
    print(f"trained {args.design} seed {args.seed} on {run['rows']} rows ({run['parameters']} parameters) in {run['seconds']:.0f} s; "
          f"written to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
