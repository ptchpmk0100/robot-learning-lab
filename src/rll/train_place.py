"""`python -m rll.train_place --data DIR --seed N`: trains the MLP place policy (9 observation values, chunk of 20) on the
training demos of DIR (the place_demos dataset; 80/20 split by seed as in C1) and writes policy.pt and run.json to a NEW
folder under runs/. Scoring is `rll.place_scores`; this command trains only."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from rll import designs
from rll.place_policy import OBS_SIZE, episode_features, episode_labels
from rll.run_folder import new_run_folder


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rll.train_place", description=__doc__)
    p.add_argument("--data", required=True, help="a place_demos dataset folder")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--chunk", type=int, default=20)
    p.add_argument("--width", type=int, default=None, help="hidden width (default 256)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--runs-dir", default="runs")
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    import torch
    from teleop_il import policy_v2 as pv
    from teleop_il.dataset import MANIFEST, DatasetError, read_dataset, split
    torch.set_num_threads(4)
    try:
        ds = read_dataset(args.data)
    except DatasetError as err:
        parser().error(f"{args.data} is not a dataset: {err}")
    if not ds.episodes or "target" not in ds.episodes[0].initial_state:
        parser().error(f"{args.data} holds no place demonstrations (no target in the start state)")
    train_files, val_files = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
    episodes = [by_file[f] for f in train_files if by_file[f].success]
    x = np.vstack([episode_features(e) for e in episodes])
    y = np.vstack([episode_labels(e, args.chunk) for e in episodes])
    t0 = time.time()

    def progress(epoch, loss):
        if epoch % 10 == 0:
            print(f"epoch {epoch}/{args.epochs} loss {loss:.4f} {time.time() - t0:.0f} s", file=sys.stderr, flush=True)

    result = designs.train("mlp", x, y, epochs=args.epochs, seed=args.seed, chunk=args.chunk, hidden=args.width,
                           batch_size=args.batch_size, lr=args.lr, progress=progress)
    seconds = time.time() - t0
    folder = new_run_folder(Path(args.runs_dir), "place-policy")
    torch.save(result.model.state_dict(), folder / "policy.pt")
    run = {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.train_place",
                       *(argv if argv is not None else sys.argv[1:])],
           "design": "mlp", "data": str(args.data),
           "data_manifest_sha256": hashlib.sha256((Path(args.data) / MANIFEST).read_bytes()).hexdigest(),
           "train_episodes": len(episodes), "validation_episodes": len(val_files), "rows": len(x),
           "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "width": args.width,
           "chunk": args.chunk, "obs_size": OBS_SIZE, "m": pv.ENSEMBLE_M, "execute": "ensemble",
           "parameters": int(sum(p.numel() for p in result.model.parameters())), "seconds": seconds,
           "losses": result.losses}
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"trained mlp seed {args.seed} on {run['rows']} rows ({run['parameters']} parameters) in {seconds:.0f} s; "
          f"written to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
