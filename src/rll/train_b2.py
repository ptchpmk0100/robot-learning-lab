"""`python -m rll.train_b2 --seed N --old-copies DIR --condition-copies DIR --recovery-copies DIR`: trains one state
policy on the 80 training demos, the old transformed copies, the condition copies and the recovery copies (rows inside
a disturbance left out), and writes policy.pt, policy.onnx and run.json to a NEW folder under runs/. Scoring is the
job of `rll.policy_scores`; this command trains only."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rll.copies import label_rows
from rll.run_folder import new_run_folder


EXECUTE = "ensemble"     # how rll.policy_scores plays the chunks. A scoring choice, not a property of the weights.


@dataclass
class TrainingSet:
    x: np.ndarray
    y: np.ndarray
    report: dict


def _copies_of_training_demos(folder, data, train_files: set[str], limit):
    """(episode, disturbance) of the copies in `folder` whose source demo is a training demo; ValueError if `folder`
    was made from other demos than `data`."""
    from teleop_il.dataset import MANIFEST, read_dataset
    ds = read_dataset(folder)
    made_from = ds.manifest["transform"]["source"]["manifest_sha256"]
    if made_from != hashlib.sha256((Path(data) / MANIFEST).read_bytes()).hexdigest():
        raise ValueError(f"{folder} was not made from {data}")
    copies = ds.manifest["transform"]["copies"]
    by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
    files = sorted(f for f, c in copies.items() if c["source_file"] in train_files)[:limit]
    return files, [(by_file[f], copies[f].get("disturbance")) for f in files]


def build_training_set(data, old_copies, condition_copies, recovery_copies, *, limit=None) -> TrainingSet:
    """Features and labels of every usable row. `limit` caps the copies taken from each copy folder (tests only)."""
    from teleop_il import policy_v2 as pv
    from teleop_il.dataset import read_dataset, split
    ds = read_dataset(data)
    train_files, _ = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
    parts = [("demos", [(by_file[f], None) for f in train_files])]
    report = {"train_demos": len(train_files)}
    for key, folder in (("old", old_copies), ("condition", condition_copies), ("recovery", recovery_copies)):
        files, episodes = _copies_of_training_demos(folder, data, set(train_files), limit)
        report[f"{key}_files"] = files
        parts.append((key, episodes))
    xs, ys, masked = [], [], 0
    for _, episodes in parts:
        for e, disturbance in episodes:
            rows = label_rows(e.steps, disturbance)
            masked += e.steps - len(rows)
            xs.append(pv.episode_features(e)[rows])
            ys.append(pv.episode_labels(e)[rows])
    x, y = np.vstack(xs), np.vstack(ys)
    report.update({"rows": int(len(x)), "masked_rows": int(masked)})
    return TrainingSet(x, y, report)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.train_b2", description=__doc__)
    parser.add_argument("--data", default="vendor/teleop-il/datasets/human_demos_100")
    parser.add_argument("--old-copies", required=True)
    parser.add_argument("--condition-copies", required=True)
    parser.add_argument("--recovery-copies", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--limit", type=int, default=None, help="cap on copies per folder (tests only)")
    args = parser.parse_args(argv)

    import torch
    torch.set_num_threads(4)
    from teleop_il import policy_v2 as pv

    ts = build_training_set(args.data, args.old_copies, args.condition_copies, args.recovery_copies, limit=args.limit)
    t0 = time.time()
    result = pv.train(None, epochs=args.epochs, seed=args.seed, x=ts.x, y=ts.y)
    seconds = time.time() - t0
    folder = new_run_folder(Path(args.runs_dir), "b2-policy")
    torch.save(result.model.state_dict(), folder / "policy.pt")
    pv.export_onnx(result.model, folder / "policy.onnx")
    run = {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.train_b2",
                       *(argv if argv is not None else sys.argv[1:])],
           "data": str(args.data), "old_copies": args.old_copies, "condition_copies": args.condition_copies,
           "recovery_copies": args.recovery_copies, "seed": args.seed, "epochs": args.epochs, "chunk": pv.CHUNK,
           "hidden": result.model.net[0].out_features, "m": pv.ENSEMBLE_M, "execute": EXECUTE, "seconds": seconds, "losses": result.losses,
           "training_set": {k: (len(v) if isinstance(v, list) else v) for k, v in ts.report.items()}}
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"trained seed {args.seed} on {ts.report['rows']} rows ({ts.report['masked_rows']} left out inside a "
          f"disturbance) in {seconds:.0f} s; written to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
