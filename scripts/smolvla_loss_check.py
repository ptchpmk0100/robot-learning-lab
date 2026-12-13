"""Is a SmolVLA LoRA checkpoint loaded correctly? Its training loss on training frames, with and without the adapter.

The frame check (tools/frame_check.py) loads a model the way simulator scoring does, so a broken load and a badly trained
model look the same there. This computes the training loss of the loaded model on training frames: with a correct load it
should be near the loss at the end of the training log, and clearly below the loss with the adapter switched off.

  env -u PYTHONPATH uv run --project tools/lerobot_check python scripts/smolvla_loss_check.py \
      runs/20261209T191224Z-lerobot-merge/dataset \
      runs/20261209T211717Z-s1-a6-lora_100/lora_100-train/checkpoints/002000/pretrained_model
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--batches", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not args.dataset.is_dir() or not args.checkpoint.is_dir():
        print("FAIL: the dataset or the checkpoint folder does not exist")
        return 1
    if args.batches < 1 or args.batch_size < 1 or args.batches * args.batch_size < 2:
        print(f"FAIL: --batches {args.batches} x --batch-size {args.batch_size} gives fewer than 2 frames; the frames are spread over the dataset")
        return 1

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    server = _load("loss_check_server", ROOT / "tools" / "lerobot_policy_server.py")
    torch, policy, pre, _post, _camera, _state = server.load(str(args.checkpoint), None, args.device)
    chunk = json.loads((args.checkpoint / "config.json").read_text())["chunk_size"]
    dataset = LeRobotDataset(repo_id="local/loss-check", root=args.dataset.resolve(),
                             delta_timestamps={"action": [i / 20 for i in range(chunk)]})
    wanted = args.batches * args.batch_size
    indices = [round(i * (len(dataset) - 1) / (wanted - 1)) for i in range(wanted)]     # spread over both tasks

    def mean_loss() -> float:
        torch.manual_seed(0)    # the same noise and flow times with and without the adapter
        losses = []
        for start in range(0, wanted, args.batch_size):
            items = [dataset[i] for i in indices[start:start + args.batch_size]]
            batch = {key: torch.stack([item[key] for item in items])
                     for key in ("observation.images.policy", "observation.state", "action", "action_is_pad")}
            batch["task"] = [item["task"] for item in items]
            processed = pre(batch)
            processed["action_is_pad"] = batch["action_is_pad"].to(args.device)
            with torch.no_grad():
                losses.append(float(policy.forward(processed)[0]))
        return sum(losses) / len(losses)

    with_adapter = mean_loss()
    with policy.disable_adapter():
        without_adapter = mean_loss()
    print(f"frames {wanted}: loss with adapter {with_adapter:.3f}, adapter switched off {without_adapter:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
