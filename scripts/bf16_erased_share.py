"""Share of a SmolVLA checkpoint's bf16 expert weights whose update of a given size would be rounded away (CPU, reads only).

    env -u PYTHONPATH uv run python scripts/bf16_erased_share.py CHECKPOINT/pretrained_model [--update 1e-4] [--prefix lm_expert]

Rule (arXiv 2610.31859, abstract): AdamW writing straight into bf16 "silently rounds away any update smaller than 1/512 of a
weight". So a weight w loses an update u when |u| < |w| / 512, that is |w| > 512 |u|. With Adam the step is about the learning
rate early in training and smaller later, so --update 1e-4 (LeRobot's SmolVLA lr) is the LARGEST update: the share printed is a
lower bound for later steps. Descriptive, scores nothing; it does not show that a run failed because of it. One FAIL line, exit 1,
on a missing or malformed file.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np


def read_header(path: Path):
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
        return header, 8 + size


def bf16_to_float32(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--update", type=float, default=1e-4)
    parser.add_argument("--prefix", default="lm_expert")
    args = parser.parse_args(argv)
    try:
        path = args.checkpoint / "model.safetensors"
        header, base = read_header(path)
        total = erased = n_bf16 = n_other = 0
        with path.open("rb") as stream:
            for name, entry in header.items():
                if name == "__metadata__" or args.prefix not in name:
                    continue
                count = int(np.prod(entry["shape"]))
                if entry["dtype"] != "BF16":
                    n_other += count
                    continue
                start, end = entry["data_offsets"]
                stream.seek(base + start)
                weights = bf16_to_float32(stream.read(end - start))
                total += count
                erased += int(np.sum(np.abs(weights) > 512 * args.update))
                n_bf16 += count
    except (OSError, ValueError, KeyError, struct.error, TypeError) as error:
        print("FAIL: " + " ".join(str(error).splitlines()), file=sys.stderr)
        return 1
    if total == 0:
        print(f"FAIL: no bf16 tensor with '{args.prefix}' in its name in {path}", file=sys.stderr)
        return 1
    print(f"{args.prefix}: {n_bf16} bf16 weights, {n_other} in other dtypes; update {args.update:g} is rounded away "
          f"for {erased} weights = {100 * erased / total:.2f}% (those with |w| > {512 * args.update:g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
