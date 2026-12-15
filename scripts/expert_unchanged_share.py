"""Share of a SmolVLA checkpoint's bf16 expert weights that training left bit-identical to the base model. CPU, reads only.

    env -u PYTHONPATH uv run python scripts/expert_unchanged_share.py BASE_DIR CHECKPOINT_DIR [--prefix lm_expert] [--max-percent 5]
        [--round-checkpoint-to-bf16]

Each directory holds a `model.safetensors` (a Hugging Face snapshot of lerobot/smolvla_base, and a checkpoint's `pretrained_model`).
Every tensor whose name has the prefix must exist in both, with the same shape and dtype; the bf16 ones are compared bit for bit. A
checkpoint that stores the expert in fp32 (the fp32-expert run) is compared with the bf16 base by exact value; with
`--round-checkpoint-to-bf16` it is rounded to bf16 first, which shows how much of the fp32 run's gain a bf16 deployment would lose.
Why: AdamW writing straight into bf16 rounds away updates smaller than about 1/256 of a weight (arXiv 2610.31859), so a weight can
stay exactly as it was. Measured on 2026-12-15 (docs/research/grand-plan notes): 44.29% unchanged after the 1000-step decaying-lr
memorize run, 15.13% after the 3000-step constant-lr run. This is the mechanism check of the fp32-expert test (R0): the fp32 run's
unchanged share must be far below the bf16 control's, and `--max-percent LIMIT` makes it a check that fails loudly: the numbers print,
then one FAIL line and exit 1 when the share is above LIMIT (0 to 100). Without the flag it only describes. It does not say that a run
failed or worked because of it. One FAIL line and exit 1 for a missing, truncated or malformed file, a tensor missing or different
between the two, or no bf16 tensor with the prefix.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

ITEM = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


class Bad(Exception):
    pass


def read_tensors(folder: Path, prefix: str) -> dict[str, tuple[str, tuple[int, ...], bytes | None]]:
    """name -> (dtype, shape, raw bytes for BF16 tensors else None), for the tensors whose name contains `prefix`."""
    path = folder / "model.safetensors"
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            head = stream.read(8)
            if len(head) < 8:
                raise Bad(f"{path}: too short to be a safetensors file")
            (length,) = struct.unpack("<Q", head)
            if length > size - 8:
                raise Bad(f"{path}: the header claims {length} bytes in a file of {size}")
            header = json.loads(stream.read(length))
            if not isinstance(header, dict):
                raise Bad(f"{path}: the header is not a table")
            base = 8 + length
            out = {}
            for name, entry in header.items():
                if name == "__metadata__" or prefix not in name:
                    continue
                if not isinstance(entry, dict):
                    raise Bad(f"{path}: tensor {name} has no description")
                dtype, shape, offsets = entry.get("dtype"), entry.get("shape"), entry.get("data_offsets")
                if (not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(offsets, list)
                        or len(offsets) != 2 or not all(type(v) is int and v >= 0 for v in (*shape, *offsets))):
                    raise Bad(f"{path}: tensor {name} has a malformed dtype, shape or data_offsets")
                start, end = offsets
                count = math.prod(shape)
                if dtype not in ITEM or end < start or base + end > size or end - start != count * ITEM[dtype]:
                    raise Bad(f"{path}: tensor {name} does not fit the file ({dtype}, shape {shape}, bytes {start}-{end})")
                raw = None
                if dtype in ("BF16", "F32"):
                    stream.seek(base + start)
                    raw = stream.read(end - start)
                out[name] = (dtype, tuple(shape), raw)
            return out
    except (OSError, ValueError, struct.error) as err:
        raise Bad(f"{path}: cannot read it ({type(err).__name__}: {err})") from None


def compare(before: dict, after: dict, prefix: str, round_to_bf16: bool = False) -> tuple[int, int, int, bool]:
    """(bf16 weights compared, bit-identical, weights in other dtypes, whether an fp32 checkpoint was compared).

    A bf16 base tensor is compared with the checkpoint's tensor of the same dtype bit for bit, or with an F32 one by exact value (an
    fp32-expert run saves its expert in fp32; a weight is unchanged only if it equals the base's bf16 value exactly). With
    `round_to_bf16` the F32 tensors are first rounded to the nearest bf16 (ties to even), which is what a bf16 deployment keeps."""
    if set(before) != set(after):
        odd = min(set(before) ^ set(after))
        raise Bad(f"the base and the checkpoint do not hold the same '{prefix}' tensors (first difference: {odd})")
    total = same = other = 0
    widened = False
    for name, (dtype, shape, raw) in before.items():
        dtype2, shape2, raw2 = after[name]
        if shape != shape2 or (dtype, dtype2) not in (("BF16", "BF16"), ("BF16", "F32"), ("F32", "F32"), *(
                (d, d) for d in ITEM if d not in ("BF16", "F32"))):
            raise Bad(f"tensor {name} differs in dtype or shape between the base and the checkpoint")
        if dtype != "BF16":
            other += math.prod(shape)
            continue
        if dtype2 == "F32":
            b = np.frombuffer(raw2, dtype=np.uint32)
            widened = True
            if round_to_bf16:
                a = np.frombuffer(raw, dtype=np.uint16)
                rounded = ((b + ((b >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)
                b = np.where(np.isnan(b.view(np.float32)), np.uint16(0x7FC0), rounded)
            else:
                a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        else:
            a, b = np.frombuffer(raw, dtype=np.uint16), np.frombuffer(raw2, dtype=np.uint16)
        total += a.size
        same += int(np.sum(a == b))
    if total == 0:
        raise Bad(f"no bf16 tensor with '{prefix}' in its name")
    if round_to_bf16 and not widened:
        raise Bad("--round-checkpoint-to-bf16 wants a checkpoint that stores the expert in fp32")
    return total, same, other, widened


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prefix", default="lm_expert")
    parser.add_argument("--max-percent", default=None)
    parser.add_argument("--round-checkpoint-to-bf16", action="store_true",
                        help="round the fp32 checkpoint to bf16 before comparing: what a bf16 deployment would keep")
    args = parser.parse_args(argv)
    try:
        limit = None
        if args.max_percent is not None:
            try:
                limit = float(args.max_percent)
            except ValueError:
                raise Bad(f"--max-percent wants a number from 0 to 100, got {args.max_percent[:20]!r}") from None
            if not 0 <= limit <= 100:
                raise Bad(f"--max-percent wants a number from 0 to 100, got {args.max_percent[:20]!r}")
        total, same, other, widened = compare(read_tensors(args.base, args.prefix), read_tensors(args.checkpoint, args.prefix),
                                              args.prefix, args.round_checkpoint_to_bf16)
    except Bad as err:
        print("FAIL: " + " ".join(str(err).splitlines()), file=sys.stderr)
        return 1
    share = 100 * same / total
    kind = "bf16 weights" if not widened else "weights (bf16 base, fp32 checkpoint)"
    note = " (fp32 checkpoint compared by exact value)" if widened else ""
    if widened and args.round_checkpoint_to_bf16:
        note = " (fp32 checkpoint rounded to bf16 first)"
    print(f"{args.prefix}: {total} {kind}, {other} in other dtypes; {same} bit-identical = {share:.2f}% unchanged from the base{note}")
    if limit is not None:
        if share > limit:
            print(f"FAIL: unchanged share {share:.2f}% is above the limit {args.max_percent}%: the update did not reach those weights",
                  file=sys.stderr)
            return 1
        print(f"mechanism check: unchanged share {share:.2f}% is within {args.max_percent}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
