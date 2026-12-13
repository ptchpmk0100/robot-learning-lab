"""Is the ACT policy itself bit-stable? Feed the same fixed observation several times and compare the actions byte for byte.

Run it with the lerobot project (the main env must not import lerobot) once per fresh process, so process-level differences show up:
    env -u PYTHONPATH -u VIRTUAL_ENV uv run --offline --project tools/lerobot_check python scripts/act_determinism_probe.py \
        --checkpoint runs/20261212T130452Z-sort-act-right/sort-right_act-train/checkpoints/040000/pretrained_model --repeats 3 --out /tmp/probe_a.npy
Then compare two such outputs with `--compare /tmp/probe_a.npy /tmp/probe_b.npy`. Diagnosis only: prints the largest absolute difference per comparison and
exits 0; a bad argument or file prints one FAIL line and exits 1.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _fail(message: str) -> int:
    print(f"FAIL: {message}")
    return 1


def compare(paths: list[str]) -> int:
    try:
        arrays = [np.load(p, allow_pickle=False) for p in paths]
        if len(arrays) != 2 or any(not isinstance(a, np.ndarray) or a.dtype.kind not in "fiu" or a.size == 0
                                   for a in arrays):
            return _fail("need exactly two non-empty numeric .npy arrays")
        if arrays[0].shape != arrays[1].shape:
            return _fail("need exactly two files with the same shape")
        diff = float(np.abs(arrays[0].astype(np.float64) - arrays[1].astype(np.float64)).max())
        same = arrays[0].tobytes() == arrays[1].tobytes()
    except Exception as error:  # noqa: BLE001  any unreadable file (bad header, bad zip, bad dtype) must end as one FAIL line
        return _fail(f"cannot read or compare the files: {type(error).__name__}: {' '.join(str(error).split())[:200]}")
    print(f"largest absolute difference between the two files: {diff:.3e} ({'identical bytes' if same else 'different bytes'})")
    return 0


def probe(checkpoint: Path, repeats: int, out: Path, seed: int) -> int:
    if repeats < 1 or not (checkpoint / "config.json").is_file():
        return _fail(f"{checkpoint} is not a pretrained_model folder, or repeats < 1")
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy

    torch.set_num_threads(1)
    try:
        policy = ACTPolicy.from_pretrained(str(checkpoint)).eval()
    except Exception as error:  # noqa: BLE001  a bad config or weights file must end as one FAIL line
        return _fail(f"cannot load {checkpoint}: {type(error).__name__}: {' '.join(str(error).split())[:200]}")
    rng = np.random.default_rng(seed)
    obs = {
        "observation.state": torch.from_numpy(rng.standard_normal((1, 6)).astype(np.float32)),
        "observation.images.front": torch.from_numpy(rng.random((1, 3, 240, 320)).astype(np.float32)),
        "observation.images.wrist": torch.from_numpy(rng.random((1, 3, 240, 320)).astype(np.float32)),
    }
    chunks = []
    for _ in range(repeats):
        policy.reset()
        with torch.no_grad():
            chunks.append(policy.predict_action_chunk(obs).numpy())
    first = chunks[0]
    for i, chunk in enumerate(chunks[1:], 1):
        print(f"repeat {i} against repeat 0, same process: largest absolute difference {float(np.abs(chunk - first).max()):.3e}")
    np.save(out, first)
    print(f"saved the first chunk {first.shape} to {out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare", nargs="+")
    args = parser.parse_args(argv)
    if args.compare:
        return compare(args.compare)
    if args.checkpoint is None or args.out is None:
        return _fail("give --checkpoint and --out, or --compare A B")
    return probe(args.checkpoint, args.repeats, args.out, args.seed)


if __name__ == "__main__":
    sys.exit(main())
