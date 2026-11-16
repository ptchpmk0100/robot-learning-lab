"""Copies of the human demos under stress conditions (B2). Each try takes one demo, one condition and one seed from the
declared block: the seed fixes the cube position and the condition draw, the demo's gripper path is moved to that cube
(teleop_il.transform.make_copy), replayed in a ConditionEnv, and kept only if the cube lifts (simulator state).

  python -m rll.copies DATA OUT [--workers N]       # writes the NEW folder OUT

The manifest keeps the layout of teleop_il.transform (so its source hash check and `train_copies` work) and adds, for
every copy, its condition name, its draw and its disturbance (none here)."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

from teleop_il.dataset import MANIFEST, DatasetWriter, read_dataset
from teleop_il.transform import METHOD, NEAR_M, make_copy

from rll.condition import HEAVY_SLIPPERY, SIZE, START_POSE, TURNED, Condition
from rll.condition_env import ConditionEnv
from rll.run_folder import new_run_folder
from rll.seeds import CONDITION_COPY_SEEDS

_WORKER: dict = {}
_CONDITION_KEYS = ("control_steps", "history", "noise_state")


def _init_worker(data: str) -> None:
    _WORKER["episodes"] = read_dataset(data).episodes


def _job(job):
    index, seed, condition = job
    if "controller" not in _WORKER:
        from teleop_il.controller import GripperController
        _WORKER["controller"], _WORKER["envs"] = GripperController(), {}
    env = _WORKER["envs"].setdefault(condition.name, ConditionEnv(condition))
    copy = make_copy(_WORKER["episodes"][index], seed, env, _WORKER["controller"])
    if copy is None:
        return None
    # the stored state is the plain simulator's: a ConditionEnv's own extras (history, noise stream) do not fit the
    # dataset format, and a replay does not need them (reset(seed) with the same condition rebuilds them)
    return replace(copy, initial_state={k: v for k, v in copy.initial_state.items() if k not in _CONDITION_KEYS})


def generate(data, out, conditions: tuple[Condition, ...], seeds, workers: int = 1) -> Path:
    """One try per seed: the k-th seed goes to condition k mod n and to demo (k div n) mod (number of demos). The copies
    that lift are written to the NEW folder `out`; `data` is only read."""
    stray = sorted(set(map(int, seeds)) - set(CONDITION_COPY_SEEDS))
    if stray:
        raise ValueError(f"seed {stray[0]} is outside the condition copy block "
                         f"{CONDITION_COPY_SEEDS[0]}-{CONDITION_COPY_SEEDS[-1]}")
    for c in conditions:
        if c.pushes or c.corrupts_observation:
            raise ValueError(f"condition {c.name}: a path replayed open loop cannot follow a push, and copies need the "
                             "true cube pose (recovery copies and the noise and delay conditions are other steps)")
    data = Path(data)
    ds = read_dataset(data)
    files = [entry["file"] for entry in ds.manifest["episodes"]]
    n = len(conditions)
    jobs = [((k // n) % len(files), int(seed), conditions[k % n]) for k, seed in enumerate(seeds)]
    _init_worker(str(data))
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init_worker, initargs=(str(data),)) as pool:
            results = pool.map(_job, jobs, chunksize=1)
    else:
        results = [_job(j) for j in jobs]
    writer = DatasetWriter(out)
    copies, kept_by_source = {}, {}
    by_condition = {c.name: {"tried": sum(1 for j in jobs if j[2].name == c.name), "kept": 0} for c in conditions}
    for (i, seed, condition), c in zip(jobs, results):
        if c is None:
            continue
        name = writer.add(c).name
        copies[name] = {"source_file": files[i], "source_seed": int(ds.episodes[i].seed), "condition": condition.name,
                        "draw": asdict(condition.draw(seed)), "disturbance": None}
        by_condition[condition.name]["kept"] += 1
        kept_by_source[files[i]] = kept_by_source.get(files[i], 0) + 1
    from teleop_il.controller import DAMPING, ITERATIONS, ORIENTATION_WEIGHT
    writer.close({"transform": {
        "source": {"folder": str(data), "manifest_sha256": hashlib.sha256((data / MANIFEST).read_bytes()).hexdigest()},
        "method": METHOD + "; replayed in a ConditionEnv, the seed also drawing the condition",
        "near_m": NEAR_M,
        "controller": {"iterations": ITERATIONS, "orientation_weight": ORIENTATION_WEIGHT, "damping": DAMPING},
        "conditions": {c.name: {k: list(v) for k, v in c.changed_axes().items()} for c in conditions},
        "seeds": [int(seeds[0]), int(seeds[-1])],
        "counts": {"demos": len(files), "tried": len(jobs), "kept": len(copies), "demos_with_a_copy": len(kept_by_source),
                   "by_condition": by_condition},
        "copies": copies}})
    return Path(out)


CONDITIONS = (TURNED, SIZE, HEAVY_SLIPPERY, START_POSE)


def main(argv=None, *, seeds=CONDITION_COPY_SEEDS, conditions=CONDITIONS) -> int:
    parser = argparse.ArgumentParser(prog="rll.copies", description=__doc__)
    parser.add_argument("data", type=Path, help="the demo folder (read only)")
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args(argv)
    folder = new_run_folder(Path(args.runs_dir), "condition-copies")
    out = generate(args.data, folder / "dataset", conditions, seeds, workers=args.workers)
    counts = read_dataset(out).manifest["transform"]["counts"]
    for name, c in counts["by_condition"].items():
        print(f"{name}: {c['kept']}/{c['tried']} lifted and kept")
    print(f"condition copies: {counts['kept']}/{counts['tried']} kept; {counts['demos_with_a_copy']}/{counts['demos']} "
          f"demos have a copy; written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
