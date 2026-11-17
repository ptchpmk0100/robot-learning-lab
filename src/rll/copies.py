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
import numpy as np
from teleop_il.dataset import Episode
from teleop_il.transform import EXTRA_STEPS, METHOD, NEAR_M, make_copy, ramp_end, transform_path

from rll.condition import HEAVY_SLIPPERY, PUSH, SIZE, START_POSE, TURNED, Condition
from rll.condition_env import ConditionEnv
from rll.run_folder import new_run_folder
from rll.seeds import CONDITION_COPY_SEEDS, RECOVERY_COPY_SEEDS

_WORKER: dict = {}
_CONDITION_KEYS = ("control_steps", "history", "noise_state")
PUSH_FINAL = PUSH.raised(1.5).raised(1.5).raised(1.5)    # 0.675 m/s: the strength the stress suite settled on (A1)
MIN_DISPLACEMENT_M = 0.02          # a recovery copy is kept only if the push moved the cube at least this far
SETTLED_BELOW_MS = 0.01            # the cube has settled once its speed stays under 1 cm/s ...
SETTLED_FOR_STEPS = 5              # ... for this many consecutive rows
BLEND_STEPS = 10                   # the path moves from the old anchor to the settled cube over this many steps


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


def make_recovery_copy(e: Episode, seed: int, env, controller):
    """The demo `e` moved to the cube of `seed`, which is then pushed; once the cube has settled the path is re-anchored
    to it. Kept (returned with its disturbance record) only if the cube moved far enough and then lifts; else None."""
    from teleop_il.convert import gripper_closed, gripper_path
    path, closed = gripper_path(e, env.model), gripper_closed(e)
    cube0 = np.asarray(e.cube_pose[0][:3], float)
    obs = env.reset(seed)
    reset_pos = np.asarray(obs["cube_pose"][:3], float)
    end = ramp_end(path, closed, cube0)
    old = transform_path(path, cube0, reset_pos, end)
    new, settled_at, run, push_step, moved = None, None, 0, env.condition.draw(seed).push_step, 0.0
    initial = env.snapshot()
    last = e.steps - 1
    rows = {k: [] for k in ("time", "qpos", "qvel", "joint_targets", "cube_pose")}
    for t in range(e.steps + EXTRA_STEPS):
        rows["time"].append(float(env.data.time))
        rows["qpos"].append(env.data.qpos.copy())
        rows["qvel"].append(env.data.qvel.copy())
        rows["cube_pose"].append(np.asarray(obs["cube_pose"], float))
        if new is None and t > push_step:
            speed = float(np.linalg.norm(env.data.qvel[env._cube_dofadr:env._cube_dofadr + 2]))
            run = run + 1 if speed < SETTLED_BELOW_MS else 0
            if run == SETTLED_FOR_STEPS:
                settled_at, anchor_t = t - SETTLED_FOR_STEPS + 1, t
                settled_pos = np.asarray(obs["cube_pose"][:3], float)
                moved = float(np.linalg.norm(settled_pos[:2] - reset_pos[:2]))     # what the push did, not the grasp
                new = transform_path(path, cube0, settled_pos, end)
        i = min(t + 1, last)
        target = old[i] if new is None else (1 - min((t - anchor_t) / BLEND_STEPS, 1.0)) * old[i] + \
            min((t - anchor_t) / BLEND_STEPS, 1.0) * new[i]
        action = controller.command(obs["joint_pos"], target, bool(closed[min(t, last)]))
        rows["joint_targets"].append(action)
        obs = env.step(action)
        if env.success():
            if new is None or moved < MIN_DISPLACEMENT_M:
                return None
            n = len(rows["time"])
            copy = Episode(seed=int(seed), source="transformed", success=True, flagged=False, assist_fired=0,
                           initial_state={k: v for k, v in initial.items() if k not in _CONDITION_KEYS},
                           tracking_lost=np.zeros(n, bool), assist_active=np.zeros(n, bool),
                           **{k: np.array(v) for k, v in rows.items()})
            d = env.condition.draw(seed)
            return copy, {"kind": "push", "push_step": int(push_step), "settled_step": int(settled_at),
                          "angle": d.push_angle, "speed": d.push_speed, "displacement_m": moved}
    return None


def _recovery_job(job):
    index, seed, condition = job
    if "controller" not in _WORKER:
        from teleop_il.controller import GripperController
        _WORKER["controller"], _WORKER["envs"] = GripperController(), {}
    env = _WORKER["envs"].setdefault(condition.name, ConditionEnv(condition))
    return make_recovery_copy(_WORKER["episodes"][index], seed, env, _WORKER["controller"])


def label_rows(steps: int, disturbance: dict | None) -> np.ndarray:
    """The rows of an episode that may be training labels: all of them, except from the push step until the cube has
    settled (the cube is moving then, and the policy must not learn the disturbance)."""
    rows = np.arange(steps)
    if disturbance is None:
        return rows
    return rows[(rows < disturbance["push_step"]) | (rows >= disturbance["settled_step"])]


def _generate(data, out, conditions, seeds, workers, job_fn, method) -> Path:
    data = Path(data)
    ds = read_dataset(data)
    files = [entry["file"] for entry in ds.manifest["episodes"]]
    n = len(conditions)
    jobs = [((k // n) % len(files), int(seed), conditions[k % n]) for k, seed in enumerate(seeds)]
    _init_worker(str(data))
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init_worker, initargs=(str(data),)) as pool:
            results = pool.map(job_fn, jobs, chunksize=1)
    else:
        results = [job_fn(j) for j in jobs]
    writer = DatasetWriter(out)
    copies, kept_by_source = {}, {}
    by_condition = {c.name: {"tried": sum(1 for j in jobs if j[2].name == c.name), "kept": 0} for c in conditions}
    for (i, seed, condition), c in zip(jobs, results):
        if c is None:
            continue
        c, disturbance = c if isinstance(c, tuple) else (c, None)
        name = writer.add(c).name
        copies[name] = {"source_file": files[i], "source_seed": int(ds.episodes[i].seed), "condition": condition.name,
                        "draw": asdict(condition.draw(seed)), "disturbance": disturbance}
        by_condition[condition.name]["kept"] += 1
        kept_by_source[files[i]] = kept_by_source.get(files[i], 0) + 1
    from teleop_il.controller import DAMPING, ITERATIONS, ORIENTATION_WEIGHT
    writer.close({"transform": {
        "source": {"folder": str(data), "manifest_sha256": hashlib.sha256((data / MANIFEST).read_bytes()).hexdigest()},
        "method": METHOD + method,
        "near_m": NEAR_M,
        "controller": {"iterations": ITERATIONS, "orientation_weight": ORIENTATION_WEIGHT, "damping": DAMPING},
        "conditions": {c.name: {k: list(v) for k, v in c.changed_axes().items()} for c in conditions},
        "seeds": [int(seeds[0]), int(seeds[-1])],
        "counts": {"demos": len(files), "tried": len(jobs), "kept": len(copies), "demos_with_a_copy": len(kept_by_source),
                   "by_condition": by_condition},
        "copies": copies}})
    return Path(out)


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
    return _generate(data, out, conditions, seeds, workers, _job, "; replayed in a ConditionEnv, the seed also drawing the condition")


def generate_recovery(data, out, seeds, workers: int = 1) -> Path:
    """One try per seed under the final push: the k-th seed goes to demo k mod (number of demos). Kept only if the push
    moved the cube and the cube then lifts; each kept copy names its push and where the cube settled."""
    stray = sorted(set(map(int, seeds)) - set(RECOVERY_COPY_SEEDS))
    if stray:
        raise ValueError(f"seed {stray[0]} is outside the recovery copy block "
                         f"{RECOVERY_COPY_SEEDS[0]}-{RECOVERY_COPY_SEEDS[-1]}")
    return _generate(data, out, (PUSH_FINAL,), seeds, workers, _recovery_job,
                     "; then pushed, and re-anchored to the cube once it has settled (recovery copy)")


CONDITIONS = (TURNED, SIZE, HEAVY_SLIPPERY, START_POSE)


def main(argv=None, *, seeds=None, conditions=CONDITIONS) -> int:
    parser = argparse.ArgumentParser(prog="rll.copies", description=__doc__)
    parser.add_argument("data", type=Path, help="the demo folder (read only)")
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--recovery", action="store_true", help="push the cube and re-anchor the path (seeds 3000-3999)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args(argv)
    kind = "recovery" if args.recovery else "condition"
    folder = new_run_folder(Path(args.runs_dir), f"{kind}-copies")
    if args.recovery:
        out = generate_recovery(args.data, folder / "dataset", seeds or RECOVERY_COPY_SEEDS, workers=args.workers)
    else:
        out = generate(args.data, folder / "dataset", conditions, seeds or CONDITION_COPY_SEEDS, workers=args.workers)
    counts = read_dataset(out).manifest["transform"]["counts"]
    for name, c in counts["by_condition"].items():
        print(f"{name}: {c['kept']}/{c['tried']} lifted and kept")
    print(f"{kind} copies: {counts['kept']}/{counts['tried']} kept; {counts['demos_with_a_copy']}/{counts['demos']} "
          f"demos have a copy; written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
