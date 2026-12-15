"""Record balanced successful scripted sorting demonstrations and their checked task sentences."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from teleop_il.dataset import _ARRAYS, MANIFEST, DatasetWriter, Episode, _check_episode

from rll.run_folder import new_run_folder
from rll.seeds import (
    LOWNOISE_SORT_DEMO_SEEDS,
    NOISY_SORT_DEMO_SEEDS,
    NOISY_SORT_DEMO_SPARE_SEEDS,
    SORT_DEMO_SEEDS,
)
from rll.sort_expert import SortExpert, action_noise
from rll.sort_scene import EPISODE_STEPS, TRAYS, SortEnv, sentence_for
from rll.task_sentences import FORMAT_VERSION, check

# Run I floors (docs/BARS.md, amendment 2026-12-15): with --first-try, a recording that runs out of seeds is still written
# if it kept at least this many in total and at least this many on every tray; below either floor it is a FAIL.
FIRST_TRY_MIN_TOTAL = 240
FIRST_TRY_MIN_PER_TRAY = 80


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class _SortEpisode(Episode):
    executed_targets: np.ndarray | None


class _SortDatasetWriter(DatasetWriter):
    """Keep the foundation manifest format and add replay controls to noisy episodes."""

    def add(self, episode: _SortEpisode) -> Path:
        if episode.executed_targets is None:
            return super().add(episode)
        _check_episode(episode)
        path = self._folder / f"episode_{len(self._entries):05d}.npz"
        arrays = {name: getattr(episode, name) for name in _ARRAYS}
        meta = {name: getattr(episode, name) for name in ("seed", "source", "success", "flagged", "assist_fired")}
        state = {f"init_{name}": value for name, value in episode.initial_state.items()}
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays, **meta, **state, executed_targets=episode.executed_targets)
        self._entries.append({"file": path.name, **meta, "steps": episode.steps, "sha256": _sha256(path)})
        return path


def close_events(gripper) -> int:
    """Open-to-closed transitions of the two-valued gripper target (the count of scripts/demo_retries.py)."""
    series = np.asarray(gripper, float)
    values = np.unique(series)
    if len(values) > 2 or not np.all(np.isfinite(values)):
        raise ValueError(f"the gripper target has {len(values)} different values, expected at most 2")
    if len(values) < 2:
        return 0
    open_value, closed_value = values.max(), values.min()
    return int(np.sum((series[:-1] == open_value) & (series[1:] == closed_value)))


def _close_count(episode) -> int:
    try:
        return close_events(episode.joint_targets[:, 5])
    except ValueError as error:
        raise _MalformedEpisode(f"seed {episode.seed}: {error}") from None


class _MalformedEpisode(Exception):
    pass


def _record(env, expert, seed: int, tray: str, max_steps: int, noise_mm: float = 0) -> _SortEpisode:
    obs = env.reset(seed, tray=tray)
    expert.reset()
    initial = {key: value for key, value in env.snapshot().items() if key != "target_tray"}
    rows = {key: [] for key in ("time", "qpos", "qvel", "joint_targets", "cube_pose")}
    executed = []
    noise = action_noise(seed, noise_mm)
    for _ in range(max_steps):
        rows["time"].append(float(env.data.time))
        rows["qpos"].append(env.data.qpos.copy())
        rows["qvel"].append(env.data.qvel.copy())
        rows["cube_pose"].append(np.asarray(obs["cube_pose"], dtype=float))
        if noise_mm:
            label, action = expert.actions(obs, next(noise))
            executed.append(np.asarray(action).copy())
        else:
            label = action = np.asarray(expert(obs), dtype=float)
        rows["joint_targets"].append(label)
        obs = env.step(action)
        if env.success():
            break
    n = len(rows["time"])
    return _SortEpisode(seed=int(seed), source="expert", success=bool(env.success()), flagged=False, assist_fired=0,
                        initial_state=initial, tracking_lost=np.zeros(n, bool), assist_active=np.zeros(n, bool),
                        executed_targets=np.asarray(executed) if noise_mm else None,
                        **{key: np.asarray(value) for key, value in rows.items()})


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None, *, seeds=None, env_factory=SortEnv, expert_factory=None,
         max_steps=EPISODE_STEPS) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _ArgumentParser(prog="rll.sort_demos", description=__doc__)
    parser.add_argument("--per-tray", type=int, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", choices=("default", "noisy", "lownoise"), default="default")
    parser.add_argument("--noise-mm", type=float, default=0, help="Cartesian Gaussian standard deviation, in mm")
    parser.add_argument("--first-try", action="store_true",
                        help="keep only episodes with fewer than two gripper closes; write tried/kept/dropped counts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--open-loop", action="store_true", help="use the legacy IK warm start")
    mode.add_argument("--closed-loop", action="store_true",
                      help="start IK from the measured joints (automatic with positive noise)")
    parser.add_argument("--reactive", action="store_true", help="advance expert phases from the measured state")
    try:
        args = parser.parse_args(argv)
        if args.per_tray <= 0:
            parser.error("--per-tray must be positive")
        if not math.isfinite(args.noise_mm) or args.noise_mm < 0:
            parser.error("--noise-mm must be finite and nonnegative")
        block, block_name = {
            "noisy": (NOISY_SORT_DEMO_SEEDS + NOISY_SORT_DEMO_SPARE_SEEDS, "NOISY_SORT_DEMO_SEEDS"),
            "lownoise": (LOWNOISE_SORT_DEMO_SEEDS, "LOWNOISE_SORT_DEMO_SEEDS"),
            "default": (SORT_DEMO_SEEDS, "SORT_DEMO_SEEDS"),
        }[args.seeds]
        seeds = block if seeds is None else tuple(seeds)
        if not set(seeds) <= set(block):
            parser.error(f"demonstrations are recorded only on {block_name}")
    except ValueError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1

    started = time.time()
    closed_loop = args.closed_loop or (args.noise_mm > 0 and not args.open_loop)
    env = env_factory()
    expert = (SortExpert(closed_loop=closed_loop, reactive=args.reactive)
              if expert_factory is None else expert_factory())
    accepted: list[tuple[str, _SortEpisode, float]] = []
    seed_iter = iter(seeds)
    counts = {"tried": 0, "dropped_failed": 0, "dropped_retry": 0}
    kept_per_tray = {name: 0 for name in TRAYS}
    exhausted = False
    for tray in TRAYS:
        while kept_per_tray[tray] < args.per_tray and not exhausted:
            try:
                seed = next(seed_iter)
            except StopIteration:
                exhausted = True
                break
            episode_started = time.time()
            episode = _record(env, expert, seed, tray, max_steps, args.noise_mm)
            elapsed = time.time() - episode_started
            counts["tried"] += 1
            try:
                retry = args.first_try and episode.success and _close_count(episode) >= 2
            except _MalformedEpisode as error:
                print(f"FAIL: {error}")
                return 1
            if not episode.success:
                counts["dropped_failed"] += 1
            elif retry:
                counts["dropped_retry"] += 1
            else:
                accepted.append((tray, episode, elapsed))
                kept_per_tray[tray] += 1

    if exhausted:
        kept = len(accepted)
        floors_met = args.first_try and kept >= FIRST_TRY_MIN_TOTAL and min(kept_per_tray.values()) >= FIRST_TRY_MIN_PER_TRAY
        if not floors_met:
            message = f"FAIL: {block_name} ran out before {args.per_tray} successful episodes per tray"
            if args.first_try:
                message += (f" (tried {counts['tried']}, kept {kept}, dropped {counts['dropped_failed']} failed "
                            f"and {counts['dropped_retry']} retry)")
                exhausted_folder = new_run_folder(args.runs_dir, "sort-demos")
                (exhausted_folder / "run.json").write_text(json.dumps(
                    {"command": ["rll.sort_demos", *argv], "seed_block": block_name, "first_try": True,
                     "noise_mm": args.noise_mm, "per_tray": args.per_tray, "kept": kept, **counts,
                     "kept_per_tray": kept_per_tray, "exhausted": True, "passed": False}, indent=2) + "\n")
            print(message)
            return 1

    folder = new_run_folder(args.runs_dir, "sort-demos")
    dataset_path = folder / "dataset"
    writer = _SortDatasetWriter(dataset_path)
    written = []
    for tray, episode, elapsed in accepted:
        path = writer.add(episode)
        written.append((tray, episode, elapsed, path.name))
    writer.close({"task": "sort"})
    tasks = {
        "format_version": FORMAT_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "task": "sort",
        "source": {"folder": str(dataset_path.resolve()), "manifest_sha256": _sha256(dataset_path / MANIFEST)},
        "episodes": [{"file": name, "sha256": _sha256(dataset_path / name), "seed": episode.seed,
                      "task": "sort", "sentence": sentence_for(tray)}
                     for tray, episode, _, name in written],
    }
    tasks_path = folder / "tasks.json"
    tasks_path.write_text(json.dumps(tasks, indent=1) + "\n")
    code = check(tasks_path)
    seconds = [elapsed for _, _, elapsed, _ in written]
    (folder / "run.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "MUJOCO_GL=egl", "uv", "run", "python", "-m",
                     "rll.sort_demos", *argv], "per_tray": args.per_tray, "n": len(written),
         "seed_block": block_name, "noise_mm": args.noise_mm, "closed_loop": closed_loop,
         "first_try": args.first_try, "kept": len(written), **counts,
         "kept_per_tray": kept_per_tray, "exhausted": exhausted,
         "seeds": [episode.seed for _, episode, _, _ in written], "episode_seconds": seconds,
         "seconds": time.time() - started, "passed": code == 0}, indent=2) + "\n")
    if code == 0:
        timing = ", ".join(f"{value:.2f}s" for value in seconds)
        print(f"PASS: {len(written)} successful demonstrations; "
              f"recording seconds per episode: {timing}; written to {folder}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
