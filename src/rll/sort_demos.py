"""Record balanced successful scripted sorting demonstrations and their checked task sentences."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from teleop_il.dataset import MANIFEST, DatasetWriter, Episode

from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEMO_SEEDS
from rll.sort_expert import SortExpert
from rll.sort_scene import EPISODE_STEPS, TRAYS, SortEnv, sentence_for
from rll.task_sentences import FORMAT_VERSION, check


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(env, expert, seed: int, tray: str, max_steps: int) -> Episode:
    obs = env.reset(seed, tray=tray)
    expert.reset()
    initial = {key: value for key, value in env.snapshot().items() if key != "target_tray"}
    rows = {key: [] for key in ("time", "qpos", "qvel", "joint_targets", "cube_pose")}
    for _ in range(max_steps):
        rows["time"].append(float(env.data.time))
        rows["qpos"].append(env.data.qpos.copy())
        rows["qvel"].append(env.data.qvel.copy())
        rows["cube_pose"].append(np.asarray(obs["cube_pose"], dtype=float))
        action = np.asarray(expert(obs), dtype=float)
        rows["joint_targets"].append(action)
        obs = env.step(action)
        if env.success():
            break
    n = len(rows["time"])
    return Episode(seed=int(seed), source="expert", success=bool(env.success()), flagged=False, assist_fired=0,
                   initial_state=initial, tracking_lost=np.zeros(n, bool), assist_active=np.zeros(n, bool),
                   **{key: np.asarray(value) for key, value in rows.items()})


def main(argv=None, *, seeds=SORT_DEMO_SEEDS, env_factory=SortEnv, expert_factory=SortExpert,
         max_steps=EPISODE_STEPS) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="rll.sort_demos", description=__doc__)
    parser.add_argument("--per-tray", type=int, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    if args.per_tray <= 0:
        parser.error("--per-tray must be positive")
    if not set(seeds) <= set(SORT_DEMO_SEEDS):
        parser.error("demonstrations are recorded only on SORT_DEMO_SEEDS")

    started = time.time()
    env, expert = env_factory(), expert_factory()
    accepted: list[tuple[str, Episode, float]] = []
    seed_iter = iter(seeds)
    for tray in TRAYS:
        while sum(recorded_tray == tray for recorded_tray, _, _ in accepted) < args.per_tray:
            try:
                seed = next(seed_iter)
            except StopIteration:
                print(f"FAIL: SORT_DEMO_SEEDS ran out before {args.per_tray} successful episodes per tray")
                return 1
            episode_started = time.time()
            episode = _record(env, expert, seed, tray, max_steps)
            elapsed = time.time() - episode_started
            if episode.success:
                accepted.append((tray, episode, elapsed))

    folder = new_run_folder(args.runs_dir, "sort-demos")
    dataset_path = folder / "dataset"
    writer = DatasetWriter(dataset_path)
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
         "seeds": [episode.seed for _, episode, _, _ in written], "episode_seconds": seconds,
         "seconds": time.time() - started, "passed": code == 0}, indent=2) + "\n")
    timing = ", ".join(f"{value:.2f}s" for value in seconds)
    print(f"{'PASS' if code == 0 else 'FAIL'}: {len(written)} successful demonstrations; "
          f"recording seconds per episode: {timing}; written to {folder}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
