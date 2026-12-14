"""Does the policy's opening depend on the picture? Open loop, first chunk only. Diagnosis only (cannot pass).

    env -u PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=4 memgate run 4000 -- uv run python scripts/opening_chunks.py \
        --checkpoint runs/<train>/<name>-train/checkpoints/<step>/pretrained_model --demos runs/20261212T112022Z-sort-demos \
        --episodes 0,1,2,3,4,5 --action 10 --device cpu

The memorize demonstrations all start from the same arm state, so at the reset only the picture and the sentence differ between
episodes. For each episode the scene is reset on the demonstration seed and the policy is asked for its first ACTION+1 actions on that
one unchanged observation (nothing is executed). For every pair of episodes with the same tray (same sentence), it prints the largest
joint difference at action ACTION for the policy and for the stored demonstrations. A policy gap far below the demonstration gap
means the opening does not follow the cube position in the picture; a gap close to it means it does. Only seeds below 10000 are accepted
(9900-9999 are the tune seeds, harmless for a diagnosis that executes nothing). It also prints the cosine of the two difference vectors (direction) per pair; a pair with a zero-length vector shows `undefined`, one FAIL line follows the table and the exit code is 1. Writes nothing. Exits 1 with one FAIL line (on stdout, as in most scripts here) on a bad input; a completed run exits 0 and prints the table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as a script, scripts/ imports as a package

from rll import policy_harness as h
from rll.pipe_policy import PipePolicy
from rll.sort_harness import CAMERAS, server_command
from rll.sort_scene import SortEnv
from scripts.chunk_from_demo_state import read_episodes


def pair_gaps(policy: np.ndarray, demo: np.ndarray, trays: list[str], action: int) -> list[tuple]:
    """(first, second, policy gap, demo gap) for each pair of episodes with the same tray; gap = largest joint difference."""
    if not 0 <= action < policy.shape[1] or not 0 <= action < demo.shape[1]:
        raise ValueError(f"action index {action} is outside the chunk of {policy.shape[1]} actions")
    rows = []
    for a in range(len(trays)):
        for b in range(a + 1, len(trays)):
            if trays[a] == trays[b]:
                rows.append((a, b, float(np.abs(policy[a, action] - policy[b, action]).max()),
                             float(np.abs(demo[a, action] - demo[b, action]).max())))
    return rows


def pair_cosines(policy: np.ndarray, demo: np.ndarray, trays: list[str], action: int) -> list[tuple]:
    """(first, second, cosine) for each same-tray pair: cosine between the policy's difference vector (6 joints at ACTION,
    first minus second) and the demonstrations' one. None when either vector has length zero or is not finite (never a NaN)."""
    if not 0 <= action < policy.shape[1] or not 0 <= action < demo.shape[1]:
        raise ValueError(f"action index {action} is outside the chunk of {policy.shape[1]} actions")
    rows = []
    for a in range(len(trays)):
        for b in range(a + 1, len(trays)):
            if trays[a] == trays[b]:
                p = np.asarray(policy[a, action] - policy[b, action], float)
                d = np.asarray(demo[a, action] - demo[b, action], float)
                lengths = (np.linalg.norm(p), np.linalg.norm(d))
                if not all(np.isfinite(x) and x > 1e-12 for x in lengths):
                    rows.append((a, b, None))
                else:
                    rows.append((a, b, float(np.dot(p, d) / (lengths[0] * lengths[1]))))
    return rows


def format_table(rows: list[tuple], episodes: list[int], trays: list[str], action: int) -> tuple[list[str], bool]:
    """Table lines and whether a pair had no cosine. rows are (first, second, policy gap, demo gap, cosine or None)."""
    lines = [f"action {action}: largest joint difference between two episodes with the same tray (rad), and the cosine of the two difference vectors",
             " episodes | tray | policy | demonstrations | cosine"]
    missing = []
    for a, b, p, d, c in rows:
        label = f"{episodes[a]},{episodes[b]}"
        lines.append(f" {label} | {trays[a]} | {p:.3f} | {d:.3f} | {'undefined' if c is None else format(c, '.2f')}")
        if c is None:
            missing.append(label)
    if missing:
        lines.append(f"FAIL: no cosine for episodes {'; '.join(missing)} (a difference vector has length zero or is not finite); that pair is no claim")
    return lines, bool(missing)


def queue_length(config: Path) -> int | None:
    """n_action_steps of a checkpoint's config.json (how many actions one policy query serves), or None if it names none."""
    value = json.loads(config.read_text()).get("n_action_steps")
    return int(value) if value is not None else None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--demos", required=True)
    parser.add_argument("--episodes", default="0,1,2,3,4,5")
    parser.add_argument("--action", type=int, default=10, help="index of the action compared between episodes")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args(argv)
    try:
        if args.action < 0:
            raise ValueError("--action must be at least 0")
        wanted = [int(x) for x in args.episodes.split(",")]
        if len(wanted) < 2:
            raise ValueError("--episodes needs at least two episodes")
        if not (Path(args.checkpoint) / "config.json").is_file():
            raise ValueError(f"{args.checkpoint} has no config.json: it is not a pretrained_model folder")
        steps = queue_length(Path(args.checkpoint) / "config.json")
        if steps is not None and args.action >= steps:
            raise ValueError(f"--action {args.action} needs a queue of at least {args.action + 1} actions; this checkpoint has n_action_steps {steps}, "
                             "so the policy would query again partway and the actions would not come from one chunk")
        rows = read_episodes(Path(args.demos), wanted)
        demo = np.stack([targets[: args.action + 1] for *_, targets in rows])
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError) as error:
        print(f"FAIL: cannot use the inputs: {type(error).__name__}: {error}")
        return 1
    env = SortEnv()
    kind, rest = h.parse_policy(("lerobot-cuda:" if args.device == "cuda" else "lerobot:") + args.checkpoint)
    policy = PipePolicy(server_command(kind, rest, {}))
    chunks = []
    try:
        for index, seed, tray, *_ in rows:
            env.reset(seed, tray=tray)
            policy.reset(seed)
            obs = env._obs()
            view = {"joint_pos": obs["joint_pos"], "sentence": env.task,
                    "images": {camera: env.render(camera) for camera in CAMERAS}}
            chunks.append([np.asarray(policy(view), float) for _ in range(args.action + 1)])
    finally:
        policy.close()
    trays = [tray for _, _, tray, *_ in rows]
    try:
        gaps = pair_gaps(np.asarray(chunks), demo, trays, args.action)
        cosines = pair_cosines(np.asarray(chunks), demo, trays, args.action)
    except ValueError as error:
        print(f"FAIL: {error}")
        return 1
    lines, failed = format_table([(a, b, p, d, c) for (a, b, p, d), (_, _, c) in zip(gaps, cosines)],
                                 [r[0] for r in rows], trays, args.action)
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
