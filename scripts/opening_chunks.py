"""Does the policy's opening depend on the picture? Open loop, first chunk only. Diagnosis only (cannot pass).

    env -u PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=4 memgate run 4000 -- uv run python scripts/opening_chunks.py \
        --checkpoint runs/<train>/<name>-train/checkpoints/<step>/pretrained_model --demos runs/20261212T112022Z-sort-demos \
        --episodes 0,1,2,3,4,5 --action 10 --device cpu

The memorize demonstrations all start from the same arm state, so at the reset only the picture and the sentence differ between
episodes. For each episode the scene is reset on the demonstration seed and the policy is asked for its first ACTION+1 actions on that
one unchanged observation (nothing is executed). For every pair of episodes with the same tray (same sentence), it prints the largest
joint difference at action ACTION for the policy and for the stored demonstrations. A policy gap far below the demonstration gap
means the opening does not follow the cube position in the picture; a gap close to it means it does. Only demonstration seeds
(below 10000) are accepted. Writes nothing. Exits 1 with one FAIL line on a bad input; a completed run exits 0 and prints the table.
"""
from __future__ import annotations

import argparse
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
    except ValueError as error:
        print(f"FAIL: {error}")
        return 1
    print(f"action {args.action}: largest joint difference between two episodes with the same tray (rad)")
    print(" episodes | tray | policy | demonstrations")
    for a, b, p, d in gaps:
        print(f" {rows[a][0]},{rows[b][0]} | {trays[a]} | {p:.3f} | {d:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
