"""Precision or drift? Run the policy's own action chunk from the demonstration's state, one block at a time. Diagnosis only.

    env -u PYTHONPATH MUJOCO_GL=egl memgate run 4000 -- uv run python scripts/chunk_from_demo_state.py \
        --checkpoint runs/<train>/<name>-train/checkpoints/<step>/pretrained_model --demos runs/20261211T134605Z-sort-demos \
        --episodes 0,100,200 --block 50

For each demo episode the simulator is put in the stored state of step t (all objects, joints and velocities), the policy is reset
and asked for BLOCK actions (its chunk), which are executed in closed loop on its own states; then the state is put back on the
demonstration at t + BLOCK. Per block it prints the mean absolute difference between the policy's actions and the stored actions,
how far the six joints end from the demonstration's, and the target object's height at the block end for the policy and for the
demonstration. Small differences everywhere but the cube not lifted in the grasp block means precision; small early and large later
means drift. Only demonstration seeds (below 10000) are accepted. Writes nothing. Exits 1 with one FAIL line on a bad input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from rll import policy_harness as h
from rll.pipe_policy import PipePolicy
from rll.sort_harness import CAMERAS, server_command
from rll.sort_scene import TARGET_OBJECT, SortEnv


def read_episodes(folder: Path, wanted: list[int]) -> list[tuple]:
    listed = json.loads((folder / "tasks.json").read_text())["episodes"]
    rows = []
    for index in wanted:
        entry = listed[index]
        seed = int(entry["seed"])
        if not 0 <= seed < 10000:
            raise ValueError(f"episode {index} has seed {seed}: only seeds below 10000 are allowed (9900-9999 are the tune seeds, harmless here because nothing is scored)")
        data = np.load(folder / "dataset" / entry["file"], allow_pickle=True)
        tray = entry["sentence"].split(" in the ")[1].removesuffix(" tray.")
        rows.append((index, seed, tray, np.asarray(data["qpos"]), np.asarray(data["qvel"]), np.asarray(data["joint_targets"])))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--demos", required=True)
    parser.add_argument("--episodes", default="0,100,200")
    parser.add_argument("--block", type=int, default=50)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cpu leaves the GPU to a training run (about 25 s per chunk)")
    parser.add_argument("--max-start", type=int, default=None, help="only blocks that start before this step")
    args = parser.parse_args(argv)
    try:
        if args.block < 1:
            raise ValueError("--block must be at least 1")
        if args.max_start is not None and args.max_start < 1:
            raise ValueError("--max-start must be at least 1")
        if not (Path(args.checkpoint) / "config.json").is_file():
            raise ValueError(f"{args.checkpoint} has no config.json: it is not a pretrained_model folder")
        rows = read_episodes(Path(args.demos), [int(x) for x in args.episodes.split(",")])
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError) as error:
        print(f"FAIL: cannot use the inputs: {type(error).__name__}: {error}")
        return 1
    block = args.block
    env = SortEnv()
    kind, rest = h.parse_policy(("lerobot-cuda:" if args.device == "cuda" else "lerobot:") + args.checkpoint)
    policy = PipePolicy(server_command(kind, rest, {}))
    try:
        for index, seed, tray, qpos, qvel, targets in rows:
            print(f"\nepisode {index} seed {seed} tray {tray}: {len(targets)} stored steps")
            print(" block start | action diff (mean abs) | joint diff at block end (max) | target z policy | target z demo")
            for start in range(0, min(len(targets) - 1, args.max_start if args.max_start is not None else len(targets)), block):
                env.reset(seed, tray=tray)
                env.data.qpos[:], env.data.qvel[:] = qpos[start], qvel[start]
                mujoco.mj_forward(env.model, env.data)
                policy.reset(seed)
                steps = min(block, len(targets) - start)
                diffs = []
                for k in range(steps):
                    obs = env._obs()
                    view = {"joint_pos": obs["joint_pos"], "sentence": env.task,
                            "images": {camera: env.render(camera) for camera in CAMERAS}}
                    action = np.asarray(policy(view), float)
                    diffs.append(np.abs(action - targets[start + k]).mean())
                    env.step(action)
                end = min(start + steps, len(qpos) - 1)
                joint_gap = np.abs(env.data.qpos[:6] - qpos[end][:6]).max()
                address = env._objects[TARGET_OBJECT]
                print(f"{start:6d} | {np.mean(diffs):.3f} | {joint_gap:.3f} | {env.data.qpos[address + 2]:.3f} | "
                      f"{qpos[end][address + 2]:.3f}")
    finally:
        policy.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
