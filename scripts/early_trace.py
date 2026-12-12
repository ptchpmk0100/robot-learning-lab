"""Check whether sorting commands advance with time while the arm is still. Diagnosis only.

Part a reads stored demonstrations on the CPU (`--episodes all` takes every episode of the folder).

    env -u PYTHONPATH uv run python scripts/early_trace.py --part a \
        --demos runs/20261211T134605Z-sort-demos --episodes 0,100,200 --steps 100

Part b traces the policy from reset and needs a GPU.

    memgate run 4000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/early_trace.py --part b \
        --demos runs/20261211T134605Z-sort-demos --episodes 0,100,200 --steps 100 \
        --checkpoint runs/20261211T203332Z-sort-memorize-train-3000-constlr/sort_memorize_2-train/checkpoints/003000/pretrained_model

Part a counts transitions k to k+1 with joint movement below 0.002 rad and action movement at least
0.002 rad. Runs use inclusive step indices and ties go to the earlier run. The stored descent proxy
is the destination action row of the first change of at least 0.002 rad leaving or following
the longest joint-still run, or "never".

Part b logs joint gap and hand height before applying the action for each step, aligned with the
stored state at that step. Descent start is the first hand height below 0.10 m. A time-keyed signature
is a joint gap under 0.1 rad at step 44 with descent starts differing from the expert's step 45
across episodes, or with descent absent. A joint gap already over 0.1 rad before step 44 indicates
the policy is not time-keyed by this test. Part b writes only to a new runs/<UTC>-early-trace folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

import numpy as np

MOVE_THRESHOLD = 0.002


def read_episodes(folder: Path, wanted: list[int]) -> list[tuple]:
    listed = json.loads((folder / "tasks.json").read_text())["episodes"]
    rows = []
    for index in wanted:
        entry = listed[index]
        seed = int(entry["seed"])
        if not 0 <= seed < 10000:
            raise ValueError(f"episode {index} has seed {seed}: only demonstration seeds below 10000 are allowed")
        data = np.load(folder / "dataset" / entry["file"], allow_pickle=False)
        tray = entry["sentence"].split(" in the ")[1].removesuffix(" tray.")
        rows.append((index, seed, tray, np.asarray(data["qpos"]), np.asarray(data["qvel"]), np.asarray(data["joint_targets"])))
    return rows


def longest_run(mask: np.ndarray) -> tuple[int, int, int] | None:
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    if not edges.size:
        return None
    starts, stops = edges[::2], edges[1::2]
    lengths = stops - starts
    longest = lengths.argmax()
    return int(lengths[longest]), int(starts[longest]), int(stops[longest] - 1)


STILL_LIMIT = 5


def report_stored(rows: list[tuple], steps: int) -> None:
    over = []
    for index, seed, tray, qpos, _, targets in rows:
        joint_move = np.abs(np.diff(qpos[:steps + 1, :6].astype(float), axis=0)).max(axis=1)
        action_move = np.abs(np.diff(targets[:steps + 1].astype(float), axis=0)).max(axis=1)
        still = joint_move < MOVE_THRESHOLD
        changing = action_move >= MOVE_THRESHOLD
        hidden = still & changing
        run = longest_run(hidden)
        length, first, last = run if run else (0, "none", "none")
        still_run = longest_run(still)
        descent = "never"
        if still_run:
            descent = next((k + 1 for k in range(still_run[2], steps) if changing[k]), "never")
        if still_run and still_run[0] > STILL_LIMIT:
            over.append((index, seed, still_run[0]))
        still_text = f"{still_run[0]} (first step {still_run[1]}, last step {still_run[2]})" if still_run else "none"
        print(f"episode {index} seed {seed} tray {tray}: longest still run {still_text}, longest hidden run {length} "
              f"(first step {first}, last step {last}), hidden steps {hidden.sum()}, stored descent proxy {descent}")
    print(f"{len(over)} of {len(rows)} episodes have a still run longer than {STILL_LIMIT} steps in the first {steps}: "
          f"{[f'episode {i} seed {sd} run {n}' for i, sd, n in over]}")


def trace_policy(rows: list[tuple], steps: int, checkpoint: Path) -> None:
    import mujoco

    from rll import policy_harness as h
    from rll.pipe_policy import PipePolicy
    from rll.run_folder import new_run_folder
    from rll.sort_expert import APPROACH_STEPS, CLOSE_STEPS, DESCEND_STEPS, HOVER_Z
    from rll.sort_harness import CAMERAS, server_command
    from rll.sort_scene import TRAYS, SortEnv

    for index, _, tray, *_ in rows:
        if tray not in TRAYS:
            raise ValueError(f"episode {index} has unknown tray {tray!r}")
    try:
        kind, rest = h.parse_policy(f"lerobot-cuda:{checkpoint}")
    except h.HarnessError as error:
        raise ValueError(str(error)) from error
    command = server_command(kind, rest, {})
    env = SortEnv()
    hand_site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    if hand_site < 0:
        raise RuntimeError("the sorting model has no gripperframe site")
    phases = ["approach"] * APPROACH_STEPS + ["descend"] * DESCEND_STEPS + ["close"] * CLOSE_STEPS
    folder = new_run_folder(Path("runs"), "early-trace")
    with ((folder / "trace.csv").open("x", newline="") as trace,
          (folder / "summary.txt").open("x") as summary,
          (folder / "output.txt").open("x") as output,
          PipePolicy(command) as policy):
        writer = csv.writer(trace)
        writer.writerow(["episode", "seed", "tray", "step", "expert_phase",
                         *(f"policy_action_{i}" for i in range(6)), *(f"stored_action_{i}" for i in range(6)),
                         "joint_gap_rad", "gripper_command", "hand_z_m"])
        for index, seed, tray, qpos, _, targets in rows:
            obs = env.reset(seed, tray=tray)
            policy.reset(seed)
            gaps, heights, grips = [], [], []
            for step in range(steps):
                view = {"joint_pos": obs["joint_pos"], "sentence": env.task,
                        "images": {camera: env.render(camera) for camera in CAMERAS}}
                action = policy(view)
                gap = float(np.abs(env.data.qpos[:6] - qpos[step, :6]).max())
                hand_z = float(env.data.site_xpos[hand_site, 2])
                grip = float(action[5])
                phase = phases[step] if step < len(phases) else "later"
                writer.writerow([index, seed, tray, step, phase, *action, *targets[step], gap, grip, hand_z])
                gaps.append(gap)
                heights.append(hand_z)
                grips.append(grip)
                obs = env.step(action)

            first_gap = next((step for step, gap in enumerate(gaps) if gap > 0.1), "never")
            descent = next((step for step, hand_z in enumerate(heights) if hand_z < HOVER_Z - 0.02), "never")
            gap_44 = f"{gaps[44]:.6f} rad" if steps > 44 else "unavailable"
            grip_samples = ", ".join(f"{step}={grips[step]:.6f}" if step < steps else f"{step}=unavailable"
                                     for step in (44, 84, 99))
            line = (f"episode {index} seed {seed} tray {tray}: first joint gap > 0.1 rad at step {first_gap}, "
                    f"joint gap at step 44 {gap_44}, descent start {descent}, gripper command at steps {grip_samples}")
            print(line, file=summary)
            print(line, file=output)
            print(line)
        print(f"wrote {folder}", file=output)
    print(f"wrote {folder}")


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


def main(argv=None) -> int:
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--episodes", default="0,100,200")
    parser.add_argument("--part", choices=("a", "b"), required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path)
    try:
        args = parser.parse_args(argv)
        if args.steps < 1:
            raise ValueError("--steps must be at least 1")
        if args.part == "b":
            if args.checkpoint is None:
                raise ValueError("--part b requires --checkpoint")
            config = args.checkpoint / "config.json"
            if not config.is_file():
                raise ValueError(f"{args.checkpoint} has no config.json: it is not a pretrained_model folder")
            if not isinstance(json.loads(config.read_text()), dict):
                raise ValueError(f"{config} must contain a JSON object")
        if args.episodes == "all":
            wanted = list(range(len(json.loads((args.demos / "tasks.json").read_text())["episodes"])))
        else:
            wanted = [int(x) for x in args.episodes.split(",")]
        if min(wanted) < 0:
            raise ValueError("episode indices must be nonnegative")
        rows = read_episodes(args.demos, wanted)
        needed = args.steps + (args.part == "a")
        for index, _, _, qpos, _, targets in rows:
            if qpos.ndim != 2 or qpos.shape[1] < 6 or targets.ndim != 2 or targets.shape[1] != 6:
                raise ValueError(f"episode {index} needs six joint positions and six action targets per step")
            if min(len(qpos), len(targets)) < needed:
                raise ValueError(f"episode {index} needs at least {needed} stored rows for {args.steps} steps")
            for values in (qpos[:needed, :6], targets[:needed]):
                if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
                    raise ValueError(f"episode {index} has nonnumeric or nonfinite joint positions or action targets")
        if args.part == "a":
            report_stored(rows, args.steps)
        else:
            trace_policy(rows, args.steps, args.checkpoint)
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError, EOFError,
            BadZipFile, UnpicklingError, RuntimeError) as error:
        detail = " ".join(str(error).splitlines())
        print(f"FAIL: {type(error).__name__}: {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
