"""Find the earliest requested demo state from which a policy finishes sorting.

Start zero uses the ordinary scene reset. Later starts restore the recorded
positions and velocities once. The sorted step uses the demonstration's time
index, and joint distance compares only time indices present in both runs.

Exit status: 1 after a finished run and 1 after a failed one, like the other diagnoses that cannot pass (the README cites it as
"exit 1 by design"); --help exits 0. A finished run prints its result table and writes the result folder; a failed run prints one
line starting with FAIL:. Read the FAIL line, not the exit code, to tell them apart.

    env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/closed_loop_from_state.py --checkpoint runs/20261212T113513Z-sort-memorize-reactive-train/sort_memorize_reactive-train/checkpoints/last/pretrained_model --demos runs/20261212T112022Z-sort-demos --episodes 0,2,4 --starts 0,20,40,60,80,100 --device cpu

Needs a checkpoint fed both cameras (front and wrist): it calls `_need_both_cameras`, so a front-only checkpoint such as run H
(VQ-BeT) is refused here. Only `rll.sort_harness score --one-camera front` scores one-camera checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tokenize
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import mujoco
import numpy as np
from teleop_il.evaluation import HoldPolicy, RandomPolicy

from rll import sort_harness
from rll.gate import null_verdict
from rll.pipe_policy import PipePolicy, PolicyServerError
from rll.policy_harness import TRAINING_SEED_LIMIT, HarnessError, parse_policy
from rll.run_folder import new_run_folder
from rll.sort_scene import TRAYS, SortEnv, sentence_for

DIAGNOSIS = "DIAGNOSIS: not a score"
EXECUTION = {"n_action_steps": 50}
TRAY_BY_SENTENCE = {sentence_for(tray): tray for tray in TRAYS}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


@dataclass(frozen=True)
class Demo:
    episode: int
    seed: int
    tray: str
    qpos: np.ndarray
    qvel: np.ndarray


def _indices(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",")]
    if any(not item.isascii() or not item.isdecimal() for item in items):
        raise argparse.ArgumentTypeError("expected a comma-separated list of non-negative integers")
    return [int(item) for item in items]


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{path}: {error}") from error


def _read_demos(folder: Path, episodes: list[int], starts: list[int], env) -> list[Demo]:
    manifest = _read_json(folder / "tasks.json")
    listed = manifest.get("episodes") if isinstance(manifest, dict) else None
    if not isinstance(listed, list):
        raise HarnessError("tasks.json must contain an episodes list")

    demos = []
    for episode in episodes:
        if episode >= len(listed) or not isinstance(listed[episode], dict):
            raise ValueError(f"tasks.json has no valid entry for episode {episode}")
        entry = listed[episode]
        seed, sentence, filename = entry.get("seed"), entry.get("sentence"), entry.get("file")
        if type(seed) is not int or not 0 <= seed < TRAINING_SEED_LIMIT:
            raise ValueError(f"episode {episode} must have an integer seed below {TRAINING_SEED_LIMIT} and at least zero")
        if not isinstance(sentence, str) or sentence not in TRAY_BY_SENTENCE:
            raise ValueError(f"episode {episode} has no valid sorting sentence")
        if not isinstance(filename, str) or not filename or Path(filename).name != filename or filename == "..":
            raise ValueError(f"episode {episode} has no valid dataset filename")
        path = folder / "dataset" / filename
        try:
            archive = path.read_bytes()
            if hashlib.sha256(archive).hexdigest() != entry.get("sha256"):
                raise ValueError("archive sha256 does not match tasks.json")
            with np.load(BytesIO(archive), allow_pickle=False) as arrays:
                stored_seed = arrays["seed"]
                if stored_seed.ndim != 0 or stored_seed.dtype.kind not in "iu" or int(stored_seed) != seed:
                    raise ValueError(f"archive seed does not match tasks.json seed {seed}")
                qpos, qvel = arrays["qpos"], arrays["qvel"]
            for name, states in (("qpos", qpos), ("qvel", qvel)):
                expected = getattr(env.data, name).shape
                if states.ndim != 2 or states.shape[1:] != expected:
                    raise ValueError(f"{name} must have shape (steps, {expected[0]})")
                if states.dtype.kind not in "fiu" or not np.isfinite(states).all():
                    raise ValueError(f"{name} must contain finite real numbers")
            if len(qpos) != len(qvel):
                raise ValueError("qpos and qvel have different step counts")
        except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile, ZlibError, OverflowError, RuntimeError,
                IndexError, tokenize.TokenError) as error:
            raise ValueError(f"{path}: {error}") from error
        if max(starts) >= len(qpos):
            raise ValueError(f"episode {episode} has {len(qpos)} stored states, so start {max(starts)} is out of range")
        demos.append(Demo(episode, seed, TRAY_BY_SENTENCE[sentence], qpos, qvel))
    return demos


class DemoStart:
    """Restore a demo state and track joint distance inside the harness episode."""

    def __init__(self, env, demo: Demo, start: int):
        self.env = env
        self.demo = demo
        self.start = start
        self.index = start
        self.max_joint_distance = 0.0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, seed, tray):
        obs = self.env.reset(seed, tray=tray)
        if self.start:
            self.env.data.qpos[:] = self.demo.qpos[self.start]
            self.env.data.qvel[:] = self.demo.qvel[self.start]
            mujoco.mj_forward(self.env.model, self.env.data)
            obs = self.env._obs()
        self._compare_joints()
        return obs

    def step(self, action):
        obs = self.env.step(action)
        self.index += 1
        self._compare_joints()
        return obs

    def _compare_joints(self):
        if self.index < len(self.demo.qpos):
            gap = np.abs(self.env.data.qpos[:6] - self.demo.qpos[self.index, :6]).max()
            self.max_joint_distance = max(self.max_joint_distance, float(gap))


def _episodes(env, policy, demos, starts, max_steps):
    rows = []
    for demo in demos:
        for start in starts:
            replay = DemoStart(env, demo, start)
            success, ended, calls = sort_harness.run_episode(replay, policy, demo.seed, demo.tray, max_steps=max_steps)
            rows.append({"episode": demo.episode, "seed": demo.seed, "tray": demo.tray, "start": start,
                         "success": success, "sorted_step": start + len(calls) if success else None,
                         "ended": ended, "steps": len(calls), "max_joint_distance": replay.max_joint_distance})
    return rows


def _write_result(runs_dir, args, demos, rows, checks):
    problems = null_verdict(checks["n"], checks["do_nothing"], checks["random"])
    first_starts = {demo.episode: min((row["start"] for row in rows
                                     if row["episode"] == demo.episode and row["success"]), default=None)
                    for demo in demos}
    result = {"diagnosis": DIAGNOSIS, "checkpoint": args.checkpoint, "policy": args.policy or "checkpoint",
              "demos": args.demos, "device": args.device, "max_steps": args.max_steps,
              "execution": EXECUTION if args.checkpoint else {}, "rows": rows, "first_successful_start": first_starts,
              "null_checks": checks, "null_problems": problems}
    lines = [DIAGNOSIS, "episode | seed | tray asked | start | sorted | sorted step (demo index) | tray ended | max joint distance (rad)"]
    for row in rows:
        sorted_text = "yes" if row["success"] else "no"
        step = "-" if row["sorted_step"] is None else row["sorted_step"]
        lines.append(f"{row['episode']} | {row['seed']} | {row['tray']} | {row['start']} | {sorted_text} | "
                     f"{step} | {row['ended']} | {row['max_joint_distance']:.6f}")
    for episode, start in first_starts.items():
        lines.append(f"Episode {episode} first successful start: {start if start is not None else 'none'}")
    lines.append(f"Null checks: do-nothing {checks['do_nothing']}/{checks['n']}, random {checks['random']}/{checks['n']}")
    lines.extend(f"Null check failed: {problem}" for problem in problems)
    output = "\n".join(lines) + "\n"
    folder = new_run_folder(runs_dir, "closed-loop-from-state")
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (folder / "output.txt").write_text(output, encoding="utf-8")
    print(output, end="")
    print(f"Written to {folder}")


def main(argv=None, *, runs_dir=Path("runs"), env_factory=SortEnv) -> int:
    parser = Parser(description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    policy_group = parser.add_mutually_exclusive_group(required=True)
    policy_group.add_argument("--checkpoint")
    policy_group.add_argument("--policy", choices=["do-nothing"])
    parser.add_argument("--demos", required=True)
    parser.add_argument("--episodes", type=_indices, required=True)
    parser.add_argument("--starts", type=_indices, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="checkpoint device (default: %(default)s)")
    parser.add_argument("--max-steps", type=int, default=300)
    try:
        args = parser.parse_args(argv)
        if args.max_steps < 1:
            raise ValueError("--max-steps must be at least 1")
        command = None
        if args.checkpoint is not None:
            kind = "lerobot-cuda" if args.device == "cuda" else "lerobot"
            kind, checkpoint = parse_policy(f"{kind}:{args.checkpoint}")
            config = Path(checkpoint) / "config.json"
            settings = _read_json(config)
            policy_type = settings.get("type") if isinstance(settings, dict) else None
            if not isinstance(policy_type, str) or not policy_type.strip():
                raise ValueError(f"{config} must name a policy type")
            required_steps = EXECUTION["n_action_steps"]
            chunk_size = settings.get("chunk_size", required_steps)
            if type(chunk_size) is not int or chunk_size < required_steps:
                raise ValueError(f"{config} must support a chunk of at least {required_steps} actions")
            command = sort_harness.server_command(kind, checkpoint, EXECUTION)

        env = env_factory()
        demos = _read_demos(Path(args.demos), args.episodes, args.starts, env)
        hold_rows = _episodes(env, HoldPolicy(), demos, args.starts, args.max_steps)
        random_rows = _episodes(env, RandomPolicy(*env.action_bounds), demos, args.starts, args.max_steps)
        checks = {"n": len(hold_rows), "do_nothing": sum(row["success"] for row in hold_rows),
                  "random": sum(row["success"] for row in random_rows)}
        rows = hold_rows
        if command is not None:
            with PipePolicy(command) as policy:
                policy.reset(demos[0].seed)
                sort_harness._need_both_cameras(policy.last_reply.get("cameras"))
                rows = _episodes(env, policy, demos, args.starts, args.max_steps)
        _write_result(runs_dir, args, demos, rows, checks)
    except (OSError, ValueError, RuntimeError, HarnessError, PolicyServerError) as error:
        print("FAIL: " + " ".join(str(error).splitlines()))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
