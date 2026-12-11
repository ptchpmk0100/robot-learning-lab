"""`python -m rll.policy_harness score --policy NAME ...`: closed-loop scoring of policies that see a camera image, the joint
state and a sentence (S1/A2). One cell is one policy on one task (lift or place), one paraphrase of its sentence and one
scene (a stress condition), over a seed block. Success is read from MuJoCo state, never from the policy's output.

Policies: `do-nothing`, `random`, `expert` (the scripted expert of the task, a reference row), `lerobot:CHECKPOINT_DIR` (a
LeRobot policy on CPU), `lerobot-cuda:CHECKPOINT_DIR` (the same policy on CUDA, both run in `tools/lerobot_check` through a
pipe because LeRobot needs numpy<2.3) and `pipe:COMMAND` (any server
that speaks `rll.policy_wire`). Seeds: `--seeds dev` (development v2, 40000-40099, the default) or `--seeds held-out`
(held-out v2, 30000-30099), which needs `--checkpoint LABEL`, is recorded in the result, and runs the null checks on the
held-out seeds too. `--seeds list:S1,S2,...` replays chosen TRAINING seeds (all below 10000) to diagnose a policy; the
result says `diagnosis: true`, is not a score, and the table tools refuse it. The null checks (do-nothing 0 of 100, random at most 2 of 100) run on every (task, scene) asked for and
their counts are printed; the command exits 1 if they fail, a low score is a measurement. Writes a new folder under runs/
with result.json, table.txt and, for `--video SEED`, videos.json and the clips. The clips show what the policy camera sees,
enlarged three times."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from teleop_il.evaluation import MAX_STEPS, HoldPolicy, RandomPolicy, wilson_interval
from teleop_il.expert import ExpertPolicy

from rll.condition import (
    DELAY,
    HEAVY_SLIPPERY,
    NOISE,
    PUSH,
    SIZE,
    STANDARD,
    START_POSE,
    TURNED,
)
from rll.condition_env import ConditionEnv
from rll.gate import null_counts, null_verdict
from rll.pipe_policy import PipePolicy, PolicyServerError
from rll.place import PlaceEnv
from rll.place_expert import PlaceExpert
from rll.run_folder import new_run_folder
from rll.seeds import ACT_HORIZON_TUNE_SEEDS, DEV_V2, HELD_OUT_V2
from rll.tasks import TASKS

os.environ.setdefault("MUJOCO_GL", "egl")               # images are rendered offscreen

REPO = Path(__file__).resolve().parents[2]
SEED_BLOCKS = {"dev": DEV_V2, "held-out": HELD_OUT_V2, "horizon-tune": ACT_HORIZON_TUNE_SEEDS}
SCENES = {c.name: c for c in (STANDARD, TURNED, SIZE, HEAVY_SLIPPERY, START_POSE, PUSH, NOISE, DELAY)}
BUILT_IN = ("do-nothing", "random", "expert")
SEED_LIST = "list:"
TRAINING_SEED_LIMIT = 10_000          # demos and training are below it; every held-out and development block is above
VIDEO_SCALE = 3
VIDEO_FPS = 20
MAX_VIDEO_SEEDS = 10


class HarnessError(Exception):
    """A request the harness refuses; the message is what the command prints after FAIL."""


@dataclass(frozen=True)
class VideoSpec:
    seeds: frozenset[int]
    folder: Path
    prefix: str          # makes the clip names of one cell unique within the run


@dataclass
class CellResult:
    task: str
    paraphrase: int
    sentence: str
    scene: str
    seeds: tuple[int, ...]
    per_seed: tuple[bool, ...]
    latency_p50_ms: float
    latency_p95_ms: float
    latency_calls: int
    policy: str = ""
    clips: list[dict] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.per_seed)

    @property
    def successes(self) -> int:
        return sum(self.per_seed)

    @property
    def ci(self) -> tuple[float, float]:
        return wilson_interval(self.successes, self.n)

    @property
    def failed_seeds(self) -> list[int]:
        return [int(s) for s, ok in zip(self.seeds, self.per_seed) if not ok]

    def as_json(self) -> dict:
        return {"policy": self.policy, "task": self.task, "paraphrase": self.paraphrase, "sentence": self.sentence,
                "scene": self.scene, "n": self.n, "successes": self.successes, "ci": list(self.ci),
                "failed_seeds": self.failed_seeds,
                "latency_ms": {"p50": self.latency_p50_ms, "p95": self.latency_p95_ms, "calls": self.latency_calls}}

    def as_row(self) -> tuple[str, ...]:
        return (self.policy, self.task, str(self.paraphrase), self.scene, f"{self.successes}/{self.n}",
                f"{self.ci[0]:.2f}-{self.ci[1]:.2f}", f"{self.latency_p50_ms:.2f}", f"{self.latency_p95_ms:.2f}")


def check_cell(task: str, paraphrase: int, scene: str) -> str:
    """Refuse a cell that cannot exist, by name; returns the sentence of the cell."""
    if task not in TASKS:
        raise HarnessError(f"no task named {task!r}; choose from {', '.join(TASKS)}")
    sentences = TASKS[task].sentences
    if not 0 <= paraphrase < len(sentences):
        raise HarnessError(f"{task} has no paraphrase {paraphrase}; it has {len(sentences)} (0 to {len(sentences) - 1})")
    if task == "place" and scene != "standard":
        raise HarnessError("place runs only the standard scene (the place environment has no stress conditions)")
    if scene not in SCENES:
        raise HarnessError(f"no scene named {scene!r}; choose from {', '.join(SCENES)}")
    return sentences[paraphrase]


def make_env(task: str, scene: str):
    check_cell(task, 0, scene)
    return PlaceEnv() if task == "place" else ConditionEnv(SCENES[scene])


def _encode_video(frames: list[np.ndarray], path: Path, scale: int = VIDEO_SCALE) -> None:
    big = np.repeat(np.repeat(np.stack(frames), scale, axis=1), scale, axis=2)
    h, w = big.shape[1:3]
    proc = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", str(VIDEO_FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)],
                          input=big.tobytes(), capture_output=True, check=False)
    if proc.returncode != 0:
        raise HarnessError(f"ffmpeg failed (exit {proc.returncode}): {proc.stderr.decode(errors='replace')[:200]}")


def score_cell(policy, task: str, paraphrase: int, scene: str, seeds, *, env=None, max_steps: int = MAX_STEPS,
               video: VideoSpec | None = None) -> CellResult:
    """Run `policy` (callable obs -> 6 joint targets, optional reset(); `needs_image` asks for the policy camera image) once
    per seed. The observation is the environment's plus `sentence` and, if asked for, `image`. Success is read from the
    environment's simulator state."""
    sentence = check_cell(task, paraphrase, scene)
    env = make_env(task, scene) if env is None else env
    seeds = tuple(int(s) for s in seeds)
    wants_image = bool(getattr(policy, "needs_image", False))
    outcomes, call_ms, clips = [], [], []
    for seed in seeds:
        record = video is not None and seed in video.seeds
        obs = env.reset(seed)
        if isinstance(policy, PipePolicy):
            policy.reset(seed)
        elif hasattr(policy, "reset"):
            policy.reset()
        frames, steps = [], 0
        for _ in range(max_steps):
            view = {**obs, "sentence": sentence}
            image = env.render() if (wants_image or record) else None
            if wants_image:
                view["image"] = image
            if record:
                frames.append(image)
            started = time.perf_counter()
            action = policy(view)
            call_ms.append((time.perf_counter() - started) * 1000.0)
            obs = env.step(action)
            steps += 1
            if env.success():
                break
        outcomes.append(bool(env.success()))
        if record:
            frames.append(env.render())
            name = f"{video.prefix}_seed{seed}.mp4"
            _encode_video(frames, video.folder / name)
            clips.append({"file": f"videos/{name}", "seed": seed, "label": "success" if outcomes[-1] else "failure",
                          "frames": len(frames), "steps": steps, "task": task, "paraphrase": paraphrase, "scene": scene})
    ms = np.asarray(call_ms) if call_ms else np.zeros(1)
    return CellResult(task, paraphrase, sentence, scene, seeds, tuple(outcomes), float(np.percentile(ms, 50)),
                      float(np.percentile(ms, 95)), len(call_ms), clips=clips)


def parse_policy(spec: str) -> tuple[str, str]:
    """(kind, rest) of a policy name: a built-in is (name, ""), `lerobot:DIR` and `pipe:COMMAND` carry their argument.
    Refuses a name it cannot use, so a bad name is a FAIL line before anything runs."""
    if spec in BUILT_IN:
        return spec, ""
    kind, _, rest = spec.partition(":")
    if kind in ("lerobot", "lerobot-cuda") and rest:
        if not Path(rest).is_dir():
            raise HarnessError(f"no checkpoint folder {rest!r}")
        return kind, rest
    if kind == "pipe":
        try:
            words = shlex.split(rest)
        except ValueError as err:
            raise HarnessError(f"the command in {spec!r} cannot be split into a command: {err}") from err
        if not words:
            raise HarnessError("no command after 'pipe:'")
        return kind, rest
    raise HarnessError(f"unknown policy {spec!r}; use do-nothing, random, expert, lerobot:CHECKPOINT_DIR, "
                       "lerobot-cuda:CHECKPOINT_DIR or pipe:COMMAND")


def parse_seed_list(spec: str) -> tuple[int, ...]:
    """The training seeds of `list:S1,S2,...`, in the order given."""
    seeds: list[int] = []
    for item in spec.removeprefix(SEED_LIST).split(","):
        if not re.fullmatch(r"[0-9]+", item):                 # int() would also take '+5', '1_000' and other digits
            raise HarnessError(f"--seeds {SEED_LIST}S1,S2,... wants whole numbers of 0 or more, got {item[:20]!r}")
        digits = item.lstrip("0") or "0"                      # length first: int() refuses very long strings
        if len(digits) >= len(str(TRAINING_SEED_LIMIT)):
            raise HarnessError(f"--seeds {SEED_LIST} takes training seeds only, below {TRAINING_SEED_LIMIT}, "
                               f"got {digits[:20]}")
        if int(digits) in seeds:
            raise HarnessError(f"--seeds {SEED_LIST} names seed {int(digits)} twice")
        seeds.append(int(digits))
    return tuple(seeds)


def _server_command(kind: str, rest: str, *, n_action_steps: int | None = None,
                    temporal_ensemble: float | None = None) -> list[str]:
    if kind == "pipe":
        return shlex.split(rest)
    device = "cuda" if kind == "lerobot-cuda" else "cpu"
    command = ["env", "-u", "PYTHONPATH", "uv", "run", "--project", str(REPO / "tools" / "lerobot_check"), "python",
               str(REPO / "tools" / "lerobot_policy_server.py"), "--checkpoint", str(Path(rest).resolve()),
               "--device", device]
    if n_action_steps is not None:
        command += ["--n-action-steps", str(n_action_steps)]
    if temporal_ensemble is not None:
        command += ["--temporal-ensemble", repr(temporal_ensemble)]
    return command


class _Policies:
    """The policies of a run, by the name given on the command line. A server is started once and shared by its cells."""

    def __init__(self, execution: dict | None = None) -> None:
        self._servers: dict[str, PipePolicy] = {}
        self._execution = execution or {}

    def get(self, spec: str, task: str, env):
        kind, rest = parse_policy(spec)
        if kind == "do-nothing":
            return HoldPolicy()
        if kind == "random":
            return RandomPolicy(*env.action_bounds, seed=0)
        if kind == "expert":
            return PlaceExpert() if task == "place" else ExpertPolicy()
        if spec not in self._servers:
            self._servers[spec] = PipePolicy(_server_command(kind, rest, **self._execution))
        return self._servers[spec]

    def close(self) -> None:
        for server in self._servers.values():
            server.close()


def _table(rows: list[CellResult], null_checks: list[dict], problems: list[str]) -> str:
    lines = [("policy", "task", "para", "scene", "success", "95% CI", "p50 ms", "p95 ms"), *[r.as_row() for r in rows]]
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    text = "\n".join("  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip() for line in lines)
    for c in null_checks:
        text += f"\nnull {c['task']}/{c['scene']}: do-nothing {c['do_nothing']}/{c['n']}, random {c['random']}/{c['n']}"
    return text + "\nnull checks: " + ("pass" if not problems else "FAIL: " + "; ".join(problems))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rll.policy_harness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="score policies on tasks, sentences and scenes", allow_abbrev=False)
    score.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    score.add_argument("--policy", action="append", default=[],
                       help="repeatable: do-nothing, random, expert, lerobot:DIR, lerobot-cuda:DIR, pipe:COMMAND")
    score.add_argument("--task", action="append", default=[], help="lift or place, repeatable (default: both)")
    score.add_argument("--paraphrase", action="append", default=[], help="0, 1, 2 or all, repeatable (default: 0)")
    score.add_argument("--scene", action="append", default=[], help="a stress condition, repeatable (default: standard)")
    score.add_argument("--seeds", default="dev", help="dev (default), held-out, horizon-tune (choosing execution options only), or "
                            "list:S1,S2,... (training seeds below 10000, a diagnosis and not a score)")
    score.add_argument("--checkpoint", default=None, help="the name of the checkpoint a held-out score belongs to")
    score.add_argument("--video", default="", help="comma-separated seeds to record for every cell")
    score.add_argument("--n-action-steps", type=int, default=None,
                       help="lerobot policies only: actions executed per prediction (default: the checkpoint's own)")
    score.add_argument("--temporal-ensemble", type=float, default=None,
                       help="lerobot policies only: ACT temporal ensemble coefficient (one action executed per prediction)")
    return parser


def _int(text: str, flag: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise HarnessError(f"{flag} wants a whole number, got {text!r}") from None


@dataclass(frozen=True)
class Plan:
    policies: list[str]
    cells: list[tuple[str, int, str]]
    seeds: tuple[int, ...]
    video_seeds: frozenset[int]
    execution: dict | None = None
    diagnosis: bool = False


def _plan(args, seed_blocks) -> Plan:
    """Everything that can be refused is refused here, before a policy starts or a folder is made."""
    if not args.policy:
        raise HarnessError("--policy is needed (do-nothing, random, expert, lerobot:CHECKPOINT_DIR, "
                           "lerobot-cuda:CHECKPOINT_DIR or pipe:COMMAND)")
    for spec in args.policy:
        parse_policy(spec)
    diagnosis = args.seeds.startswith(SEED_LIST)
    if not diagnosis and args.seeds not in seed_blocks:
        raise HarnessError(f"unknown seed block {args.seeds!r}; choose from {', '.join(seed_blocks)} or {SEED_LIST}S1,S2,...")
    if args.seeds == "held-out" and not args.checkpoint:
        raise HarnessError("held-out seeds need --checkpoint LABEL: they are scored once per chosen configuration, at a named checkpoint")
    seeds = parse_seed_list(args.seeds) if diagnosis else tuple(seed_blocks[args.seeds])
    tasks = args.task or list(TASKS)
    for task in tasks:
        check_cell(task, 0, "standard")
    cells = []
    for task in tasks:
        wanted = []
        for item in args.paraphrase or ["0"]:
            wanted += list(range(len(TASKS[task].sentences))) if item == "all" else [_int(item, "--paraphrase")]
        cells += [(task, p, scene) for p in wanted for scene in args.scene or ["standard"]]
    cells = list(dict.fromkeys(cells))
    for cell in cells:
        check_cell(*cell)
    video_seeds = parse_video_seeds(args.video, seeds)
    execution = execution_options(args.n_action_steps, args.temporal_ensemble, args.policy)
    return Plan(list(args.policy), cells, seeds, video_seeds, execution, diagnosis)


def parse_video_seeds(text: str, seeds) -> frozenset[int]:
    video_seeds = frozenset(_int(v, "--video") for v in text.split(",") if v.strip())
    if len(video_seeds) > MAX_VIDEO_SEEDS:
        raise HarnessError(f"at most {MAX_VIDEO_SEEDS} video seeds")
    stray = sorted(video_seeds - set(seeds))
    if stray:
        raise HarnessError(f"video seed {stray[0]} is not among the scored seeds ({seeds[0]} to {seeds[-1]})")
    if video_seeds and shutil.which("ffmpeg") is None:
        raise HarnessError("ffmpeg is not on PATH, so no video can be written")
    return video_seeds


def execution_options(n_action_steps: int | None, temporal_ensemble: float | None, policies: list[str]) -> dict | None:
    execution = {k: v for k, v in (("n_action_steps", n_action_steps), ("temporal_ensemble", temporal_ensemble))
                 if v is not None}
    if len(execution) > 1:
        raise HarnessError("--n-action-steps and --temporal-ensemble cannot be used together (an ensemble executes 1 step)")
    if execution:
        if n_action_steps is not None and n_action_steps < 1:
            raise HarnessError("--n-action-steps wants a whole number of at least 1")
        if temporal_ensemble is not None and not math.isfinite(temporal_ensemble):
            raise HarnessError("--temporal-ensemble must be a finite number")
        other = [spec for spec in policies if parse_policy(spec)[0] not in ("lerobot", "lerobot-cuda")]
        if other:
            raise HarnessError(f"--n-action-steps and --temporal-ensemble apply to lerobot checkpoints only, not {other[0]!r}")
    return execution or None


def _run_null_checks(plan: Plan, env_factory) -> tuple[list[dict], list[str]]:
    checks, problems = [], []
    n = len(plan.seeds)
    for task, scene in dict.fromkeys((t, s) for t, _, s in plan.cells):
        hold, rand = null_counts(env_factory(task, scene), plan.seeds)
        checks.append({"task": task, "scene": scene, "n": n, "do_nothing": hold, "random": rand})
        problems += [f"{task}/{scene}: {p}" for p in null_verdict(n, hold, rand)]
    return checks, problems


def _score_all(plan: Plan, env_factory, staging: Path) -> list[CellResult]:
    policies, results = _Policies(plan.execution), []
    try:
        for index, spec in enumerate(plan.policies):
            for task, paraphrase, scene in plan.cells:
                env = env_factory(task, scene)
                video = VideoSpec(plan.video_seeds, staging / "videos", f"policy{index}_{task}_p{paraphrase}_{scene}") \
                    if plan.video_seeds else None
                cell = score_cell(policies.get(spec, task, env), task, paraphrase, scene, plan.seeds, env=env, video=video)
                cell.policy = spec
                for clip in cell.clips:
                    clip["policy"] = spec
                results.append(cell)
    finally:
        policies.close()
    return results


def _run(args, argv, seed_blocks, env_factory) -> int:
    started = time.time()
    plan = _plan(args, seed_blocks)
    staging = Path(tempfile.mkdtemp(prefix="policy-harness-"))
    (staging / "videos").mkdir()
    try:
        null_checks, problems = _run_null_checks(plan, env_factory)
        results = _score_all(plan, env_factory, staging)
        table = _table(results, null_checks, problems)
        if plan.diagnosis:
            table += f"\ndiagnosis: training seeds {', '.join(map(str, plan.seeds))}; not a score"
        folder = new_run_folder(Path(args.runs_dir), "policy-harness")
        if plan.video_seeds:
            shutil.copytree(staging / "videos", folder / "videos", dirs_exist_ok=True)
            (folder / "videos.json").write_text(json.dumps(
                {"note": "each clip shows the policy camera view (96x128) enlarged 3 times, 20 frames per second; the label is the "
                         "simulator's success flag at the end of the episode",
                 "clips": [c for r in results for c in r.clips]}, indent=2) + "\n")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    passed = not problems
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps({
        "command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.policy_harness",
                    *(argv if argv is not None else sys.argv[1:])],
        "seed_block": "list" if plan.diagnosis else args.seeds, "checkpoint": args.checkpoint,
        "seeds": [plan.seeds[0], plan.seeds[-1]],
        **({"diagnosis": True, "seed_list": list(plan.seeds)} if plan.diagnosis else {}),
        "n": len(plan.seeds), "seconds": time.time() - started, "policies": plan.policies,
        "cells": [r.as_json() for r in results], "null_checks": null_checks, "null_problems": problems,
        "passed": passed, **({"execution": plan.execution} if plan.execution else {})}, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if passed else 'FAIL'}: {folder}")
    return 0 if passed else 1


def main(argv=None, *, seed_blocks=SEED_BLOCKS, env_factory=make_env) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args, argv, seed_blocks, env_factory)
    except (HarnessError, PolicyServerError) as err:
        print(f"FAIL: {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
