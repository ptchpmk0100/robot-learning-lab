"""Score the same development seeds on each sorting condition.

Use score --policy SPEC --tray TRAY --seeds dev, with repeatable --condition
to select rows. Use check-expert --tray TRAY to check the reactive expert
on tune seeds with the 10 mm shift. Both write table.txt and result.json
in a fresh run folder. Use check RESULT.json to validate a saved score.

Needs a checkpoint fed both cameras (front and wrist): it calls `_need_both_cameras`, so a front-only checkpoint such as run H
(VQ-BeT) is refused here. Only `rll.sort_harness score --one-camera front` scores one-camera checkpoints.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from teleop_il.evaluation import HoldPolicy, RandomPolicy

from rll import sort_harness
from rll.gate import null_verdict
from rll.pipe_policy import PolicyServerError
from rll.policy_harness import HarnessError, parse_policy
from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEV_SEEDS, SORT_TUNE_SEEDS
from rll.sort_expert import SortExpert
from rll.sort_scene import (
    _WALL_HALF_THICKNESS,
    CAMERAS,
    CUBE_HALF,
    OBJECTS,
    SOURCE_TRAY,
    TARGET_OBJECT,
    TRAYS,
    SortEnv,
)

CONDITIONS = ("none", "cube-shift-10mm", "camera-noise", "distractors-moved")
MOVED_OBJECTS = ("red cube", "yellow cylinder", "orange cup")
CUBE_SHIFT = 0.010
DISTRACTOR_MIN_MOVE = 0.010
CAMERA_SIGMA = 5.0
EXPERT_MIN_PERCENT = 80
SOURCE_CENTER = np.array(SOURCE_TRAY.center_xy)
SOURCE_INNER = np.array(SOURCE_TRAY.half_xy) - _WALL_HALF_THICKNESS
RADII = {obj.name: obj.footprint_radius for obj in OBJECTS}
RADII[TARGET_OBJECT] = math.hypot(CUBE_HALF, CUBE_HALF)
PLACEMENT_DRAWS = 256


class RobustSortEnv:
    """Apply one condition around SortEnv; steps and the success rule come from SortEnv."""

    def __init__(self, env: SortEnv, condition: str) -> None:
        self.env = env
        self.condition = condition

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, seed: int, tray: str | None = None) -> dict:
        obs = self.env.reset(seed, tray=tray)
        if self.condition == "cube-shift-10mm":
            rng = np.random.default_rng(np.random.SeedSequence([seed, 0xD110]))
            self._shift_cube(rng)
            return self.env._obs()
        if self.condition == "distractors-moved":
            rng = np.random.default_rng(np.random.SeedSequence([seed, 0xD111]))
            for name in MOVED_OBJECTS:
                self._move_distractor(name, rng)
            return self.env._obs()
        if self.condition == "camera-noise":
            streams = np.random.SeedSequence([seed, 0xD112]).spawn(len(CAMERAS))
            self._image_rng = dict(zip(CAMERAS, map(np.random.default_rng, streams)))
        return obs

    def render(self, camera: str = "front", **kwargs) -> np.ndarray:
        image = self.env.render(camera, **kwargs)
        if self.condition == "camera-noise":
            noise = self._image_rng[camera].normal(0, CAMERA_SIGMA, image.shape)
            return np.clip(np.rint(image + noise), 0, 255).astype(np.uint8)
        return image

    def _place(self, name: str, candidates) -> None:
        geom = self.env.model.geom("cube" if name == TARGET_OBJECT else name).id
        floor = self.env.model.geom("source_floor").id
        address = self.env._objects[name]
        xy = self.env.data.qpos[address:address + 2]
        original = xy.copy()
        for candidate in candidates:
            xy[:] = candidate
            mujoco.mj_forward(self.env.model, self.env.data)
            contacts = self.env.data.contact[:self.env.data.ncon]
            if all(geom not in (c.geom1, c.geom2) or floor in (c.geom1, c.geom2) for c in contacts):
                return
        xy[:] = original
        mujoco.mj_forward(self.env.model, self.env.data)
        raise HarnessError(f"{self.condition}: no collision-free start found for {name}")

    def _shift_cube(self, rng) -> None:
        start = self.env.object_pose(TARGET_OBJECT)[:2]
        angles = rng.uniform(0, math.tau, size=PLACEMENT_DRAWS)
        candidates = start + CUBE_SHIFT * np.column_stack((np.cos(angles), np.sin(angles)))
        # The reset cube is axis-aligned. Check its sides against the inner wall faces.
        fits = np.all(np.abs(candidates - SOURCE_CENTER) + CUBE_HALF < SOURCE_INNER, axis=1)
        self._place(TARGET_OBJECT, candidates[fits])

    def _move_distractor(self, name: str, rng) -> None:
        radius = RADII[name]
        start = self.env.object_pose(name)[:2]
        half = SOURCE_INNER - radius
        candidates = rng.uniform(SOURCE_CENTER - half, SOURCE_CENTER + half, size=(PLACEMENT_DRAWS, 2))
        fits = np.linalg.norm(candidates - start, axis=1) >= DISTRACTOR_MIN_MOVE
        for other, other_radius in RADII.items():
            if other != name:
                distance = np.linalg.norm(candidates - self.env.object_pose(other)[:2], axis=1)
                fits &= distance > radius + other_radius
        self._place(name, candidates[fits])


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise HarnessError(message)


def _parser() -> argparse.ArgumentParser:
    parser = Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", allow_abbrev=False)
    score.add_argument("--policy", required=True, help="do-nothing, random, lerobot:DIR or pipe:COMMAND")
    score.add_argument("--tray", required=True, choices=TRAYS)
    score.add_argument("--seeds", required=True, choices=("dev",))
    score.add_argument("--condition", action="append", choices=CONDITIONS, help="repeat to select rows (default: all)")
    expert = sub.add_parser("check-expert", allow_abbrev=False, help="check the shifted-cube expert on tune seeds")
    expert.add_argument("--tray", choices=TRAYS, default="left", help="tray to check (default: left)")
    for command in (score, expert):
        command.add_argument("--runs-dir", type=Path, default=Path("runs"))
    check = sub.add_parser("check", allow_abbrev=False, help="verify a saved result.json")
    check.add_argument("result", type=Path)
    return parser


def _policy(kind, rest, env):
    if kind == "do-nothing":
        return HoldPolicy()
    if kind == "random":
        return RandomPolicy(*env.action_bounds, seed=0)
    if kind == "expert":
        return SortExpert(reactive=True)
    command = sort_harness.server_command(kind, rest, {})
    if kind == "pipe":
        command = ["env", "CUDA_VISIBLE_DEVICES=", "ROCR_VISIBLE_DEVICES=", *command]
    return sort_harness.PipePolicy(command)


def _outcomes(env, policy, seeds, tray, *, privileged=False) -> list[bool]:
    return [sort_harness.run_episode(env, policy, seed, tray, privileged=privileged)[0] for seed in seeds]


def _problems(row, expert) -> list[str]:
    n = len(row["outcomes"])
    problems = null_verdict(n, row["null"]["do_nothing"], row["null"]["random"])
    if expert and row["successes"] * 100 < EXPERT_MIN_PERCENT * n:
        problems.append(f"expert succeeded {row['successes']}/{n}, below {EXPERT_MIN_PERCENT}%")
    return [f"{row['condition']}: {problem}" for problem in problems]


def _score(args, env_factory) -> int:
    expert = args.command == "check-expert"
    spec = "expert" if expert else args.policy
    kind, rest = parse_policy(spec)
    if not expert and kind == "expert":
        raise HarnessError("use check-expert to score the expert on tune seeds")
    if kind == "lerobot-cuda":
        raise HarnessError("use lerobot:DIR for CPU scoring")

    conditions = ("cube-shift-10mm",) if expert else (args.condition or CONDITIONS)
    if len(set(conditions)) != len(conditions):
        raise HarnessError("each condition may only be selected once")
    seeds = SORT_TUNE_SEEDS if expert else SORT_DEV_SEEDS
    base_env = env_factory()
    policy = _policy(kind, rest, base_env)
    rows, problems = [], []
    try:
        if kind == "lerobot":
            policy.reset(seeds[0])
            sort_harness._need_both_cameras(policy.last_reply.get("cameras"))
        for condition in conditions:
            env = RobustSortEnv(base_env, condition)
            hold = sum(_outcomes(env, HoldPolicy(), seeds, args.tray))
            random = sum(_outcomes(env, RandomPolicy(*env.action_bounds, seed=0), seeds, args.tray))
            outcomes = _outcomes(env, policy, seeds, args.tray, privileged=expert)
            row = {"condition": condition, "successes": sum(outcomes), "outcomes": outcomes,
                   "null": {"do_nothing": hold, "random": random}}
            rows.append(row)
            problems.extend(_problems(row, expert))
    finally:
        if isinstance(policy, sort_harness.PipePolicy):
            policy.close()

    n = len(seeds)
    lines = [f"{'condition':<20} {'successes':>9}  {'null do-nothing':>15}  {'null random':>11}"]
    for row in rows:
        counts = [f"{k}/{n}" for k in (row["successes"], row["null"]["do_nothing"], row["null"]["random"])]
        lines.append(f"{row['condition']:<20} {counts[0]:>9}  {counts[1]:>15}  {counts[2]:>11}")
    table = "\n".join(lines)
    folder = new_run_folder(args.runs_dir, "sort-robustness")
    result = {"policy": spec, "tray": args.tray, "seed_block": "tune" if expert else "dev",
              "seeds": list(seeds), "rows": rows, "passed": not problems}
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (folder / "table.txt").write_text(table + "\n")
    print(table)
    if problems:
        raise HarnessError(f"{folder}: " + ", ".join(problems))
    print(f"PASS: {folder}")
    return 0


def _check(path: Path) -> int:
    data = json.loads(path.read_text())
    expert = data["seed_block"] == "tune"
    block = "tune" if expert else "dev"
    seeds = SORT_TUNE_SEEDS if expert else SORT_DEV_SEEDS
    n = len(seeds)
    spec = data["policy"]
    kind = spec.partition(":")[0]
    valid_policy = spec == "expert" if expert else (
        spec in ("do-nothing", "random") or (kind in ("pipe", "lerobot") and bool(spec.partition(":")[2].strip()))
    )
    if not valid_policy or data["seed_block"] != block or data["seeds"] != list(seeds) or data["tray"] not in TRAYS:
        raise HarnessError("invalid policy, tray or seeds")
    names = [row["condition"] for row in data["rows"]]
    if (not names or len(set(names)) != len(names) or any(name not in CONDITIONS for name in names)
            or (expert and names != ["cube-shift-10mm"])):
        raise HarnessError("invalid condition rows")
    for row in data["rows"]:
        outcomes = row["outcomes"]
        counts = (row["successes"], row["null"]["do_nothing"], row["null"]["random"])
        if (len(outcomes) != n or any(type(ok) is not bool for ok in outcomes)
                or any(type(count) is not int or not 0 <= count <= n for count in counts)
                or counts[0] != sum(outcomes)):
            raise HarnessError(f"{row['condition']}: invalid outcome or null counts")
        problems = _problems(row, expert)
        if problems:
            raise HarnessError(", ".join(problems))
    if data["passed"] is not True:
        raise HarnessError("the run did not pass")
    print(f"PASS: {path}")
    return 0


def main(argv=None, *, env_factory=SortEnv) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command == "check":
            try:
                return _check(args.result)
            except (HarnessError, OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as err:
                raise HarnessError(f"{args.result}: {err}") from None
        return _score(args, env_factory)
    except (HarnessError, PolicyServerError, OSError, ValueError) as err:
        print("FAIL: " + " ".join(str(err).splitlines()))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
