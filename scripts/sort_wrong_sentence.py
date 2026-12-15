"""Vary the sorting sentence while replaying the same development layouts.

Needs a checkpoint fed both cameras (front and wrist): it calls `_need_both_cameras`, so a front-only checkpoint such as run H
(VQ-BeT) is refused here. Only `rll.sort_harness score --one-camera front` scores one-camera checkpoints.
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from itertools import product
from pathlib import Path

from teleop_il.evaluation import HoldPolicy, RandomPolicy

from rll.gate import null_verdict
from rll.pipe_policy import PipePolicy, PolicyServerError
from rll.policy_harness import HarnessError, parse_policy
from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEV_SEEDS
from rll.sort_harness import ENDS, _need_both_cameras, server_command, tray_of
from rll.sort_scene import CAMERAS, EPISODE_STEPS, TRAYS, SortEnv, sentence_for


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise HarnessError(message)


def _episode(env, policy, seed, scene_tray, asked, max_steps):
    obs = env.reset(seed, tray=scene_tray)
    if isinstance(policy, PipePolicy):
        policy.reset(seed)
    else:
        policy.reset()
    # SortEnv.task normally derives the sentence from the reset tray.
    sentence = sentence_for(asked)
    wants_images = getattr(policy, "needs_image", False)
    # Tray-specific early termination would give the scene tray an advantage.
    for _ in range(max_steps):
        view = {"joint_pos": obs["joint_pos"], "sentence": sentence}
        if wants_images:
            view["images"] = {camera: env.render(camera) for camera in CAMERAS}
        obs = env.step(policy(view))
    return tray_of(env)


def _null_checks(env, max_steps):
    checks = {}
    n = len(SORT_DEV_SEEDS)
    hold, random = HoldPolicy(), RandomPolicy(*env.action_bounds, seed=0)
    for scene_tray in TRAYS:
        # Both controls ignore the sentence, so one replay checks every possible ending tray.
        hold_ends, random_ends = [
            [_episode(env, policy, seed, scene_tray, scene_tray, max_steps) for seed in SORT_DEV_SEEDS]
            for policy in (hold, random)
        ]
        checks[scene_tray] = {}
        for asked in TRAYS:
            do_nothing, random_count = hold_ends.count(asked), random_ends.count(asked)
            problems = null_verdict(n, do_nothing, random_count)
            if problems:
                raise HarnessError(f"scene tray {scene_tray}, asked tray {asked}: " + ", ".join(problems))
            checks[scene_tray][asked] = {"n": n, "do_nothing": do_nothing, "random": random_count}
    return checks


def _policy(kind, rest, env):
    if kind == "do-nothing":
        return nullcontext(HoldPolicy())
    if kind == "random":
        return nullcontext(RandomPolicy(*env.action_bounds, seed=0))
    return PipePolicy(server_command(kind, rest, {}))


def _score(args, kind, rest, runs_dir, env, max_steps):
    seeds = SORT_DEV_SEEDS[:args.n]
    nulls = _null_checks(env, max_steps)
    confusion = {asked: dict.fromkeys(ENDS, 0) for asked in TRAYS}
    episodes = []
    with _policy(kind, rest, env) as policy:
        if kind == "lerobot":
            policy.reset(seeds[0])
            _need_both_cameras(policy.last_reply.get("cameras"))
        for scene_tray, asked, seed in product(TRAYS, TRAYS, seeds):
            ended = _episode(env, policy, seed, scene_tray, asked, max_steps)
            confusion[asked][ended] += 1
            episodes.append({"seed": seed, "scene_tray": scene_tray, "asked": asked, "ended": ended})

    n = len(episodes)
    obeyed = sum(confusion[tray][tray] for tray in TRAYS)
    none = sum(row["none"] for row in confusion.values())
    other = n - obeyed - none
    chance = 1 / len(TRAYS)
    result = {
        "policy": args.policy, "seed_block": args.seeds, "seeds": seeds, "max_steps": max_steps,
        "sentences": {tray: sentence_for(tray) for tray in TRAYS},
        "episodes": episodes, "n": n, "confusion": confusion,
        "obeyed": obeyed, "other": other, "none": none, "obeyed_rate": obeyed / n,
        "chance_given_tray": chance, "null_checks": nulls,
    }

    rows = [["asked / ended", *ENDS], *[[asked, *row.values()] for asked, row in confusion.items()]]
    widths = [max(len(str(item)) for item in column) for column in zip(*rows)]
    table = "\n".join("  ".join(f"{item!s:<{width}}" for item, width in zip(row, widths)).rstrip() for row in rows)
    folder = new_run_folder(runs_dir, "sort-wrong-sentence")
    output = (
        f"Policy {args.policy!r}, {args.seeds} seeds {seeds[0]} to {seeds[-1]}\n"
        f"{table}\n"
        f"Obeyed {obeyed}/{n} ({obeyed / n:.1%}), other tray {other}/{n}, none {none}/{n}\n"
        f"Chance match given a tray landing, with a sentence-ignoring policy: 1/{len(TRAYS)} ({chance:.1%})\n"
        f"PASS: {folder}\n"
    )
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (folder / "output.txt").write_text(output, encoding="utf-8")
    print(output, end="")
    return 0


def main(argv=None, *, runs_dir=Path("runs"), env_factory=SortEnv, max_steps=EPISODE_STEPS):
    parser = Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", allow_abbrev=False)
    score.add_argument("--policy", required=True, help="do-nothing, random, lerobot:DIR or pipe:COMMAND")
    score.add_argument("--seeds", required=True, choices=["dev"])
    score.add_argument("--n", type=int, default=30, help="number of development seeds (default: %(default)s)")
    try:
        args = parser.parse_args(argv)
        if not 1 <= args.n <= len(SORT_DEV_SEEDS):
            raise HarnessError(f"--n must be between 1 and {len(SORT_DEV_SEEDS)}")
        kind, rest = parse_policy(args.policy)
        if kind == "expert":
            raise HarnessError("the expert may only be scored on tuning seeds")
        if kind == "lerobot-cuda":
            raise HarnessError("use lerobot:DIR for CPU scoring")
        return _score(args, kind, rest, runs_dir, env_factory(), max_steps)
    except (HarnessError, PolicyServerError, OSError, ValueError) as err:
        print("FAIL: " + " ".join(str(err).splitlines()))
        return 1


if __name__ == "__main__":
    sys.exit(main())
