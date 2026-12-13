"""Choose a training checkpoint from single-tray sorting tune scores."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from teleop_il.evaluation import wilson_interval

from rll.gate import null_verdict
from rll.run_folder import new_run_folder
from rll.seeds import SORT_TUNE_SEEDS
from rll.sort_scene import EPISODE_STEPS, TRAYS

RULE = "Choose the checkpoint with the most successes on the tune seeds (all trays added together for --tray all). Break ties by choosing the earlier step."
SCORE_MODULE = ["-m", "rll.sort_harness", "score"]
SCORE_COMMANDS = (
    ["env", "-u", "PYTHONPATH", "MUJOCO_GL=egl", "uv", "run", "python", *SCORE_MODULE],
    ["python", *SCORE_MODULE],
)


@dataclass(frozen=True)
class Score:
    folder: str
    sha256: str
    step: int
    successes: int
    n: int
    ci: tuple[float, float]


def checkpoint(policy: str) -> tuple[str, int]:
    if not isinstance(policy, str):
        raise TypeError("the policy must name a checkpoint path")
    path = policy.removeprefix("lerobot:").removeprefix("lerobot-cuda:").rstrip("/")
    run, _, tail = path.rpartition("/checkpoints/")
    step = tail.removesuffix("/pretrained_model")
    if step == "last":
        raise ValueError("checkpoint 'last' is ambiguous; use the numbered checkpoint folder")
    if not run or not step.isascii() or not step.isdecimal():
        raise ValueError("the policy must name a numbered checkpoint folder under a training run")
    return run, int(step)


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _check_row(row: dict, tray: str, seeds: list) -> tuple[int, int]:
    episodes = row["episodes"]
    if not isinstance(episodes, list):
        raise TypeError("expected a list of episodes")
    episode_seeds = [episode["seed"] for episode in episodes]
    if episode_seeds != seeds or any(type(seed) is not int for seed in episode_seeds):
        raise ValueError("episode seeds must match the tune seeds in order")
    for episode in episodes:
        if not isinstance(episode["success"], bool):
            raise TypeError("expected a boolean simulator success flag")
        if episode["ended"] not in (*TRAYS, "none"):
            raise ValueError("invalid episode end location")
        if episode["success"] and episode["ended"] != tray:
            raise ValueError(f"episode reports success outside the {tray} tray")

    n, successes = row["n"], row["successes"]
    if (type(n) is not int or n != len(episodes) or type(successes) is not int
            or successes != sum(episode["success"] for episode in episodes)):
        raise ValueError("n or successes disagree with the episodes")
    interval = row["ci"]
    if interval != list(wilson_interval(successes, n)) or any(type(bound) not in (int, float) for bound in interval):
        raise ValueError(f"{tray}: the interval is wrong")

    null = row["null"]
    null_n, hold, random = null["n"], null["do_nothing"], null["random"]
    if (type(null_n) is not int or null_n != n
            or any(type(count) is not int or not 0 <= count <= n for count in (hold, random))):
        raise ValueError("invalid null check counts for the tune seeds")
    if null_verdict(n, hold, random):
        raise ValueError("the null checks must pass")
    return successes, n


def read_score(folder: Path, tray: str) -> tuple[str, Score]:
    path = folder / "result.json"
    try:
        raw = path.read_bytes()
        data = json.loads(raw, object_pairs_hook=unique_object)
        if data["task"] != "sort":
            raise ValueError("expected a sorting result")
        command = data.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError("expected the recorded command as a nonempty list of strings")
        if not any(command[:len(prefix)] == prefix for prefix in SCORE_COMMANDS):
            raise ValueError("the recorded command must invoke rll.sort_harness score")
        seed_args = [command[i + 1] if i + 1 < len(command) else "" for i, arg in enumerate(command) if arg == "--seeds"]
        seed_args += [arg.split("=", 1)[1] for arg in command if arg.startswith("--seeds=")]
        if "--" in command or command.count("--policy") + sum(arg.startswith("--policy=") for arg in command) != 1:
            raise ValueError("the recorded command must name exactly one --policy and no end-of-options marker")
        if seed_args != ["tune"]:
            raise ValueError("the recorded command must ask for --seeds tune and nothing else")
        if data["trial"] is not None or any(arg == "--trial" or arg.startswith("--trial=") for arg in command):
            raise ValueError("trial runs cannot be used to choose a checkpoint")
        max_steps = data.get("max_steps")
        if type(max_steps) is not int or max_steps != EPISODE_STEPS:
            raise ValueError(f"the episodes were not run for {EPISODE_STEPS} steps")
        seeds = data["seeds"]
        if (data["seed_block"] != "tune" or seeds != list(SORT_TUNE_SEEDS)
                or any(type(seed) is not int for seed in seeds)):
            raise ValueError("expected the full sorting tune seed block")

        rows = data["trays"]
        wanted = list(TRAYS) if tray == "all" else [tray]
        if not isinstance(rows, list) or [row.get("tray") if isinstance(row, dict) else None for row in rows] != wanted:
            raise ValueError("expected a result for all trays in order" if tray == "all"
                             else f"expected a result for the {tray} tray alone")
        successes, n = 0, 0
        for row in rows:
            row_successes, row_n = _check_row(row, row["tray"], seeds)
            successes += row_successes
            n += row_n
        lo, hi = wilson_interval(successes, n) if tray == "all" else tuple(rows[0]["ci"])
        if data["null_problems"] != [] or data["passed"] is not True:
            raise ValueError("the null checks must pass")

        run, step = checkpoint(data["policy"])
        return run, Score(str(folder), hashlib.sha256(raw).hexdigest(), step, successes, n, (lo, hi))
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as err:
        raise ValueError(f"{path}: {err}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--results", required=True, metavar="FOLDER[,FOLDER...]", help="sorting tune result folders")
    parser.add_argument("--tray", choices=(*TRAYS, "all"), default="right")
    args = parser.parse_args(argv)

    try:
        folders = [name.strip() for name in args.results.split(",")]
        if not all(folders):
            raise ValueError("--results needs a folder in each comma-separated entry")
        scores = []
        training_run = None
        for name in folders:
            run, score = read_score(Path(name), args.tray)
            if training_run is not None and run != training_run:
                raise ValueError(f"{name}: expected the same training run as {scores[0].folder}")
            training_run = run
            scores.append(score)
        chosen = min(scores, key=lambda score: (-score.successes, score.step))
        result = {"tray": args.tray, "training_run": training_run, "inputs": [asdict(score) for score in scores],
                  "chosen_step": chosen.step, "rule": RULE}
        output = new_run_folder(Path("runs"), "pick-checkpoint")
        with (output / "result.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except (OSError, RuntimeError, ValueError) as err:
        print("FAIL: " + " ".join(str(err).splitlines()))
        return 1

    print(f"Tune scores for the {args.tray} tray")
    print(f"{'Step':>8}  {'Successes':>9}  95% CI")
    for score in sorted(scores, key=lambda score: score.step):
        successes = f"{score.successes}/{score.n}"
        print(f"{score.step:>8}  {successes:>9}  {score.ci[0]:.2f}-{score.ci[1]:.2f}")
    print(f"Chosen step: {chosen.step}")
    print(f"Rule: {RULE}")
    print(f"PASS: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
