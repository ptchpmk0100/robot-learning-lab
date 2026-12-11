"""Build the S1 data-efficiency table from policy-harness run folders.

Success is independently recomputed from failed seeds.  Demo count and policy
come from training output and are checked against its episode list; checkpoint
is checked against the harness path and filesystem.  Harness sentence and
latency have no independent source and are validated only for shared consumers.

python -m rll.demo_curve table <inputs>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

DEV_SEEDS = set(range(40000, 40100))
BUILT_INS = {"do-nothing", "random", "expert"}
# Tuples, not sets: a list or object read from a file must compare unequal, not raise as unhashable.
TASKS = ("lift", "place")


class Bad(Exception):
    """An invalid input, safe to print after ``FAIL:``."""


def read_object(path: Path) -> dict:
    if not os.path.isfile(path):
        raise Bad(f"{path} is missing")
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
        raise Bad(f"{path} is not valid JSON ({type(error).__name__})") from None
    if not isinstance(value, dict):
        raise Bad(f"{path} must contain a JSON object")
    return value


def finite(value) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # a JSON integer too large for a float
        return False


def usable_text(value: object) -> bool:
    """A non-empty string that can be printed and used in a path."""
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    try:
        value.encode()
    except UnicodeEncodeError:  # a lone surrogate, which JSON allows
        return False
    return True


def repo_policy(policy: str) -> str:
    """A checkpoint recorded by absolute path, named from its ``runs/`` folder, so committed files need no home directory."""
    kind, separator, path = policy.partition(":")
    if separator and path.startswith("/") and "/runs/" in path:
        return f"{kind}:runs/{path.rsplit('/runs/', 1)[1]}"
    return policy


def checked_cell(cell: object, source: Path) -> dict:
    if not isinstance(cell, dict):
        raise Bad(f"{source}: every cell must be an object")
    required = ("policy", "task", "sentence", "scene", "n", "successes", "failed_seeds", "latency_ms")
    missing = next((field for field in required if field not in cell), None)
    if missing:
        raise Bad(f"{source}: cell field {missing} is missing")
    if not all(usable_text(cell[field]) for field in ("policy", "task", "sentence", "scene")):
        raise Bad(f"{source}: policy, task, sentence, and scene must be non-empty printable strings")
    if cell["task"] not in TASKS:
        raise Bad(f"{source}: unknown task {cell['task']!r}")
    if cell["scene"] != "standard":
        raise Bad(f"{source}: comparison cells must use the standard scene")
    paraphrase = cell.get("paraphrase")
    if isinstance(paraphrase, bool) or not isinstance(paraphrase, int) or paraphrase < 0:
        raise Bad(f"{source}: paraphrase must be a non-negative integer")
    if cell["n"] != 100 or isinstance(cell["successes"], bool) or not isinstance(cell["successes"], int):
        raise Bad(f"{source}: cell n must be 100 and successes must be an integer")
    failed = cell["failed_seeds"]
    if (
        not isinstance(failed, list)
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in failed)
        or len(failed) != len(set(failed))
        or set(failed) - DEV_SEEDS
    ):
        raise Bad(f"{source}: failed_seeds must contain distinct development-v2 seeds")
    computed = 100 - len(failed)
    if cell["successes"] != computed:
        raise Bad(f"{source}: successes is {cell['successes']}, but failed_seeds independently gives {computed}")
    latency = cell["latency_ms"]
    if not isinstance(latency, dict) or not all(finite(latency.get(field)) for field in ("p50", "p95")):
        raise Bad(f"{source}: latency_ms needs finite p50 and p95 values")
    if latency["p50"] < 0 or latency["p95"] < latency["p50"]:
        raise Bad(f"{source}: latency percentiles are invalid")
    return cell


def execution_label(data: dict, source: Path) -> str:
    """"" for the checkpoint's own execution, else "name=value" for the one override of the run. The record is
    compared with the flags in the run's own command line, so dropping or editing one of the two fails."""
    flags = {"--n-action-steps": "n_action_steps", "--temporal-ensemble": "temporal_ensemble"}
    command = data.get("command", [])
    if not isinstance(command, list) or any(not isinstance(word, str) for word in command):
        raise Bad(f"{source}: command must be a list of strings")
    asked = {}
    for index, word in enumerate(command):
        flag, separator, value = word.partition("=")
        if flag in flags:
            if not separator:
                value = command[index + 1] if index + 1 < len(command) else ""
            try:
                asked[flags[flag]] = int(value) if flag == "--n-action-steps" else float(value)
            except ValueError:
                raise Bad(f"{source}: command has no usable value for {flag}") from None
    if "execution" not in data and not asked:
        return ""
    execution = data.get("execution")
    if not isinstance(execution, dict) or len(execution) != 1 or execution != asked:
        raise Bad(f"{source}: execution does not match the run's command line")
    (name, value), = execution.items()
    if not finite(value) or (name == "n_action_steps" and (not isinstance(value, int) or value < 1)):
        raise Bad(f"{source}: execution value {name} is invalid")
    return f"{name}={value}"


def is_diagnosis(data: dict) -> bool:
    """A replay of chosen training seeds, not a score. The run's own command is read too, so dropping the mark is not enough."""
    if data.get("diagnosis", False) is not False:
        return True
    command = data.get("command")
    words = [word if isinstance(word, str) else "" for word in command] if isinstance(command, list) else []
    return any(word.startswith("--seeds=list:") or (word == "--seeds" and following.startswith("list:"))
               for word, following in zip(words, [*words[1:], ""]))


def read_harness(folder: Path) -> tuple[dict, list[dict]]:
    if not os.path.isdir(folder):
        raise Bad(f"named harness folder {folder} is missing")
    source = folder / "result.json"
    data = read_object(source)
    if is_diagnosis(data):
        raise Bad(f"{source}: a diagnosis run on chosen training seeds is not a score")
    if data.get("seed_block") != "dev" or data.get("seeds") != [40000, 40099] or data.get("n") != 100:
        raise Bad(f"{source}: seeds must be exactly development v2 40000-40099")
    if data.get("passed") is not True or data.get("null_problems") != []:
        raise Bad(f"{source}: null checks did not pass")
    raw_cells = data.get("cells")
    checks = data.get("null_checks")
    if not isinstance(raw_cells, list) or not raw_cells:
        raise Bad(f"{source}: cells must be a non-empty list")
    if not isinstance(checks, list):
        raise Bad(f"{source}: null_checks must be a list")
    cells = [checked_cell(cell, source) for cell in raw_cells]
    pairs = set()
    for index, check in enumerate(checks):
        if not isinstance(check, dict):
            raise Bad(f"{source}: null check {index} must be an object")
        if (
            check.get("task") not in TASKS
            or check.get("scene") != "standard"
            or check.get("n") != 100
            or isinstance(check.get("do_nothing"), bool)
            or not isinstance(check.get("do_nothing"), int)
            or check.get("do_nothing") != 0
            or isinstance(check.get("random"), bool)
            or not isinstance(check.get("random"), int)
            or not 0 <= check["random"] <= 2
        ):
            raise Bad(f"{source}: null check {index} does not pass the declared 0/100 and at-most-2/100 bars")
        pairs.add((check["task"], check["scene"]))
    missing = {(cell["task"], cell["scene"]) for cell in cells} - pairs
    if missing:
        task, scene = min(missing)
        raise Bad(f"{source}: no passing null check for {task}/{scene}")
    policies = data.get("policies")
    if not isinstance(policies, list) or any(not isinstance(policy, str) for policy in policies):
        raise Bad(f"{source}: policies must be a list of strings")
    if {cell["policy"] for cell in cells} - set(policies):
        raise Bad(f"{source}: a cell policy is absent from the run's policy list")
    return data, cells


def checkpoint_from_policy(policy: str, source: Path) -> Path:
    kind, separator, value = policy.partition(":")
    if separator != ":" or kind not in {"lerobot", "lerobot-cuda"} or not value:
        raise Bad(f"{source}: scored policy {policy!r} does not name a LeRobot checkpoint")
    return Path(value)


def training_row(checkpoint: Path, task: str) -> tuple[dict, Path, Path]:
    if checkpoint.name != "pretrained_model" or len(checkpoint.parents) < 4:
        raise Bad(f"checkpoint path {checkpoint} does not have the recorded training-run layout")
    train_folder = checkpoint.parents[3]
    stem = checkpoint.parents[2].name.removesuffix("-train")
    source = train_folder / f"{stem}.json"
    row = read_object(source)
    if not os.path.isdir(checkpoint):
        raise Bad(f"checkpoint folder {checkpoint} is missing")
    try:
        relative = str(checkpoint.relative_to(train_folder))
    except ValueError:
        raise Bad(f"checkpoint {checkpoint} is not inside training run {train_folder}") from None
    if row.get("checkpoint") != relative:
        raise Bad(f"{source}: checkpoint does not match the harness policy path")
    demos = row.get("demos", row.get("demos_per_task"))
    if isinstance(demos, bool) or not isinstance(demos, int) or demos < 1:
        raise Bad(f"{source}: demo count must be a positive integer")
    policy = row.get("policy", "smolvla" if "config" in row else None)
    if policy not in ("act", "smolvla"):
        raise Bad(f"{source}: policy type is missing or unknown")
    if policy == "act" and row.get("task") != task:
        raise Bad(f"{source}: task does not match the harness cell")
    episodes = row.get("episodes")
    # Length first, so that a huge demo count never builds a huge list.
    if (
        not isinstance(episodes, list)
        or len(episodes) != (demos if policy == "act" else 2 * demos)
        or episodes != (list(range(demos)) if policy == "act" else [*range(demos), *range(100, 100 + demos)])
    ):
        raise Bad(f"{source}: episodes do not independently agree with the demo count")
    return row, source, train_folder


def curve_rows(folders: list[Path]) -> list[dict]:
    rows = []
    seen = set()
    for folder in folders:
        data, cells = read_harness(folder)
        if execution_label(data, folder / "result.json"):
            raise Bad(f"{folder}/result.json: an execution override is not a point of the demo curve")
        trained = [cell for cell in cells if cell["policy"] not in BUILT_INS]
        if not trained:
            raise Bad(f"{folder}/result.json: no trained policy cell")
        for cell in trained:
            if cell["paraphrase"] != 0:
                raise Bad(f"{folder}/result.json: data-efficiency points must use paraphrase 0")
            checkpoint = checkpoint_from_policy(cell["policy"], folder / "result.json")
            training, source, _ = training_row(checkpoint, cell["task"])
            demos = training.get("demos", training.get("demos_per_task"))
            policy = training.get("policy", "smolvla")
            key = (policy, cell["task"], demos)
            if key in seen:
                raise Bad(f"duplicate curve point for {policy}/{cell['task']}/{demos} demos")
            seen.add(key)
            rows.append(
                {
                    "policy": "ACT" if policy == "act" else "SmolVLA",
                    "task": cell["task"],
                    "demos": demos,
                    "success": cell["successes"],
                    "n": cell["n"],
                    "checkpoint": training["checkpoint"],
                    "harness": folder.name,
                    "source": source.name,
                }
            )
    return sorted(rows, key=lambda row: (row["policy"], row["task"], -row["demos"]))


def _table(rows: list[dict]) -> str:
    lines = [
        "| Policy | Task | Demos | Success | Checkpoint | Harness run |",
        "|---|---|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['task']} | {row['demos']} | {row['success']}/{row['n']} | "
            f"{row['checkpoint']} | {row['harness']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rll.demo_curve")
    sub = parser.add_subparsers(dest="command", required=True)
    table = sub.add_parser("table")
    table.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        rows = curve_rows(args.inputs)
    except Bad as error:
        print(f"FAIL: {error}")
        return 1
    print(_table(rows))
    for source in sorted({row["source"] for row in rows}):
        print(f"NOTE: demo count, policy, and checkpoint come from {source}; success is recomputed from harness failed_seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
