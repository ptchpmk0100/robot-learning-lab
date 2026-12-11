"""Validate and summarize a returned S1/A4 ACT training folder."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

PLAN = (("lift", 100), ("place", 100), ("lift", 50), ("place", 50),
        ("lift", 25), ("place", 25), ("lift", 10), ("place", 10))
REQUIRED = ("task", "policy", "demos", "episodes", "steps_requested", "steps_done",
            "batch_size", "seed", "command", "exit", "step_s", "peak_vram_gb",
            "final_loss", "checkpoint", "seconds")
MIN_MODEL_BYTES = 1_000_000


_PROGRESS = re.compile(r"(\d+)/(\d+) \[")
_LOSS = re.compile(r"\bstep:\S+.*?\bloss:(\S+)")


SORT_TASKS = ("sort-left", "sort-middle", "sort-right")


class Bad(Exception):
    pass


def _colab():
    """colab_train.py beside this file: it holds the one reader of the sorting dataset's metadata."""
    spec = importlib.util.spec_from_file_location("colab_train_reader", Path(__file__).with_name("colab_train.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def planned_episodes(task: str, demos: int, data: Path | None) -> list[int]:
    if task not in SORT_TASKS:
        return list(range(demos))
    if data is None:
        raise Bad(f"{task}: --data DATASET is needed, the dataset says which episodes belong to a tray")
    colab = _colab()
    try:
        return colab.episodes_of(task, demos, data)
    except colab.SortDataError as problem:
        raise Bad(f"{task}: {problem}") from None


class FailParser(argparse.ArgumentParser):
    def error(self, message):
        raise Bad(f"usage: {self.prog} RUN_DIR [--expect TASK:DEMOS,...]: {message}")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_object(path: Path) -> dict:
    if not path.is_file():
        raise Bad(f"{path.name} is missing")
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise Bad(f"{path.name} is not valid JSON ({type(error).__name__})") from None
    if not isinstance(value, dict):
        raise Bad(f"{path.name} must hold a JSON object, not {type(value).__name__}")
    return value


def read_log(run: Path, stem: str, steps_requested: int) -> tuple[int, float]:
    """Steps done and final loss from the trainer's own log, an independent source from the JSON (F11)."""
    name = f"{stem}.log"
    path = run / name
    if not path.is_file():
        raise Bad(f"{name} is missing")
    try:
        text = path.read_text(errors="replace")
    except OSError as error:
        raise Bad(f"{name} cannot be read ({type(error).__name__})") from None
    counters = [(int(done), int(total)) for done, total in _PROGRESS.findall(text)]
    counters = [done for done, total in counters if total == steps_requested]
    if not counters:
        raise Bad(f"{name}: no progress counter for {steps_requested} steps")
    losses = _LOSS.findall(text)
    try:
        loss = float(losses[-1])
    except (IndexError, ValueError):
        raise Bad(f"{name}: no readable loss on a step line") from None
    if not math.isfinite(loss):
        raise Bad(f"{name}: final loss is not finite")
    return counters[-1], loss


def check_row(run: Path, task: str, demos: int, data: Path | None = None) -> dict:
    name = f"{task}_act_{demos}.json"
    row = read_object(run / name)
    for field in REQUIRED:
        if field not in row:
            raise Bad(f"{name}: field {field} is missing")
    if row["task"] != task or not isinstance(row["task"], str):
        raise Bad(f"{name}: task must be {task!r}")
    if row["policy"] != "act" or not isinstance(row["policy"], str):
        raise Bad(f"{name}: policy must be 'act'")
    for field in ("demos", "steps_requested", "steps_done", "batch_size", "seed", "exit"):
        if not _is_int(row[field]):
            raise Bad(f"{name}: {field} must be an integer")
    if row["demos"] != demos:
        raise Bad(f"{name}: demos is {row['demos']!r}, expected {demos}")
    episodes = planned_episodes(task, demos, data)
    if row["episodes"] != episodes:
        if task in SORT_TASKS:
            raise Bad(f"{name}: episodes are not the first {demos} of that tray in the dataset's metadata")
        raise Bad(f"{name}: episodes must be the integers 0 through {demos - 1}")
    if not isinstance(row["command"], list) or not row["command"] or not all(
        isinstance(part, str) for part in row["command"]
    ):
        raise Bad(f"{name}: command must be a non-empty list of strings")
    for field in ("step_s", "peak_vram_gb", "final_loss", "seconds"):
        if not _is_finite_number(row[field]):
            raise Bad(f"{name}: {field} must be a finite number")
    if not isinstance(row["checkpoint"], str) or not row["checkpoint"]:
        raise Bad(f"{name}: checkpoint must be a non-empty string")
    if row["exit"] != 0:
        raise Bad(f"{name}: trainer exit is {row['exit']}, expected 0")
    if row["steps_requested"] < 1:
        raise Bad(f"{name}: steps_requested must be positive")
    done, loss = read_log(run, f"{task}_act_{demos}", row["steps_requested"])
    if done != row["steps_requested"]:
        raise Bad(f"{name}: the log shows {done} of {row['steps_requested']} steps")
    row["notes"] = []
    if row["steps_done"] != done or abs(row["final_loss"] - loss) > 1e-9:
        row["notes"].append(f"NOTE: {name} says steps_done={row['steps_done']} final_loss={row['final_loss']}; "
                            f"the log shows {done} and {loss} (json written before F11); the log values are used")
    row["steps_done"], row["final_loss"] = done, loss
    required_args = {
        "--policy.type=act",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id=local/s1_{'sort' if task in SORT_TASKS else task}_images",
        f"--dataset.episodes=[{','.join(str(index) for index in episodes)}]",
        f"--steps={row['steps_requested']}",
        f"--batch_size={row['batch_size']}",
        f"--seed={row['seed']}",
    }
    missing_args = sorted(required_args.difference(row["command"]))
    if missing_args:
        raise Bad(f"{name}: command does not agree with the result fields ({missing_args[0]} missing)")
    expected_checkpoint = f"{task}_act_{demos}-train/checkpoints/{row['steps_requested']:06d}/pretrained_model"
    if row["checkpoint"] != expected_checkpoint:
        raise Bad(f"{name}: checkpoint is {row['checkpoint']!r}, expected {expected_checkpoint!r}")
    checkpoint_rel = Path(row["checkpoint"])
    if checkpoint_rel.is_absolute() or ".." in checkpoint_rel.parts:
        raise Bad(f"{name}: checkpoint must stay under the run folder")
    checkpoint = run / checkpoint_rel
    try:
        if not checkpoint.resolve().is_relative_to(run.resolve()):
            raise Bad(f"{name}: checkpoint must stay under the run folder")
    except (OSError, RuntimeError, ValueError):
        raise Bad(f"{name}: checkpoint cannot be resolved") from None
    if not checkpoint.is_dir():
        raise Bad(f"{name}: checkpoint folder {row['checkpoint']} is missing")
    config = checkpoint / "config.json"
    weights = checkpoint / "model.safetensors"
    if not config.is_file():
        raise Bad(f"{name}: checkpoint config.json is missing")
    if not weights.is_file() or weights.stat().st_size < MIN_MODEL_BYTES:
        size = weights.stat().st_size if weights.is_file() else 0
        raise Bad(f"{name}: checkpoint model.safetensors is missing or implausibly small ({size} bytes)")
    train_config = read_object(checkpoint / "train_config.json")
    dataset_config = train_config.get("dataset")
    if not isinstance(dataset_config, dict):
        raise Bad(f"{name}: checkpoint train_config.json has no dataset object")
    expected_config = {
        "seed": row["seed"],
        "batch_size": row["batch_size"],
        "steps": row["steps_requested"],
    }
    for field, expected in expected_config.items():
        if train_config.get(field) != expected:
            raise Bad(
                f"{name}: checkpoint train_config.json {field} is {train_config.get(field)!r}, expected {expected!r}"
            )
    if dataset_config.get("episodes") != row["episodes"]:
        raise Bad(
            f"{name}: checkpoint train_config.json episodes are {dataset_config.get('episodes')!r}, "
            f"expected {row['episodes']!r}"
        )
    try:
        saved = json.loads(config.read_text())
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise Bad(f"{name}: checkpoint config.json cannot be read: {error}") from None
    inputs = saved.get("input_features") if isinstance(saved, dict) else None
    cameras = ["observation.images.front", "observation.images.wrist"] if task in SORT_TASKS else [
        "observation.images.policy"]
    if not isinstance(inputs, dict) or sorted(inputs) != [*cameras, "observation.state"]:
        found = sorted(inputs) if isinstance(inputs, dict) else inputs
        raise Bad(f"{name}: the policy's inputs are {found}, expected exactly {', '.join(cameras)} and the joint state "
                  "(observation.environment_state is the cube's true pose and must not be an input)")
    return row


def parse_expect(text: str) -> list[tuple[str, int]]:
    expected = []
    for item in text.split(","):
        match = re.fullmatch(r"(lift|place|sort-left|sort-middle|sort-right):(\d+)", item.strip())
        if not match or not 1 <= int(match.group(2)) <= 100:
            raise argparse.ArgumentTypeError("expect must be comma-separated task:demos entries")
        pair = (match.group(1), int(match.group(2)))
        if pair in expected:
            raise argparse.ArgumentTypeError("expect entries must not be repeated")
        expected.append(pair)
    if not expected:
        raise argparse.ArgumentTypeError("expect must not be empty")
    return expected


def main(argv=None) -> int:
    parser = FailParser(prog="train_summary.py")
    parser.add_argument("run_dir")
    parser.add_argument("--expect", type=parse_expect, default=list(PLAN))
    parser.add_argument("--data", type=Path, help="the sorting dataset; required to check a sort-TRAY run")
    try:
        args = parser.parse_args(argv)
    except Bad as problem:
        print(f"FAIL: {problem}")
        return 1
    run = Path(args.run_dir)
    if not run.is_dir():
        print(f"FAIL: {run} is not a folder")
        return 1
    rows = []
    problems = []
    for task, demos in args.expect:
        try:
            rows.append(check_row(run, task, demos, args.data))
        except Bad as problem:
            problems.append(str(problem))
    expected_names = {f"{task}_act_{demos}.json" for task, demos in args.expect}
    unexpected = sorted(path.name for path in run.glob("*_act_*.json") if path.name not in expected_names)
    width = max([7, *(len(row["task"]) + 1 for row in rows)])
    print(f"{'task':<{width}}{'demos':>7}{'steps':>10}{'step_s':>10}{'peak_vram_gb':>15}{'final_loss':>13}  checkpoint")
    for row in rows:
        print(f"{row['task']:<{width}}{row['demos']:>7}{row['steps_done']:>10}{row['step_s']:>10.3f}"
              f"{row['peak_vram_gb']:>15.2f}{row['final_loss']:>13.4f}  {row['checkpoint']}")
    for row in rows:
        for note in row["notes"]:
            print(note)
    for name in unexpected:
        print(f"NOTE: unexpected run (not checked): {name}")
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}")
        return 1
    print(f"PASS: {len(rows)} expected ACT runs are complete with checkpoints")
    return 0


if __name__ == "__main__":
    sys.exit(main())
