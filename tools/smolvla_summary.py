"""Validate and summarize returned S1/A6 SmolVLA training folders."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

RUNS = {
    "lora_100": {"demos": 100, "config": "lora", "batch_size": 8},
    "lora_25": {"demos": 25, "config": "lora", "batch_size": 8},
    "frozen_100": {"demos": 100, "config": "frozen", "batch_size": 8},
    "full_100": {"demos": 100, "config": "full", "batch_size": 2},
}
SORT_RUNS = {
    "sort_frozen_100": {"demos": 100, "config": "frozen", "batch_size": 8},
    "sort_memorize_2": {"demos": 2, "config": "frozen", "batch_size": 8},
}
ALL_RUNS = {**RUNS, **SORT_RUNS}
REQUIRED = (
    "name",
    "demos_per_task",
    "episodes",
    "config",
    "steps_requested",
    "steps_done",
    "final_loss",
    "step_s",
    "peak_vram_gb",
    "learnable_params",
    "total_params",
    "batch_size",
    "seed",
    "command",
    "exit",
    "checkpoint",
    "seconds",
)
CAMERA_INPUTS = {
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3",
    "observation.images.empty_camera_0",
    "observation.images.empty_camera_1",
}
EXPECTED_RENAME = {"observation.images.policy": "observation.images.camera1"}
# camera3 stays declared in the saved config (it comes from the base model) but gets no image: as a real run saved it
SORT_CAMERA_INPUTS = {"observation.images.camera1", "observation.images.camera2", "observation.images.camera3"}
SORT_RENAME = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}
_PROGRESS = re.compile(r"(\d+)/(\d+) \[")
_LOSS = re.compile(r"\bstep:\S+.*?\bloss:(\S+)")
_LOGGED_CHECKPOINT = re.compile(r"'checkpoint_path': '([^']*)'")


class Bad(Exception):
    pass


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def episodes_for(demos: int) -> list[int]:
    return [*range(demos), *range(100, 100 + demos)]


def sort_episodes(filename: str, demos: int, data: Path | None) -> list[int]:
    """The first `demos` episodes of each tray, as the dataset's own metadata says (read by colab_train.py)."""
    if data is None:
        raise Bad(f"{filename}: --data DATASET is needed, the dataset says which episodes belong to a tray")
    spec = importlib.util.spec_from_file_location("colab_train_reader", Path(__file__).with_name("colab_train.py"))
    colab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(colab)
    try:
        trays = colab.read_sort_trays(data)
        return sorted(episode for tray in colab.TRAYS for episode in colab.first_of_tray(trays, tray, demos))
    except colab.SortDataError as problem:
        raise Bad(f"{filename}: {problem}") from None


def read_object(path: Path) -> dict:
    if not path.is_file():
        raise Bad(f"{path.name} is missing")
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
        raise Bad(f"{path.name} is not valid JSON ({type(error).__name__})") from None
    if not isinstance(value, dict):
        raise Bad(f"{path.name} must hold a JSON object, not {type(value).__name__}")
    return value


def resume_step(filename: str, command: list[str]) -> int:
    """The step a resumed run started from, read from its --config_path; 0 for a fresh run."""
    if "--resume=true" not in command:
        return 0
    paths = [part.split("=", 1)[1] for part in command if part.startswith("--config_path=")]
    folder = Path(paths[-1]).parent.name if paths else ""
    if not folder.isdigit():
        raise Bad(f"{filename}: a resumed run's command must name its checkpoint step in --config_path")
    return int(folder)


def read_log(run: Path, name: str, steps_requested: int, start: int = 0) -> tuple[int, float]:
    filename = f"{name}.log"
    path = run / filename
    if not path.is_file():
        raise Bad(f"{filename} is missing")
    try:
        text = path.read_text(errors="replace")
    except OSError as error:
        raise Bad(f"{filename} cannot be read ({type(error).__name__})") from None
    if start:
        # LeRobot 0.7.0 prints the resumed checkpoint in its config, and its bar counts only the steps left
        logged = _LOGGED_CHECKPOINT.findall(text)
        logged_name = Path(logged[-1]).name if logged else None
        if logged_name != f"{start:06d}":
            raise Bad(f"{filename}: the log resumes from {logged_name!r}, the command from step {start}")
    counters = [
        start + int(done)
        for done, total in _PROGRESS.findall(text)
        if int(total) == steps_requested - start
    ]
    if not counters:
        raise Bad(f"{filename}: no progress counter for {steps_requested - start} steps after step {start}")
    losses = _LOSS.findall(text)
    try:
        loss = float(losses[-1])
    except (IndexError, ValueError):
        raise Bad(f"{filename}: no readable loss on a step line") from None
    if not math.isfinite(loss):
        raise Bad(f"{filename}: final loss is not finite")
    return counters[-1], loss


def _check_json_types(filename: str, row: dict) -> None:
    for field in REQUIRED:
        if field not in row:
            raise Bad(f"{filename}: field {field} is missing")
    if not isinstance(row["name"], str):
        raise Bad(f"{filename}: name must be a string")
    if not isinstance(row["config"], str):
        raise Bad(f"{filename}: config must be a string")
    for field in (
        "demos_per_task",
        "steps_requested",
        "steps_done",
        "learnable_params",
        "total_params",
        "batch_size",
        "seed",
        "exit",
    ):
        if not _is_int(row[field]):
            raise Bad(f"{filename}: {field} must be an integer")
    if not isinstance(row["episodes"], list) or not all(_is_int(item) for item in row["episodes"]):
        raise Bad(f"{filename}: episodes must be a list of integers")
    if not isinstance(row["command"], list) or not row["command"] or not all(
        isinstance(part, str) for part in row["command"]
    ):
        raise Bad(f"{filename}: command must be a non-empty list of strings")
    if not isinstance(row["checkpoint"], str) or not row["checkpoint"]:
        raise Bad(f"{filename}: checkpoint must be a non-empty string")
    for field in ("final_loss", "step_s", "peak_vram_gb", "seconds"):
        if not _is_finite_number(row[field]):
            raise Bad(f"{filename}: {field} must be a finite number")


def _check_checkpoint_json(checkpoint: Path, filename: str) -> dict:
    try:
        return read_object(checkpoint / filename)
    except Bad as problem:
        raise Bad(f"checkpoint {problem}") from None


def _check_policy_files(checkpoint: Path, filename: str, config: str, *, sort: bool = False) -> None:
    saved = _check_checkpoint_json(checkpoint, "config.json")
    inputs = saved.get("input_features")
    required_inputs = {"observation.state", *(SORT_CAMERA_INPUTS if sort else CAMERA_INPUTS)}
    if not isinstance(inputs, dict):
        raise Bad(f"{filename}: checkpoint input_features must be an object")
    missing = sorted(required_inputs.difference(inputs))
    if missing:
        raise Bad(f"{filename}: checkpoint policy input {missing[0]} is missing")
    if "observation.environment_state" in inputs:
        raise Bad(
            f"{filename}: observation.environment_state is privileged simulator state and must not be a policy input"
        )
    extra = sorted(set(inputs).difference(required_inputs))
    if extra:
        raise Bad(f"{filename}: checkpoint has unexpected policy input {extra[0]}")

    processor = _check_checkpoint_json(checkpoint, "policy_preprocessor.json")
    steps = processor.get("steps")
    if not isinstance(steps, list):
        raise Bad(f"{filename}: policy_preprocessor.json steps must be a list")
    rename_steps = [
        step
        for step in steps
        if isinstance(step, dict) and step.get("registry_name") == "rename_observations_processor"
    ]
    if len(rename_steps) != 1:
        raise Bad(f"{filename}: policy preprocessor must have one rename_observations_processor step")
    step_config = rename_steps[0].get("config")
    rename_map = step_config.get("rename_map") if isinstance(step_config, dict) else None
    expected_rename = SORT_RENAME if sort else EXPECTED_RENAME
    if rename_map != expected_rename:
        raise Bad(f"{filename}: policy preprocessor rename_map is {rename_map!r}, expected {expected_rename!r}")

    if config == "lora":
        _check_checkpoint_json(checkpoint, "adapter_config.json")
        weights = checkpoint / "adapter_model.safetensors"
        try:
            good_weights = weights.is_file() and weights.stat().st_size > 0
        except OSError:
            good_weights = False
        if not good_weights:
            raise Bad(f"{filename}: checkpoint adapter_model.safetensors is missing or empty")
    else:
        weights = checkpoint / "model.safetensors"
        try:
            good_weights = weights.is_file() and weights.stat().st_size > 0
        except OSError:
            good_weights = False
        if not good_weights:
            raise Bad(f"{filename}: checkpoint model.safetensors is missing or empty")


def _check_training_options(filename: str, row: dict, config: str) -> None:
    """The plan trains at the policy's own rate and schedule, with LoRA rank 16. Rows written before these fields
    existed lack them; the command is checked as well, so a row cannot pass by leaving them out."""
    default_ranks = (None, 16) if config == "lora" else (None,)
    for field, is_default in (
        ("lr", lambda value: value is None),
        ("constant_lr", lambda value: value is False),
        ("peft_r", lambda value: (value is None or _is_int(value)) and value in default_ranks),
        ("peft_alpha", lambda value: value is None),
    ):
        if field in row and not is_default(row[field]):
            raise Bad(f"{filename}: {field} is {row[field]!r}, which is not the default plan")
    for part in row["command"]:
        changed = part.startswith(("--policy.optimizer_lr", "--policy.scheduler_", "--peft.lora_alpha"))
        if part.startswith("--peft.r="):
            changed = config != "lora" or part != "--peft.r=16"
        if changed:
            raise Bad(f"{filename}: the command has {part}, which is not the default plan")


def check_row(run: Path, name: str, data: Path | None = None) -> dict:
    filename = f"{name}.json"
    row = read_object(run / filename)
    _check_json_types(filename, row)
    spec = ALL_RUNS[name]
    sort = name in SORT_RUNS
    if row["name"] != name:
        raise Bad(f"{filename}: name is {row['name']!r}, expected {name!r}")
    for field, expected in (
        ("demos_per_task", spec["demos"]),
        ("config", spec["config"]),
    ):
        if row[field] != expected:
            raise Bad(f"{filename}: {field} is {row[field]!r}, expected {expected!r}")
    expected_episodes = sort_episodes(filename, spec["demos"], data) if sort else episodes_for(spec["demos"])
    if row["episodes"] != expected_episodes:
        raise Bad(f"{filename}: episodes do not match the {name} plan")
    _check_training_options(filename, row, spec["config"])
    if row["exit"] != 0:
        raise Bad(f"{filename}: trainer exit is {row['exit']}, expected 0")
    if row["steps_requested"] < 1:
        raise Bad(f"{filename}: steps_requested must be positive")
    if row["batch_size"] < 1 or not 0 <= row["seed"] < 10_000:
        raise Bad(f"{filename}: batch_size or seed is outside its valid range")
    learnable = row["learnable_params"]
    total = row["total_params"]
    if learnable <= 0 or total <= 0 or learnable >= total:
        raise Bad(f"{filename}: parameter counts must be positive with learnable_params < total_params")
    if spec["config"] == "lora" and learnable / total >= 0.05:
        raise Bad(f"{filename}: LoRA learnable parameters must be below 5% of total parameters")

    start = resume_step(filename, row["command"])
    if start >= row["steps_requested"]:
        raise Bad(f"{filename}: resume step {start} is not below steps_requested")
    done, loss = read_log(run, name, row["steps_requested"], start)
    if done != row["steps_requested"]:
        raise Bad(f"{filename}: the log shows {done} of {row['steps_requested']} steps")
    row["notes"] = []
    if row["steps_done"] != done or abs(row["final_loss"] - loss) > 1e-9:
        row["notes"].append(
            f"NOTE: {filename} says steps_done={row['steps_done']} final_loss={row['final_loss']}; "
            f"the log shows {done} and {loss}; the log values are used"
        )
    row["steps_done"], row["final_loss"] = done, loss

    expected_checkpoint = f"{name}-train/checkpoints/{row['steps_requested']:06d}/pretrained_model"
    if row["checkpoint"] != expected_checkpoint:
        raise Bad(f"{filename}: checkpoint is {row['checkpoint']!r}, expected {expected_checkpoint!r}")
    checkpoint_rel = Path(row["checkpoint"])
    if checkpoint_rel.is_absolute() or ".." in checkpoint_rel.parts:
        raise Bad(f"{filename}: checkpoint must stay under the run folder")
    checkpoint = run / checkpoint_rel
    try:
        if not checkpoint.resolve().is_relative_to(run.resolve()):
            raise Bad(f"{filename}: checkpoint must stay under the run folder")
    except (OSError, RuntimeError, ValueError):
        raise Bad(f"{filename}: checkpoint cannot be resolved") from None
    if not checkpoint.is_dir():
        raise Bad(f"{filename}: checkpoint folder {row['checkpoint']} is missing")
    _check_policy_files(checkpoint, filename, spec["config"], sort=sort)
    if sort:
        dataset = _check_checkpoint_json(checkpoint, "train_config.json").get("dataset")
        if not isinstance(dataset, dict) or dataset.get("episodes") != expected_episodes:
            raise Bad(f"{filename}: checkpoint train_config.json was not trained on the planned episodes")
    return row


def parse_expect(text: str) -> list[str]:
    names = text.split(",")
    if not names or any(name not in ALL_RUNS for name in names) or len(set(names)) != len(names):
        raise Bad("expect must be a non-empty comma-separated list of distinct planned run names")
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="smolvla_summary.py")
    parser.add_argument("run_dir")
    parser.add_argument("--expect", default=",".join(RUNS))
    parser.add_argument("--data", type=Path, help="the sorting dataset; required to check a sort_ run")
    args = parser.parse_args(argv)
    try:
        expected = parse_expect(args.expect)
    except Bad as problem:
        print(f"FAIL: {problem}")
        return 1
    run = Path(args.run_dir)
    if not run.is_dir():
        print(f"FAIL: {run} is not a folder")
        return 1
    rows = []
    problems = []
    for name in expected:
        try:
            rows.append(check_row(run, name, args.data))
        except Bad as problem:
            problems.append(str(problem))

    width = max([12, *(len(row["name"]) + 1 for row in rows)])
    print(
        f"{'name':<{width}}{'demos/task':>11}{'steps':>8}{'step_s':>10}{'peak_vram_gb':>15}"
        f"{'final_loss':>13}{'learnable':>13}{'total':>13}  checkpoint"
    )
    for row in rows:
        print(
            f"{row['name']:<{width}}{row['demos_per_task']:>11}{row['steps_done']:>8}"
            f"{row['step_s']:>10.3f}{row['peak_vram_gb']:>15.2f}{row['final_loss']:>13.4f}"
            f"{row['learnable_params']:>13}{row['total_params']:>13}  {row['checkpoint']}"
        )
    for row in rows:
        for note in row["notes"]:
            print(note)
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}")
        return 1
    print(f"PASS: {len(rows)} expected SmolVLA runs are complete with valid checkpoints")
    return 0


if __name__ == "__main__":
    sys.exit(main())
