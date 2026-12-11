"""Build the S1 SmolVLA parameter-study table from training and harness runs.

Success is recomputed from failed seeds.  Parameters come from training output;
step time and VRAM are compared with the training log when it is present, and
the table says when that independent log is unavailable.  Harness sentence and
latency are not study columns and have no independent source in a harness run.

python -m rll.param_study table <inputs>
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

from rll.demo_curve import Bad, checkpoint_from_policy, read_harness, read_object

PLANNED = (("frozen", "frozen"), ("lora", "LoRA rank 16"), ("full", "full"))
LOG_METRICS = re.compile(r"\bstep_s:(\S+).*?\bmem_gb:(\S+)")


def _number(row: dict, field: str, source: Path) -> float | int:
    value = row.get(field)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise Bad(f"{source}: {field} must be a positive finite number")
    return value


def _training_rows(inputs: list[Path]) -> tuple[dict[str, tuple[dict, Path, Path]], list[Path]]:
    rows: dict[str, tuple[dict, Path, Path]] = {}
    harnesses = []
    for folder in inputs:
        if not folder.is_dir():
            raise Bad(f"input folder {folder} is missing")
        if (folder / "result.json").exists():
            read_harness(folder)
            harnesses.append(folder)
            continue
        found = False
        for source in sorted(folder.glob("*.json")):
            candidate = read_object(source)
            config = candidate.get("config")
            if config not in {name for name, _ in PLANNED}:
                continue
            found = True
            if config in rows:
                raise Bad(f"more than one training run for {config}")
            rows[config] = (candidate, source, folder)
        if not found:
            raise Bad(f"{folder} has no planned SmolVLA result JSON")
    return rows, harnesses


def _validate_training(config: str, row: dict, source: Path, folder: Path) -> tuple[Path, list[str]]:
    name = row.get("name")
    if not isinstance(name, str) or not name:
        raise Bad(f"{source}: name must be a non-empty string")
    if row.get("config") != config:
        raise Bad(f"{source}: config does not match its study row")
    if row.get("demos_per_task") != 100 or row.get("episodes") != list(range(200)):
        raise Bad(f"{source}: parameter-study runs require 100 demos per task, confirmed by episodes 0-199")
    params = _number(row, "learnable_params", source)
    _number(row, "peak_vram_gb", source)
    _number(row, "step_s", source)
    if not isinstance(params, int):
        raise Bad(f"{source}: learnable_params must be an integer")
    command = row.get("command")
    if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
        raise Bad(f"{source}: command must be a list of strings")
    expected_name = f"{config}_100"
    if name != expected_name:
        raise Bad(f"{source}: name must be {expected_name!r}")
    if config == "lora" and ("--policy.use_peft=true" not in command or "--peft.r=16" not in command):
        raise Bad(f"{source}: command does not independently confirm LoRA rank 16")
    if config == "full" and not {
        "--policy.freeze_vision_encoder=false",
        "--policy.train_expert_only=false",
    }.issubset(command):
        raise Bad(f"{source}: command does not independently confirm full training")
    relative = row.get("checkpoint")
    if not isinstance(relative, str) or not relative:
        raise Bad(f"{source}: checkpoint is empty")
    checkpoint = folder / relative
    if not checkpoint.is_dir():
        raise Bad(f"{source}: checkpoint folder {checkpoint} is missing")
    notes = [f"parameters come from {source.name} (the training run's own output; no model import is used)"]
    if config == "frozen":
        notes.append("frozen configuration comes from the training result; its command relies on trainer defaults")
    log = folder / f"{name}.log"
    if log.is_file():
        try:
            matches = LOG_METRICS.findall(log.read_text(errors="replace"))
        except OSError as error:
            raise Bad(f"{log} cannot be read ({type(error).__name__})") from None
        if not matches:
            raise Bad(f"{log}: no step_s/mem_gb training line")
        try:
            log_step, log_memory = map(float, matches[-1])
        except ValueError:
            raise Bad(f"{log}: final step_s/mem_gb values are malformed") from None
        if not math.isclose(row["step_s"], log_step, rel_tol=0.02) or not math.isclose(
            row["peak_vram_gb"], log_memory, rel_tol=0.02
        ):
            raise Bad(f"{source}: step_s or peak_vram_gb disagrees with {log.name}")
        notes.append(f"step time and VRAM agree with {log.name}")
    else:
        notes.append("step time and VRAM have no independent log in this input folder")
    return checkpoint, notes


def _success(checkpoint: Path, harnesses: list[Path]) -> str:
    found = {}
    for folder in harnesses:
        _, cells = read_harness(folder)
        for cell in cells:
            if cell["policy"] in {"do-nothing", "random", "expert"}:
                continue
            if cell["paraphrase"] != 0:
                continue
            if checkpoint_from_policy(cell["policy"], folder / "result.json").resolve() == checkpoint.resolve():
                if cell["task"] in found:
                    raise Bad(f"duplicate harness cell for {checkpoint} task {cell['task']}")
                found[cell["task"]] = f"{cell['successes']}/{cell['n']}"
    if set(found) != {"lift", "place"}:
        raise Bad(f"checkpoint {checkpoint} has an empty success cell: both lift and place harness results are required")
    return f"lift {found['lift']}; place {found['place']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rll.param_study")
    sub = parser.add_subparsers(dest="command", required=True)
    table = sub.add_parser("table")
    table.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        training, harnesses = _training_rows(args.inputs)
        output = [
            "| Configuration | Success | Trainable parameters | Peak VRAM | Step time |",
            "|---|---|---:|---:|---:|",
        ]
        notes = []
        missing = 0
        for config, label in PLANNED:
            if config not in training:
                missing += 1
                output.append(f"| {label} | missing | missing | missing | missing |")
                continue
            row, source, folder = training[config]
            checkpoint, row_notes = _validate_training(config, row, source, folder)
            success = _success(checkpoint, harnesses)
            output.append(
                f"| {label} | {success} | {row['learnable_params']} | {row['peak_vram_gb']:.2f} GB | "
                f"{row['step_s']:.3f} s |"
            )
            notes.extend(f"NOTE: {label}: {note}" for note in row_notes)
    except Bad as error:
        print(f"FAIL: {error}")
        return 1
    print("\n".join(output))
    for note in notes:
        print(note)
    if missing:
        print(f"FAIL: {missing} planned configurations are missing")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
