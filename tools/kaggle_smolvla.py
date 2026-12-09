"""Run one S1/A6 SmolVLA training job and record a portable result."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_train import parse_log

RUNS = {
    "lora_100": {"demos": 100, "config": "lora", "batch_size": 8},
    "lora_25": {"demos": 25, "config": "lora", "batch_size": 8},
    "frozen_100": {"demos": 100, "config": "frozen", "batch_size": 8},
    "full_100": {"demos": 100, "config": "full", "batch_size": 2},
}
TRAINER = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
RENAME_MAP = {"observation.images.policy": "observation.images.camera1"}
POLICY_INPUT_FEATURES = {
    "observation.state": {"type": "STATE", "shape": [6]},
    "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.camera2": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.camera3": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 480, 640]},
    "observation.images.empty_camera_1": {"type": "VISUAL", "shape": [3, 480, 640]},
}
_PARAMETER = re.compile(r"\b(num_learnable_params|num_total_params)=(\d+)\b")


def episodes_for(demos: int) -> list[int]:
    return [*range(demos), *range(100, 100 + demos)]


def build_command(
    name: str,
    data_root: Path,
    out_dir: Path,
    *,
    steps: int = 2_000,
    batch_size: int | None = None,
    seed: int = 0,
) -> list[str]:
    if name not in RUNS:
        raise ValueError(f"unknown run name: {name}")
    spec = RUNS[name]
    batch_size = spec["batch_size"] if batch_size is None else batch_size
    episodes = ",".join(map(str, episodes_for(spec["demos"])))
    train_dir = Path(out_dir) / f"{name}-train"
    args = [
        "--dataset.repo_id=local/s1_both_images",
        f"--dataset.root={Path(data_root)}",
        f"--dataset.episodes=[{episodes}]",
        "--policy.path=lerobot/smolvla_base",
        f"--policy.input_features={json.dumps(POLICY_INPUT_FEATURES, separators=(',', ':'))}",
        "--policy.empty_cameras=2",
        f"--rename_map={json.dumps(RENAME_MAP, separators=(',', ':'))}",
        "--policy.push_to_hub=false",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--seed={seed}",
        f"--save_freq={steps}",
        "--num_workers=2",
        "--log_freq=100",
        f"--output_dir={train_dir}",
        "--policy.device=cuda",
    ]
    if spec["config"] == "lora":
        args.extend(
            [
                "--policy.freeze_vision_encoder=false",
                "--policy.train_expert_only=false",
                "--policy.use_peft=true",
                "--peft.method_type=LORA",
                "--peft.r=16",
            ]
        )
    elif spec["config"] == "full":
        args.extend(
            [
                "--policy.freeze_vision_encoder=false",
                "--policy.train_expert_only=false",
            ]
        )
    return args


def parse_parameter_counts(text: str) -> tuple[int | None, int | None]:
    values = {name: int(value) for name, value in _PARAMETER.findall(text)}
    return values.get("num_learnable_params"), values.get("num_total_params")


def _tail(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-8:])[-1500:] or "(trainer printed nothing)"


def run_training(
    name: str,
    data_root: Path,
    out_dir: Path,
    *,
    steps: int = 2_000,
    batch_size: int | None = None,
    seed: int = 0,
    trainer: list[str] | None = None,
) -> int:
    if name not in RUNS:
        raise SystemExit(f"unknown run name: {name}")
    spec = RUNS[name]
    actual_batch_size = spec["batch_size"] if batch_size is None else batch_size
    out_dir = Path(out_dir)
    result_path = out_dir / f"{name}.json"
    log_path = out_dir / f"{name}.log"
    train_dir = out_dir / f"{name}-train"
    existing = next((path for path in (result_path, log_path, train_dir) if path.exists()), None)
    if existing is not None:
        raise SystemExit(f"{existing} already exists; results are never overwritten")

    args = build_command(
        name,
        Path(data_root),
        out_dir,
        steps=steps,
        batch_size=actual_batch_size,
        seed=seed,
    )
    command = [*(trainer or TRAINER), *args]
    started = time.time()
    lines: list[str] = []
    code = 1
    launch_failure = None
    try:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                lines.append(line)
                if "step:" in line or re.search(r"error|traceback", line, re.IGNORECASE):
                    print(line.rstrip()[:300], flush=True)
        code = process.returncode
    except OSError as error:
        launch_failure = f"could not start trainer: {error}"
        lines.append(launch_failure + "\n")

    seconds = round(time.time() - started, 1)
    text = "".join(lines)
    log_path.write_text(text)
    parsed = parse_log(text)
    learnable, total = parse_parameter_counts(text)
    checkpoint = Path(f"{name}-train/checkpoints/{steps:06d}/pretrained_model")
    failure = launch_failure
    if code != 0 and failure is None:
        failure = _tail(text)
    row = {
        "name": name,
        "demos_per_task": spec["demos"],
        "episodes": episodes_for(spec["demos"]),
        "config": spec["config"],
        "steps_requested": steps,
        "steps_done": parsed["steps_done"],
        "final_loss": parsed["final_loss"],
        "step_s": parsed["step_s"],
        "peak_vram_gb": parsed["peak_vram_gb"],
        "learnable_params": learnable,
        "total_params": total,
        "batch_size": actual_batch_size,
        "seed": seed,
        "command": command,
        "exit": code,
        "checkpoint": checkpoint.as_posix(),
        "seconds": seconds,
    }
    if failure is not None:
        row["failure"] = failure
    result_path.write_text(json.dumps(row, indent=2) + "\n")
    print(
        f"RESULT {name}: exit={code}, steps={row['steps_done']}/{steps}, "
        f"result={result_path}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kaggle_smolvla.py")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("plan")
    run = subparsers.add_parser("run")
    run.add_argument("--name", required=True, choices=tuple(RUNS))
    run.add_argument("--data", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--steps", type=int, default=2_000)
    run.add_argument("--batch-size", type=int)
    run.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.mode == "plan":
        print("\n".join(RUNS))
        return 0
    out = Path(args.out)
    if not out.is_dir():
        print(f"FAIL: output folder {out} does not exist")
        return 1
    data = Path(args.data)
    if not (data / "meta" / "info.json").is_file():
        print(f"FAIL: {data} is not a LeRobot dataset (no meta/info.json)")
        return 1
    batch_size = RUNS[args.name]["batch_size"] if args.batch_size is None else args.batch_size
    if args.steps < 1 or batch_size < 1 or not 0 <= args.seed < 10_000:
        print("FAIL: steps and batch size must be positive; seed must be from 0 to 9999")
        return 1
    return run_training(
        args.name,
        data,
        out,
        steps=args.steps,
        batch_size=batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    sys.exit(main())
