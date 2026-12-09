"""S1/A1 Colab spike runner. Standard library only, so it runs on a fresh Colab session before anything else is installed.

    python colab_spike.py env  --out RUN_DIR
    python colab_spike.py load --data DATASET_DIR --out RUN_DIR
    python colab_spike.py run  --policy {act,smolvla_full,smolvla_lora,diffusion_smoke} --data DATASET_DIR --out RUN_DIR

`env` writes env.json (versions, GPU). `load` opens the dataset with LeRobot's own loader and writes dataset_load.json.
`run` calls LeRobot's trainer for a few steps and writes <policy>.json and <policy>.log. A trainer that crashes is a
finding, not an error: it is recorded with its reason, and this script still exits 0 so the next notebook cell runs.
What counts as success is what the trainer logged (step lines with a memory field), never its exit status alone.
peak_vram_gb is the trainer's own `torch.cuda.max_memory_allocated()` in GiB (tensor memory, not the CUDA context).
step_s is the median of the trainer's logged per-step times over its 20-step windows, without the first window (warm-up)
when there are three or more.
Check the finished folder with `python tools/spike_summary.py RUN_DIR`.

I set the architecture and acceptance checks; assistants help suggest code for repetitive tasks only; I reviewed and ran it."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

DATASET_REPO_ID = "local/s1_lift_images"
LOG_FREQ = 20
TRAINER = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
CAMERA_RENAME = {"observation.images.policy": "observation.images.camera1"}

_SMOLVLA_BASE = [
    "--policy.path=lerobot/smolvla_base",
    "--policy.empty_cameras=2",
    f"--rename_map={json.dumps(CAMERA_RENAME)}",
    "--policy.freeze_vision_encoder=false",
    "--policy.train_expert_only=false",
]
# name -> (policy arguments, default steps, default batch size)
POLICIES: dict[str, tuple[list[str], int, int]] = {
    "act": (["--policy.type=act"], 200, 8),
    "smolvla_full": (_SMOLVLA_BASE, 200, 8),
    "smolvla_lora": (_SMOLVLA_BASE + ["--policy.use_peft=true", "--peft.method_type=LORA", "--peft.r=16"], 200, 8),
    "diffusion_smoke": (["--policy.type=diffusion"], 50, 16),
}

_FIELD = r"{}:([0-9]+(?:\.[0-9]+)?)"
_STEP_LINE = re.compile(r"\bstep:(\d+)\b.*\bstep_s:")


def _fields(line: str, name: str) -> float | None:
    match = re.search(_FIELD.format(name), line)
    return float(match.group(1)) if match else None


def parse_train_log(text: str) -> dict:
    """Read the trainer's step lines. Lines that do not look like step lines are ignored."""
    step_times, peaks, last_step = [], [], None
    for line in text.splitlines():
        match = _STEP_LINE.search(line)
        if not match:
            continue
        last_step = int(match.group(1))
        step_s = _fields(line, "step_s")
        if step_s is not None:
            step_times.append(step_s)
        mem = _fields(line, "mem_gb")
        if mem is not None:
            peaks.append(mem)
    counted = step_times[1:] if len(step_times) >= 3 else step_times
    params = re.search(r"num_learnable_params=(\d+)", text)
    return {
        "windows": len(step_times),
        "peak_vram_gb": max(peaks) if peaks else None,
        "step_s": round(statistics.median(counted), 6) if counted else None,
        "last_step": last_step,
        "learnable_params": int(params.group(1)) if params else None,
    }


def build_command(policy: str, *, data_root: Path, out_dir: Path, steps: int | None = None,
                  batch_size: int | None = None, device: str = "cuda") -> list[str]:
    if policy not in POLICIES:
        raise SystemExit(f"unknown policy {policy!r}; choose from {', '.join(POLICIES)}")
    policy_args, default_steps, default_batch = POLICIES[policy]
    return [
        f"--dataset.repo_id={DATASET_REPO_ID}",
        f"--dataset.root={data_root}",
        *policy_args,
        f"--policy.device={device}",
        "--policy.push_to_hub=false",
        f"--steps={steps or default_steps}",
        f"--batch_size={batch_size or default_batch}",
        f"--log_freq={LOG_FREQ}",
        "--num_workers=2",
        "--seed=0",
        "--save_checkpoint=false",
        f"--output_dir={Path(out_dir) / (policy + '-train')}",
    ]


def run_policy(policy: str, *, data_root: Path, out_dir: Path, steps: int | None = None, batch_size: int | None = None,
               device: str = "cuda", trainer: list[str] | None = None) -> int:
    out_dir = Path(out_dir)
    result_path, log_path = out_dir / f"{policy}.json", out_dir / f"{policy}.log"
    if result_path.exists() or log_path.exists():
        raise SystemExit(f"{result_path} already exists; results are never overwritten. Use a new run folder.")
    args = build_command(policy, data_root=Path(data_root), out_dir=out_dir, steps=steps, batch_size=batch_size,
                         device=device)
    command = [*(trainer or TRAINER), *args]
    started = time.time()
    lines = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            lines.append(line)
            if _STEP_LINE.search(line) or re.search(r"error|Traceback", line, re.IGNORECASE):
                print(line.rstrip()[:300], flush=True)   # progress: step lines and errors only, the full log goes to the file
    seconds = round(time.time() - started, 1)
    text = "".join(lines)
    log_path.write_text(text)
    parsed = parse_train_log(text)
    code = proc.returncode
    failure = None
    if code == 0 and (parsed["step_s"] is None or parsed["peak_vram_gb"] is None):
        code = 1
        failure = "no metric lines with step_s and mem_gb in the trainer log: " + _tail(text)
    elif code != 0:
        failure = _tail(text)
    row = {
        "policy": policy,
        "peak_vram_gb": parsed["peak_vram_gb"] if code == 0 else None,
        "step_s": parsed["step_s"] if code == 0 else None,
        "exit": code,
        "steps": steps or POLICIES[policy][1],
        "batch_size": batch_size or POLICIES[policy][2],
        "windows": parsed["windows"],
        "learnable_params": parsed["learnable_params"],
        "seconds": seconds,
        "command": command,
    }
    if failure is not None:
        row["failure"] = failure
    result_path.write_text(json.dumps(row, indent=2))
    status = "ok" if code == 0 else f"FAILED (exit {code})"
    print(f"RESULT {policy}: {status} peak_vram_gb={row['peak_vram_gb']} step_s={row['step_s']} "
          f"in {seconds}s; log {log_path}")
    if failure:
        print(f"  reason: {failure}")
    return 0


_PROGRESS_BAR = re.compile(r"Training:\s+\d+%\|[^\]]*\]")


def _tail(text: str, lines: int = 8) -> str:
    text = _PROGRESS_BAR.sub("", text)
    kept = [line for line in text.splitlines() if line.strip()][-lines:]
    return " | ".join(kept)[-1500:] or "(trainer printed nothing)"


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def write_env(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    env = {"python": sys.version.split()[0]}
    for key, package in (("lerobot", "lerobot"), ("transformers", "transformers"), ("peft", "peft"),
                         ("diffusers", "diffusers"), ("numpy", "numpy")):
        env[key] = _version(package)
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env["gpu_name"] = props.name
            env["gpu_total_gb"] = round(props.total_memory / 1024**3, 2)
        else:
            env["gpu_name"] = None
            env["gpu_total_gb"] = None
    except ImportError:
        env["torch"] = None
        env["gpu_name"] = None
        env["gpu_total_gb"] = None
    (out_dir / "env.json").write_text(json.dumps(env, indent=2))
    return env


def load_dataset_check(data_root: Path, out_dir: Path) -> dict:
    """Open the export with LeRobot's loader and record what a training batch looks like."""
    from lerobot.datasets import LeRobotDataset
    dataset = LeRobotDataset(DATASET_REPO_ID, root=Path(data_root))
    sample = dataset[0]
    image = sample["observation.images.policy"]
    row = {
        "n_episodes": int(dataset.num_episodes),
        "n_frames": int(dataset.num_frames),
        "image_shape": list(image.shape),
        "image_dtype": str(image.dtype),
        "sample_keys": sorted(sample.keys()),
        "task_example": sample.get("task"),
    }
    (Path(out_dir) / "dataset_load.json").write_text(json.dumps(row, indent=2))
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="colab_spike.py", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("env", "load", "run"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, help="the run folder, created by the notebook (new each session)")
        if name in ("load", "run"):
            p.add_argument("--data", required=True, help="the unpacked LeRobot dataset folder")
        if name == "run":
            p.add_argument("--policy", required=True, choices=sorted(POLICIES))
            p.add_argument("--steps", type=int, default=None)
            p.add_argument("--batch-size", type=int, default=None)
            p.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if not out.is_dir():
        print(f"FAIL: run folder {out} does not exist")
        return 1
    if args.mode == "env":
        print(json.dumps(write_env(out), indent=2))
        return 0
    if not (Path(args.data) / "meta" / "info.json").is_file():
        print(f"FAIL: {args.data} is not a LeRobot dataset (no meta/info.json)")
        return 1
    if args.mode == "load":
        print(json.dumps(load_dataset_check(Path(args.data), out), indent=2))
        return 0
    return run_policy(args.policy, data_root=Path(args.data), out_dir=out, steps=args.steps,
                      batch_size=args.batch_size, device=args.device)


if __name__ == "__main__":
    sys.exit(main())
