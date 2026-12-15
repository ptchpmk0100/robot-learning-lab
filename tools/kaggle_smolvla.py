"""Run one Kaggle SmolVLA training job and record a portable result."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from colab_train import (
    SORT_CAMERAS,
    SORT_REPO_ID,
    TRAYS,
    first_of_tray,
    parse_log,
    read_sort_trays,
)

RUNS = {
    "lora_100": {"demos": 100, "config": "lora", "batch_size": 8},
    "lora_25": {"demos": 25, "config": "lora", "batch_size": 8},
    "frozen_100": {"demos": 100, "config": "frozen", "batch_size": 8},
    "full_100": {"demos": 100, "config": "full", "batch_size": 2},
}
# Sorting: action expert only, as frozen_100. "demos" is per tray. Kept apart from RUNS, which is the lift and place plan.
SORT_RUNS = {
    "sort_frozen_100": {"demos": 100, "config": "frozen", "batch_size": 8},
    "sort_memorize_2": {"demos": 2, "config": "frozen", "batch_size": 8},
}
ALL_RUNS = {**RUNS, **SORT_RUNS}
TRAINER = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
FP32_TRAINER = [sys.executable, str(TOOLS_DIR / "smolvla_fp32_expert.py")]
DEFAULT_SCHEDULE = (1e-4, 2.5e-6, 1000)  # SmolVLA's own lr, decay lr and warmup, as LeRobot 0.7.0 saves them
RENAME_MAP = {"observation.images.policy": "observation.images.camera1"}
POLICY_INPUT_FEATURES = {
    "observation.state": {"type": "STATE", "shape": [6]},
    "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.camera2": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.camera3": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 480, 640]},
    "observation.images.empty_camera_1": {"type": "VISUAL", "shape": [3, 480, 640]},
}
# front and wrist take the base model's first two camera slots. Only those two are declared: no blank padding camera,
# because each one is another image through the vision model (scripts/two_camera_probe.py).
SORT_RENAME_MAP = dict(zip(SORT_CAMERAS, ("observation.images.camera1", "observation.images.camera2"), strict=True))
SORT_INPUT_FEATURES = {
    key: POLICY_INPUT_FEATURES[key] for key in ("observation.state", *SORT_RENAME_MAP.values())
}
_PARAMETER = re.compile(r"\b(num_learnable_params|num_total_params)=(\d+)\b")
_SPEED = re.compile(r"\bstep_s:([-+0-9.eE]+)")
_MEMORY = re.compile(r"\bmem_gb:([-+0-9.eE]+)")


class Bad(Exception):
    pass


class FailParser(argparse.ArgumentParser):
    def error(self, message):
        raise Bad(message)


def episodes_for(demos: int) -> list[int]:
    return [*range(demos), *range(100, 100 + demos)]


def planned_episodes(name: str, data_root: Path) -> list[int]:
    """The episodes a named run trains on; for a sorting run, the first N of each tray as the dataset's metadata says."""
    demos = ALL_RUNS[name]["demos"]
    if name not in SORT_RUNS:
        return episodes_for(demos)
    trays = read_sort_trays(data_root)
    return sorted(episode for tray in TRAYS for episode in first_of_tray(trays, tray, demos))


def parse_episodes(value: str, known: list[int] | None = None) -> list[int]:
    items = value.split(",")
    if not all(re.fullmatch(r"[0-9]{1,6}", item) for item in items):
        raise Bad("episodes must be comma-separated episode numbers, for example 0,1,100,101")
    episodes = [int(item) for item in items]
    if len(set(episodes)) != len(episodes):
        raise Bad("episodes lists an episode more than once")
    held = set(episodes_for(100) if known is None else known)
    unknown = next((episode for episode in episodes if episode not in held), None)
    if unknown is not None:
        holds = "0-99 (lift) and 100-199 (place)" if known is None else f"{len(held)} sorting episodes"
        raise Bad(f"unknown episode {unknown}: the {'merged ' if known is None else ''}dataset holds {holds}")
    return episodes


def demos_per_tray(episodes: list[int], data_root: Path) -> int | None:
    """Demos of each tray among these episodes, or None when the trays differ."""
    counts = {len(set(episodes).intersection(held)) for held in read_sort_trays(data_root).values()}
    return counts.pop() if len(counts) == 1 else None


def demos_per_task(episodes: list[int]) -> int | None:
    """Demos of each task among these episodes, or None when lift (0-99) and place (100-199) differ."""
    lift = sum(episode < 100 for episode in episodes)
    return lift if 2 * lift == len(episodes) else None


def build_command(
    name: str,
    data_root: Path,
    out_dir: Path,
    *,
    steps: int = 2_000,
    batch_size: int | None = None,
    seed: int = 0,
    checkpoints: int = 1,
    save_checkpoint: bool = True,
    log_freq: int = 100,
    train_dir: Path | None = None,
    resume_checkpoint: Path | None = None,
    episodes: list[int] | None = None,
    lr: float | None = None,
    constant_lr: bool = False,
    peft_r: int | None = None,
    peft_alpha: int | None = None,
) -> list[str]:
    if name not in ALL_RUNS:
        raise ValueError(f"unknown run name: {name}")
    spec = ALL_RUNS[name]
    sort = name in SORT_RUNS
    batch_size = spec["batch_size"] if batch_size is None else batch_size
    episodes = ",".join(map(str, planned_episodes(name, data_root) if episodes is None else episodes))
    train_dir = Path(out_dir) / f"{name}-train" if train_dir is None else Path(train_dir)
    save_freq = steps // checkpoints
    args = [
        f"--dataset.repo_id={SORT_REPO_ID if sort else 'local/s1_both_images'}",
        f"--dataset.root={Path(data_root)}",
        f"--dataset.episodes=[{episodes}]",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--seed={seed}",
        f"--save_checkpoint={'true' if save_checkpoint else 'false'}",
        f"--save_freq={save_freq}",
        "--num_workers=2",
        f"--log_freq={log_freq}",
        f"--output_dir={train_dir}",
        "--policy.device=cuda",
    ]
    if resume_checkpoint is None:
        args[3:3] = [
            "--policy.path=lerobot/smolvla_base",
            "--policy.input_features="
            + json.dumps(SORT_INPUT_FEATURES if sort else POLICY_INPUT_FEATURES, separators=(",", ":")),
            f"--policy.empty_cameras={0 if sort else 2}",
            f"--rename_map={json.dumps(SORT_RENAME_MAP if sort else RENAME_MAP, separators=(',', ':'))}",
            "--policy.push_to_hub=false",
        ]
    else:
        args.extend(["--resume=true", f"--config_path={resume_checkpoint / 'pretrained_model'}"])
    if spec["config"] == "lora":
        args.extend(
            [
                "--policy.freeze_vision_encoder=false",
                "--policy.train_expert_only=false",
                "--policy.use_peft=true",
                "--peft.method_type=LORA",
            ]
        )
        if resume_checkpoint is None:  # a resumed run uses the saved adapter's rank and alpha
            args.append(f"--peft.r={16 if peft_r is None else peft_r}")
            if peft_alpha is not None:
                args.append(f"--peft.lora_alpha={peft_alpha}")
    elif spec["config"] == "full":
        args.extend(
            [
                "--policy.freeze_vision_encoder=false",
                "--policy.train_expert_only=false",
            ]
        )
    if lr is not None:
        args.append(f"--policy.optimizer_lr={lr}")
        if constant_lr:
            # a cosine schedule that ends at its peak, with no warmup, is a constant rate
            args.extend([f"--policy.scheduler_decay_lr={lr}", "--policy.scheduler_warmup_steps=0"])
    return args


def parse_parameter_counts(text: str) -> tuple[int | None, int | None]:
    values = {name: int(value) for name, value in _PARAMETER.findall(text)}
    return values.get("num_learnable_params"), values.get("num_total_params")


def _tail(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-8:])[-1500:] or "(trainer printed nothing)"


def _read_json_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise Bad(f"{path.name} is not valid JSON ({type(error).__name__})") from None
    if not isinstance(value, dict):
        raise Bad(f"{path.name} is not valid JSON (expected an object)")
    return value


def run_training(
    name: str,
    data_root: Path,
    out_dir: Path,
    *,
    steps: int = 2_000,
    batch_size: int | None = None,
    seed: int = 0,
    trainer: list[str] | None = None,
    checkpoints: int = 1,
    resume_from: Path | None = None,
    episodes: list[int] | None = None,
    lr: float | None = None,
    constant_lr: bool = False,
    peft_r: int | None = None,
    peft_alpha: int | None = None,
    fp32_expert: bool = False,
) -> int:
    if name not in ALL_RUNS:
        raise SystemExit(f"unknown run name: {name}")
    spec = ALL_RUNS[name]
    actual_batch_size = spec["batch_size"] if batch_size is None else batch_size
    out_dir = Path(out_dir)
    result_path = out_dir / f"{name}.json"
    log_path = out_dir / f"{name}.log"
    train_dir = out_dir / f"{name}-train"
    existing = next((path for path in (result_path, log_path, train_dir) if path.exists()), None)
    if existing is not None:
        raise SystemExit(f"{existing} already exists; results are never overwritten")

    sent_episodes = planned_episodes(name, Path(data_root)) if episodes is None else episodes
    if episodes is None:
        per_task = spec["demos"]
    elif name in SORT_RUNS:
        per_task = demos_per_tray(episodes, Path(data_root))
    else:
        per_task = demos_per_task(episodes)
    options = {"lr": lr, "constant_lr": constant_lr, "peft_r": peft_r, "peft_alpha": peft_alpha}
    resume_checkpoint = None
    if resume_from is not None:
        resume_from = Path(resume_from)
        fp32_expert = _resume_fp32_expert(resume_from, fp32_expert)
        lora = spec["config"] == "lora"
        resume_checkpoint = _copy_resume_checkpoint(
            resume_from, train_dir, target_steps=steps, episodes=sent_episodes, lora=lora
        )
        saved = _read_json_object(resume_checkpoint / "pretrained_model/train_config.json")
        options = _saved_training_options(saved, lora=lora)
    args = build_command(
        name,
        Path(data_root),
        out_dir,
        steps=steps,
        batch_size=actual_batch_size,
        seed=seed,
        checkpoints=checkpoints,
        resume_checkpoint=resume_checkpoint,
        episodes=episodes,
        lr=lr,
        constant_lr=constant_lr,
        peft_r=peft_r,
        peft_alpha=peft_alpha,
    )
    command = [*(trainer or (FP32_TRAINER if fp32_expert else TRAINER)), *args]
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
    if resume_checkpoint is not None:
        # a resumed trainer's progress bar counts only the steps left, so add the resume point back
        start = int(resume_checkpoint.name)
        bar = re.findall(r"Training:[^\r\n]*?(\d+)/(\d+) \[", text)
        if bar and int(bar[-1][1]) == steps - start:
            parsed["steps_done"] = start + int(bar[-1][0])
    learnable, total = parse_parameter_counts(text)
    checkpoint_rows = []
    checkpoints_dir = train_dir / "checkpoints"
    saved_steps = [
        step for step in complete_steps(checkpoints_dir)
        if (checkpoints_dir / f"{step:06d}/pretrained_model/train_config.json").is_file()
    ]
    for step in saved_steps:
        checkpoint_rows.append({
            "step": step,
            "samples": step * actual_batch_size,
            "checkpoint": f"{name}-train/checkpoints/{step:06d}/pretrained_model",
        })
    checkpoint = Path(f"{name}-train/checkpoints/{steps:06d}/pretrained_model")
    failure = launch_failure
    if code != 0 and failure is None:
        failure = _tail(text)
    row = {
        "name": name,
        "demos_per_task": per_task,
        "episodes": sent_episodes,
        "config": spec["config"],
        "fp32_expert": fp32_expert,
        **options,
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
        "checkpoints": checkpoint_rows,
        "seconds": seconds,
    }
    if failure is not None:
        row["failure"] = failure
    result_path.write_text(json.dumps(row, indent=2) + "\n")
    print(
        f"RESULT {name}: exit={code}, steps={row['steps_done']}/{steps}, "
        f"result={result_path}"
    )
    return 0 if code == 0 and row["steps_done"] == steps else 1


def _last_step(link: Path) -> int | None:
    """The step checkpoints/last names, as a link or as a folder an output copy made of it."""
    try:
        if link.is_symlink():
            name = Path(os.readlink(link)).name
            return int(name) if name.isdigit() else None
        if link.is_dir():
            step = _read_json_object(link / "training_state/training_step.json").get("step")
            return step if isinstance(step, int) and not isinstance(step, bool) else None
    except (Bad, OSError):
        return None
    return None


def complete_steps(checkpoints: Path) -> list[int]:
    """Steps whose save finished. LeRobot 0.7.0 writes training_step.json before the optimizer state and
    moves checkpoints/last only after the whole save, so a save finished if last names it or a later step.
    Without a readable last, a save finished only if a later save started (saves run one after another)."""
    if not checkpoints.is_dir():
        return []
    numbered = sorted(
        int(path.name) for path in checkpoints.iterdir()
        if path.name.isdigit() and path.is_dir() and not path.is_symlink()
    )
    limit = _last_step(checkpoints / "last")
    if limit is None:
        limit = numbered[-2] if len(numbered) > 1 else -1
    return [step for step in numbered if step <= limit]


def _check_resumed_episodes(train_config: dict, episodes: list[int]) -> None:
    dataset = train_config.get("dataset")
    saved = dataset.get("episodes") if isinstance(dataset, dict) else None
    if not isinstance(saved, list) or not all(type(item) is int for item in saved):
        raise Bad("train_config.json has no readable dataset.episodes list, so the resume cannot be checked")
    if saved != episodes:
        raise Bad(
            f"train_config.json was trained on {len(saved)} episodes and this run would send {len(episodes)} "
            "different ones; pass the same --episodes (or none) as the run being resumed"
        )


def _saved_training_options(train_config: dict, *, lora: bool) -> dict:
    """The row's lr, constant_lr, peft_r and peft_alpha for a resumed run, which keeps what its checkpoint saved."""
    try:
        lr = train_config["optimizer"]["lr"]
        decay_lr = train_config["scheduler"]["decay_lr"]
        warmup = train_config["scheduler"]["num_warmup_steps"]
        peft = train_config["peft"]
        rank, alpha = (None, None) if peft is None and not lora else (peft["r"], peft["lora_alpha"])
    except (KeyError, TypeError):
        raise Bad("train_config.json lacks an optimizer, scheduler or PEFT field that a resume keeps") from None
    if not (
        all(type(value) is float and math.isfinite(value) for value in (lr, decay_lr))
        and lr > 0
        and type(warmup) is int
        and (peft is None or type(rank) is int)
        and (alpha is None or type(alpha) is int)
    ):
        raise Bad("train_config.json has a malformed optimizer, scheduler or PEFT value")
    default = (lr, decay_lr, warmup) == DEFAULT_SCHEDULE
    return {
        "lr": None if default else lr,
        "constant_lr": decay_lr == lr and warmup == 0,
        "peft_r": rank,
        "peft_alpha": alpha,
    }


def _resume_fp32_expert(previous_train_dir: Path, requested: bool) -> bool:
    if not previous_train_dir.name.endswith("-train"):
        return requested
    result = previous_train_dir.with_name(previous_train_dir.name.removesuffix("-train") + ".json")
    if not result.exists():
        return requested
    saved = _read_json_object(result).get("fp32_expert", False)
    if type(saved) is not bool:
        raise Bad(f"{result.name}: fp32_expert must be a boolean")
    if requested and not saved:
        raise Bad("--fp32-expert cannot change on --resume-from")
    return saved


def _copy_resume_checkpoint(
    previous_train_dir: Path, train_dir: Path, *, target_steps: int, episodes: list[int], lora: bool = False
) -> Path:
    checkpoints = previous_train_dir / "checkpoints"
    if not checkpoints.is_dir():
        raise Bad(f"resume folder {previous_train_dir} has no checkpoints folder")
    candidates = [
        checkpoints / f"{step:06d}" for step in complete_steps(checkpoints)
        if (checkpoints / f"{step:06d}/pretrained_model/train_config.json").is_file()
        and (checkpoints / f"{step:06d}/training_state/training_step.json").is_file()
    ]
    if not candidates:
        raise Bad(f"resume folder {previous_train_dir} has no complete saved checkpoint")
    source = candidates[-1]
    step = int(source.name)
    train_config = _read_json_object(source / "pretrained_model/train_config.json")
    training_state = _read_json_object(source / "training_state/training_step.json")
    saved_step = training_state.get("step")
    if not isinstance(saved_step, int) or isinstance(saved_step, bool) or saved_step != step:
        raise Bad(f"training_step.json step {training_state.get('step')!r} does not match folder step {step}")
    if step >= target_steps:
        raise Bad(f"resume checkpoint step {step} must be below requested steps {target_steps}")
    _check_resumed_episodes(train_config, episodes)
    _saved_training_options(train_config, lora=lora)  # refuse an unreadable one before anything is copied
    # a killed session never reached its frame check, so carry every earlier save point's weights along;
    # their optimizer state is left behind (about 0.4 of 1.3 GB each; Kaggle keeps about 20 GB of output)
    for earlier in complete_steps(checkpoints):
        model = checkpoints / f"{earlier:06d}/pretrained_model"
        if earlier < step and model.is_dir():
            shutil.copytree(model, train_dir / "checkpoints" / f"{earlier:06d}/pretrained_model")
    destination = train_dir / "checkpoints" / source.name
    shutil.copytree(source, destination)
    # the copy is complete: say so the way LeRobot does, in case this session ends before its first save
    (train_dir / "checkpoints/last").symlink_to(source.name)
    return destination


def _speed_metrics(text: str) -> tuple[float | None, float | None]:
    times = [float(value) for value in _SPEED.findall(text)]
    memories = [float(value) for value in _MEMORY.findall(text)]
    timed = times[1:] if len(times) > 1 else times
    return (statistics.median(timed) if timed else None, max(memories) if memories else None)


def run_speed(
    name: str,
    data_root: Path,
    out_dir: Path,
    *,
    batches: list[int],
    steps: int,
    hours: float,
    trainer: list[str] | None = None,
    fp32_expert: bool = False,
) -> int:
    out_dir = Path(out_dir)
    result_path = out_dir / "speed.json"
    if result_path.exists():
        raise Bad(f"{result_path} already exists; results are never overwritten")
    trainer = trainer or (FP32_TRAINER if fp32_expert else TRAINER)
    rows = []
    for batch in batches:
        folder = out_dir / f"speed-b{batch}"
        folder.mkdir()
        command = [
            *trainer,
            *build_command(
                name, data_root, out_dir, steps=steps, batch_size=batch,
                checkpoints=1, save_checkpoint=False, log_freq=max(1, min(10, steps)),
                train_dir=folder / "train",
            ),
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            exit_code = completed.returncode
            text = completed.stdout + completed.stderr
        except OSError as error:
            exit_code = 1
            text = f"could not start trainer: {error}\n"
        (folder / "train.log").write_text(text)
        step_s, peak = _speed_metrics(text)
        steps_done = parse_log(text)["steps_done"]
        completed_all_steps = exit_code == 0 and steps_done == steps
        samples_s = None if not completed_all_steps or step_s is None or step_s <= 0 else batch / step_s
        row = {
            "batch": batch,
            "exit": exit_code,
            "steps_done": steps_done,
            "step_s": step_s,
            "samples_per_second": samples_s,
            "peak_vram_gb": peak,
            "command": command,
        }
        if exit_code:
            row["failure"] = _tail(text)
        elif steps_done != steps:
            row["failure"] = f"trainer completed {steps_done}/{steps} requested steps"
        rows.append(row)
        print(
            f"SPEED batch={batch}: exit={exit_code} step_s={step_s} "
            f"samples/s={samples_s} peak_vram_gb={peak}"
        )
    working = [row for row in rows if row["samples_per_second"] is not None]
    result = {"name": name, "fp32_expert": fp32_expert, "batches": rows}
    if not working:
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        print("FAIL: no batch size completed successfully")
        return 1
    best = max(working, key=lambda row: row["samples_per_second"])
    recommended_steps = math.floor(hours * 3600 * 0.85 / best["step_s"] / 5) * 5
    recommendation = {
        "batch": best["batch"],
        "steps": recommended_steps,
        "samples": recommended_steps * best["batch"],
    }
    result.update(steps_per_test=steps, hours=hours, recommendation=recommendation)
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"RECOMMEND: batch={recommendation['batch']} steps={recommendation['steps']} "
        f"samples={recommendation['samples']}"
    )
    return 0


def bundle(merge_folder: Path, out_zip: Path, *, root: Path | None = None, sort: bool = False) -> int:
    """Zip a lift+place merge folder, or with `sort` a sorting export folder (its run.json is stored as export.json)."""
    merge_folder, out_zip = Path(merge_folder), Path(out_zip)
    record, stored = ("run.json", "export.json") if sort else ("merge.json", "merge.json")
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    if out_zip.exists():
        raise Bad(f"{out_zip} already exists; bundles are never overwritten")
    if not (merge_folder / "dataset/meta/info.json").is_file() or not (merge_folder / record).is_file():
        raise Bad(f"{merge_folder} must contain dataset/meta/info.json and {record}")
    _read_json_object(merge_folder / record)
    _read_json_object(merge_folder / "dataset/meta/info.json")
    if sort:
        read_sort_trays(merge_folder / "dataset")
    tool_names = (
        "kaggle_smolvla.py", "colab_train.py", "smolvla_summary.py",
        "frame_check.py", "learning_bar.py", "lerobot_policy_server.py",
        "smolvla_fp32_expert.py",
    )
    sources = [(root / "tools" / name, Path("tools") / name) for name in tool_names]
    sources.extend(
        (root / "scripts" / name, Path("scripts") / name)
        for name in ("expert_unchanged_share.py", "check_trainable_dtypes.py")
    )
    sources.extend((root / "src/rll" / name, Path("src/rll") / name) for name in ("run_folder.py", "policy_wire.py"))
    missing = next((source for source, _ in sources if not source.is_file()), None)
    if missing is not None:
        raise Bad(f"required bundle file is missing: {missing}")
    with zipfile.ZipFile(out_zip, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(merge_folder / record, stored)
        for path in sorted((merge_folder / "dataset").rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(merge_folder).as_posix())
        for source, target in sources:
            archive.write(source, target.as_posix())
    print(f"BUNDLE: {out_zip}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = FailParser(prog="kaggle_smolvla.py")
    subparsers = parser.add_subparsers(dest="mode", required=True, parser_class=FailParser)
    subparsers.add_parser("plan")
    run = subparsers.add_parser("run")
    run.add_argument("--name", required=True, choices=tuple(ALL_RUNS))
    run.add_argument("--data", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--steps", type=int, default=2_000)
    run.add_argument("--batch-size", type=int)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--checkpoints", type=int, default=1)
    run.add_argument("--resume-from")
    run.add_argument("--fp32-expert", action="store_true", help="train the SmolVLA action expert in fp32")
    run.add_argument("--episodes", help="train on these episodes only, e.g. 0,1,100,101 (default: the run's demos)")
    run.add_argument("--lr", type=float, help="peak learning rate (default: the policy's own)")
    run.add_argument("--constant-lr", action="store_true", help="hold --lr: no warmup and no decay")
    run.add_argument("--peft-r", type=int, help="LoRA rank (LoRA runs only, default 16)")
    run.add_argument("--peft-alpha", type=int, help="LoRA alpha (LoRA runs only, default: PEFT's own)")
    speed = subparsers.add_parser("speed")
    speed.add_argument("--name", required=True, choices=tuple(ALL_RUNS))
    speed.add_argument("--data", required=True)
    speed.add_argument("--out", required=True)
    speed.add_argument("--batches", default="8,32,64")
    speed.add_argument("--steps", type=int, default=100)
    speed.add_argument("--hours", type=float, default=8)
    speed.add_argument("--fp32-expert", action="store_true", help="train the SmolVLA action expert in fp32")
    pack = subparsers.add_parser("bundle")
    source = pack.add_mutually_exclusive_group(required=True)
    source.add_argument("--merge", help="a lift+place merge folder")
    source.add_argument("--sort-export", help="a sorting LeRobot export folder")
    pack.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
        if args.mode == "plan":
            print("\n".join(RUNS))
            return 0
        if args.mode == "bundle":
            if args.sort_export is not None:
                return bundle(Path(args.sort_export), Path(args.out), sort=True)
            return bundle(Path(args.merge), Path(args.out))
        out = Path(args.out)
        if not out.is_dir():
            raise Bad(f"output folder {out} does not exist")
        data = Path(args.data)
        if not (data / "meta" / "info.json").is_file():
            raise Bad(f"{data} is not a LeRobot dataset (no meta/info.json)")
        _read_json_object(data / "meta/info.json")
        if args.mode == "speed":
            try:
                batches = [int(value) for value in args.batches.split(",")]
            except ValueError:
                raise Bad("batches must be comma-separated positive integers") from None
            if not batches or len(set(batches)) != len(batches) or any(value < 1 for value in batches):
                raise Bad("batches must be distinct comma-separated positive integers")
            if args.steps < 1 or not math.isfinite(args.hours) or args.hours <= 0:
                raise Bad("steps and hours must be positive")
            return run_speed(
                args.name, data, out, batches=batches, steps=args.steps, hours=args.hours, fp32_expert=args.fp32_expert,
            )
        batch_size = ALL_RUNS[args.name]["batch_size"] if args.batch_size is None else args.batch_size
        if args.steps < 1 or batch_size < 1 or not 0 <= args.seed < 10_000:
            raise Bad("steps and batch size must be positive; seed must be from 0 to 9999")
        if args.checkpoints < 1 or args.steps % args.checkpoints:
            raise Bad("checkpoints must be positive and steps must be a multiple of checkpoints")
        resume_from = Path(args.resume_from) if args.resume_from else None
        if resume_from is not None and not resume_from.is_dir():
            raise Bad(f"resume folder {resume_from} does not exist")
        known = None
        if args.name in SORT_RUNS:
            known = [episode for held in read_sort_trays(data).values() for episode in held]
        episodes = None if args.episodes is None else parse_episodes(args.episodes, known)
        if args.lr is not None and not (math.isfinite(args.lr) and args.lr > 0):
            raise Bad("lr must be a positive number")
        if args.constant_lr and args.lr is None:
            raise Bad("--constant-lr needs --lr")
        lora_options = [value for value in (args.peft_r, args.peft_alpha) if value is not None]
        if lora_options and ALL_RUNS[args.name]["config"] != "lora":
            raise Bad("--peft-r and --peft-alpha are for LoRA runs only")
        if any(value < 1 for value in lora_options):
            raise Bad("--peft-r and --peft-alpha must be positive")
        if resume_from is not None and (args.lr is not None or lora_options):
            # LeRobot 0.7.0 keeps the saved optimizer, scheduler and adapter on resume
            raise Bad("--lr, --constant-lr, --peft-r and --peft-alpha cannot change on --resume-from")
        return run_training(
            args.name, data, out, steps=args.steps, batch_size=batch_size, seed=args.seed,
            checkpoints=args.checkpoints, resume_from=resume_from, episodes=episodes, lr=args.lr,
            constant_lr=args.constant_lr, peft_r=args.peft_r, peft_alpha=args.peft_alpha,
            fp32_expert=args.fp32_expert,
        )
    except (Bad, OSError, ValueError) as problem:
        print(f"FAIL: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
