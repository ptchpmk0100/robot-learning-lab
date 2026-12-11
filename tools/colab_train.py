"""Run one S1/A4 ACT training job and record a portable result."""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

PLAN = (("lift", 100), ("place", 100), ("lift", 50), ("place", 50),
        ("lift", 25), ("place", 25), ("lift", 10), ("place", 10))
TRAINER = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
# Named explicitly: left to the dataset's features, ACT also takes observation.environment_state (the cube's true pose), which a
# camera policy must not see and the harness does not send (S1/A4 smoke run).
INPUT_FEATURES = {"observation.state": {"type": "STATE", "shape": [6]},
                  "observation.images.policy": {"type": "VISUAL", "shape": [3, 96, 128]}}
OUTPUT_FEATURES = {"action": {"type": "ACTION", "shape": [6]}}
# LeRobot prints step:800 below a thousand and step:19K, step:20K from a thousand up (F11).
_STEP_LINE = re.compile(r"\bstep:(\d+(?:\.\d+)?)([KM]?)(?![\w.])")
# Only the trainer's own bar: other tqdm bars (weight loading 489/489, file fetching) must not count as steps (F13).
_PROGRESS = re.compile(r"Training:[^\r\n]*?(\d+)/(\d+) \[")
_SCALE = {"": 1, "K": 1_000, "M": 1_000_000}
_NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"

# The sorting dataset. The other training tools read it through read_sort_trays, since this file travels in every bundle.
TRAYS = ("left", "middle", "right")
SORT_SENTENCES = {tray: f"Put the green cube in the {tray} tray." for tray in TRAYS}
SORT_CAMERAS = ("observation.images.front", "observation.images.wrist")
SORT_TASKS = tuple(f"sort-{tray}" for tray in TRAYS)
SORT_REPO_ID = "local/s1_sort_images"
# ACT has no sentence input, so it is trained on one tray at a time; the cube pose is again left out.
SORT_INPUT_FEATURES = {"observation.state": {"type": "STATE", "shape": [6]},
                       **{camera: {"type": "VISUAL", "shape": [3, 240, 320]} for camera in SORT_CAMERAS}}


class SortDataError(ValueError):
    """The sorting dataset's metadata is missing, malformed or disagrees with itself."""


def _metadata(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
        raise SortDataError(f"cannot read {path} ({type(error).__name__})") from None
    if not isinstance(value, dict):
        raise SortDataError(f"{path} is not a JSON object")
    return value


def read_sort_trays(data_root: Path) -> dict[str, list[int]]:
    """Which episodes belong to which tray, from meta/rll_episodes.json, checked against LeRobot's own episode table
    (meta/episodes) and info.json. Nothing is assumed from the order of the episodes."""
    meta = Path(data_root) / "meta"
    info = _metadata(meta / "info.json")
    features = info.get("features")
    if not isinstance(features, dict):
        raise SortDataError("meta/info.json has no features object")
    for name, shape in (("observation.state", [6]), ("action", [6]),
                        *((camera, [240, 320, 3]) for camera in SORT_CAMERAS)):
        feature = features.get(name)
        if not isinstance(feature, dict) or feature.get("shape") != shape:
            raise SortDataError(f"meta/info.json: {name} is missing or does not have shape {shape}")
        if name in SORT_CAMERAS and feature.get("dtype") not in ("image", "video"):
            raise SortDataError(f"meta/info.json: {name} is not an image or video feature")
    total = info.get("total_episodes")
    if type(total) is not int or total < 1:
        raise SortDataError("meta/info.json total_episodes is not a positive integer")

    entries = _metadata(meta / "rll_episodes.json").get("episodes")
    if not isinstance(entries, list) or len(entries) != total:
        raise SortDataError(f"meta/rll_episodes.json does not list {total} episodes")
    tray_of = {sentence: tray for tray, sentence in SORT_SENTENCES.items()}
    sentences = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or type(entry.get("episode_index")) is not int or entry["episode_index"] != index:
            raise SortDataError(f"meta/rll_episodes.json: entry {index} is not episode {index}")
        sentence = entry.get("sentence")
        if entry.get("task") != "sort" or not isinstance(sentence, str) or sentence not in tray_of:
            raise SortDataError(f"meta/rll_episodes.json: episode {index} does not carry a sorting sentence")
        sentences.append(sentence)

    try:
        import pyarrow.parquet as pq

        rows = [row for path in sorted((meta / "episodes").rglob("*.parquet"))
                for row in pq.read_table(path, columns=["episode_index", "tasks"]).to_pylist()]
        table = {row["episode_index"]: row["tasks"] for row in rows}
    except Exception as error:  # noqa: BLE001 - any unreadable table is a refusal, never a traceback
        raise SortDataError(f"cannot read the meta/episodes table ({type(error).__name__}: {error})") from None
    if len(rows) != total or set(table) != set(range(total)):
        raise SortDataError(f"the meta/episodes table does not list episodes 0 to {total - 1} once each")
    wrong = next((index for index in range(total) if table[index] != [sentences[index]]), None)
    if wrong is not None:
        raise SortDataError(f"episode {wrong}: the meta/episodes table and meta/rll_episodes.json disagree")
    return {tray: [index for index in range(total) if tray_of[sentences[index]] == tray] for tray in TRAYS}


def first_of_tray(trays: dict[str, list[int]], tray: str, demos: int) -> list[int]:
    if len(trays[tray]) < demos:
        raise SortDataError(f"the dataset holds only {len(trays[tray])} demos for the {tray} tray, not {demos}")
    return trays[tray][:demos]


def episodes_of(task: str, demos: int, data_root: Path) -> list[int]:
    if task not in SORT_TASKS:
        return list(range(demos))
    return first_of_tray(read_sort_trays(data_root), task.removeprefix("sort-"), demos)


def _positive_demos(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("demos must be an integer from 1 to 100") from None
    if not 1 <= value <= 100:
        raise argparse.ArgumentTypeError("demos must be an integer from 1 to 100")
    return value


def build_command(
    task: str,
    demos: int,
    data_root: Path,
    out_dir: Path,
    *,
    steps: int = 20_000,
    batch_size: int = 8,
    seed: int = 0,
) -> list[str]:
    episodes = ",".join(str(index) for index in episodes_of(task, demos, data_root))
    sort = task in SORT_TASKS
    train_dir = Path(out_dir) / f"{task}_act_{demos}-train"
    return [
        f"--dataset.repo_id={SORT_REPO_ID if sort else f'local/s1_{task}_images'}",
        f"--dataset.root={Path(data_root)}",
        f"--dataset.episodes=[{episodes}]",
        "--policy.type=act",
        "--policy.push_to_hub=false",
        f"--policy.input_features={json.dumps(SORT_INPUT_FEATURES if sort else INPUT_FEATURES)}",
        f"--policy.output_features={json.dumps(OUTPUT_FEATURES)}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--seed={seed}",
        "--num_workers=2",
        f"--log_freq={math.gcd(200, steps)}",
        "--save_checkpoint=true",
        f"--save_freq={steps}",
        f"--output_dir={train_dir}",
    ]


def _field(line: str, name: str) -> float | None:
    match = re.search(rf"\b{re.escape(name)}:{_NUMBER}", line)
    return float(match.group(1)) if match else None


def parse_log(text: str) -> dict[str, int | float | None]:
    steps: list[int] = []
    times: list[float] = []
    peaks: list[float] = []
    losses: list[float] = []
    for line in text.splitlines():
        match = _STEP_LINE.search(line)
        if not match:
            continue
        steps.append(round(float(match.group(1)) * _SCALE[match.group(2)]))
        for name, target in (("step_s", times), ("mem_gb", peaks), ("loss", losses)):
            value = _field(line, name)
            if value is not None:
                target.append(value)
    progress = _PROGRESS.findall(text)  # tqdm's counter is exact where step:20K is rounded
    return {
        "steps_done": int(progress[-1][0]) if progress else (steps[-1] if steps else 0),
        "step_s": round(statistics.median(times), 6) if times else None,
        "peak_vram_gb": max(peaks) if peaks else None,
        "final_loss": losses[-1] if losses else None,
    }


def _tail(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-8:])[-1500:] or "(trainer printed nothing)"


def run_training(
    task: str,
    demos: int,
    data_root: Path,
    out_dir: Path,
    *,
    steps: int = 20_000,
    batch_size: int = 8,
    seed: int = 0,
    trainer: list[str] | None = None,
) -> int:
    out_dir = Path(out_dir)
    stem = f"{task}_act_{demos}"
    result_path = out_dir / f"{stem}.json"
    log_path = out_dir / f"{stem}.log"
    train_dir = out_dir / f"{stem}-train"
    existing = next((path for path in (result_path, log_path, train_dir) if path.exists()), None)
    if existing is not None:
        raise SystemExit(f"{existing} already exists; results are never overwritten")
    args = build_command(task, demos, Path(data_root), out_dir, steps=steps, batch_size=batch_size, seed=seed)
    command = [*(trainer or TRAINER), *args]
    episodes = episodes_of(task, demos, Path(data_root))
    started = time.time()
    lines: list[str] = []
    code = 1
    launch_failure = None
    try:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            assert process.stdout is not None
            for line in process.stdout:
                lines.append(line)
                if _STEP_LINE.search(line) or re.search(r"error|traceback", line, re.IGNORECASE):
                    print(line.rstrip()[:300], flush=True)
        code = process.returncode
    except OSError as error:
        launch_failure = f"could not start trainer: {error}"
        lines.append(launch_failure + "\n")
    seconds = round(time.time() - started, 1)
    text = "".join(lines)
    log_path.write_text(text)
    parsed = parse_log(text)
    checkpoint = Path(f"{stem}-train/checkpoints/{steps:06d}/pretrained_model")
    failure = launch_failure
    if code != 0 and failure is None:
        failure = _tail(text)
    row = {
        "task": task,
        "policy": "act",
        "demos": demos,
        "episodes": episodes,
        "steps_requested": steps,
        "steps_done": parsed["steps_done"],
        "batch_size": batch_size,
        "seed": seed,
        "command": command,
        "exit": code,
        "step_s": parsed["step_s"],
        "peak_vram_gb": parsed["peak_vram_gb"],
        "final_loss": parsed["final_loss"],
        "checkpoint": checkpoint.as_posix(),
        "seconds": seconds,
    }
    if failure is not None:
        row["failure"] = failure
    result_path.write_text(json.dumps(row, indent=2) + "\n")
    print(f"RESULT {task} ACT {demos}: exit={code}, steps={row['steps_done']}/{steps}, result={result_path}")
    return 0 if code == 0 and row["steps_done"] == steps else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="colab_train.py")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("plan")
    run = subparsers.add_parser("run")
    run.add_argument("--task", required=True, choices=("lift", "place", *SORT_TASKS))
    run.add_argument("--demos", required=True, type=_positive_demos)
    run.add_argument("--data", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--steps", type=int, default=20_000)
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.mode == "plan":
        for task, demos in PLAN:
            print(task, demos)
        return 0
    out = Path(args.out)
    if not out.is_dir():
        print(f"FAIL: run folder {out} does not exist")
        return 1
    data = Path(args.data)
    if not (data / "meta" / "info.json").is_file():
        print(f"FAIL: {data} is not a LeRobot dataset (no meta/info.json)")
        return 1
    if args.steps < 1 or args.batch_size < 1:
        print("FAIL: steps and batch size must be positive")
        return 1
    try:
        return run_training(args.task, args.demos, data, out, steps=args.steps,
                            batch_size=args.batch_size, seed=args.seed)
    except SortDataError as problem:
        print(f"FAIL: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
