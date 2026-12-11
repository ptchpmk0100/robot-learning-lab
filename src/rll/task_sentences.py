"""K1: one task sentence per episode, stored beside the data and checked against it.

  python -m rll.task_sentences label DATASET --task lift|place [--hold-out 0|1|2] [--runs-dir runs]
  python -m rll.task_sentences check TASKS_JSON

`label` reads a dataset folder (the foundation's format, never written to) and writes a NEW folder `<stamp>-task-sentences`
under runs/ holding `tasks.json` and `run.json`. `tasks.json` names the source folder and the SHA-256 of its manifest and
lists, per episode, the file, its SHA-256, the cube seed, the task and the sentence (a paraphrase fixed by task, seed and
position). Nothing is written if an episode does not perform the task; the sidecar that is written is then read back by
`check`, and the exit code is the check's.

`check` exits 0 only if the sidecar and the source dataset list the same episodes with the same hashes, the source is
unchanged since labelling, every sentence belongs to the registry's sentences for its task, and every episode's ARRAYS
perform the task it is labelled with (`rll.tasks`), so a wrong label cannot pass."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from teleop_il.dataset import MANIFEST, DatasetError, read_dataset

from rll.run_folder import new_run_folder
from rll.tasks import TASKS, performs, sentence_for

FORMAT_VERSION = 1
SIDECAR = "tasks.json"
_SHOWN = 10                     # problems printed in full; the count says how many there were


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _shape_problem(data) -> str | None:
    """The first way the sidecar's shape is wrong (a hand-edited or broken file), so that `_problems` can index it freely."""
    if not isinstance(data, dict):
        return "the sidecar is not a JSON object"
    source, episodes = data.get("source"), data.get("episodes")
    if not isinstance(source, dict) or not isinstance(source.get("folder"), str):
        return "source is not an object with a folder path"
    if not isinstance(episodes, list) or not all(isinstance(e, dict) for e in episodes):
        return "episodes is not a list of objects"
    if any(not isinstance(e.get("file"), str) for e in episodes):
        return "an episode entry has no file name"
    if "held_out" in data and not isinstance(data["held_out"], str):
        return "held_out is not a string"
    return None


def _problems(data: dict) -> list[str]:
    """Everything that is wrong with the sidecar `data` against its source dataset (empty means it holds)."""
    problems: list[str] = []
    shape = _shape_problem(data)
    if shape:
        return [shape]
    if data.get("format_version") != FORMAT_VERSION:
        return [f"format_version is {data.get('format_version')!r}, expected {FORMAT_VERSION}"]
    task = data.get("task")
    if not isinstance(task, str) or task not in TASKS:
        return [f"task {task!r} is not in the registry {sorted(TASKS)}"]
    held_out = data.get("held_out")
    if held_out is not None and held_out not in TASKS[task].sentences:
        problems.append(f"held_out {held_out!r} is not one of the {task} sentences")
    source = Path(data["source"]["folder"])
    if not (source / MANIFEST).exists():
        return [f"source dataset {source} has no {MANIFEST}"]
    try:
        dataset = read_dataset(source)          # also checks every episode file against the source manifest
    except DatasetError as err:
        return [f"source dataset: {err}"]
    if _sha256(source / MANIFEST) != data["source"].get("manifest_sha256"):
        problems.append("the source manifest changed since labelling (SHA-256 differs)")
    sidecar, listed = {}, [e.get("file") for e in data.get("episodes", [])]
    for file in listed:
        if listed.count(file) > 1 and f"{file} is listed twice" not in problems:
            problems.append(f"{file} is listed twice")
    for entry in data.get("episodes", []):
        sidecar[entry.get("file")] = entry
    truth = {e["file"]: (e, episode) for e, episode in zip(dataset.manifest["episodes"], dataset.episodes)}
    for file in sorted(set(truth) - set(sidecar)):
        problems.append(f"{file} is in the dataset but has no sentence")
    for file in sorted(set(sidecar) - set(truth), key=str):
        problems.append(f"{file} has a sentence but is not in the dataset")
    for file, (manifest_entry, episode) in truth.items():
        entry = sidecar.get(file)
        if entry is None:
            continue
        if entry.get("sha256") != manifest_entry["sha256"]:
            problems.append(f"{file}: sha256 differs from the source manifest")
        if entry.get("seed") != episode.seed:
            problems.append(f"{file}: seed {entry.get('seed')!r} in the sidecar, {episode.seed} in the episode")
        if entry.get("task") != task:
            problems.append(f"{file}: task {entry.get('task')!r}, the sidecar's task is {task!r}")
        if entry.get("sentence") not in TASKS[task].sentences:
            problems.append(f"{file}: sentence {entry.get('sentence')!r} is not one of the {task} sentences")
        if held_out is not None and entry.get("sentence") == held_out:
            problems.append(f"{file}: sentence is the held-out sentence {held_out!r}")
        if not performs(task, episode, entry.get("sentence")):
            problems.append(f"{file}: the episode's arrays do not perform {task!r}")
    return problems


def _report(problems: list[str], n: int, what: str) -> int:
    if problems:
        print(f"FAIL: {len(problems)} problem(s) in {what}:")
        for line in problems[:_SHOWN]:
            print(f"  {line}")
        if len(problems) > _SHOWN:
            print(f"  ... and {len(problems) - _SHOWN} more")
        return 1
    print(f"PASS: {n} episodes in {what}: every sentence is in the registry and every episode performs its task")
    return 0


def check(sidecar_path: Path) -> int:
    try:
        data = json.loads(Path(sidecar_path).read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        print(f"FAIL: cannot read {sidecar_path}: {err}")
        return 1
    try:
        problems = _problems(data)
    except Exception as err:  # noqa: BLE001  malformed input must be a failed check, never a traceback
        print(f"FAIL: cannot check {sidecar_path}: {type(err).__name__}: {err}")
        return 1
    return _report(problems, len(data["episodes"]) if _shape_problem(data) is None else 0, str(sidecar_path))


def label(dataset: Path, task: str, runs_dir: Path, argv: list[str], hold_out: int | None = None) -> int:
    started, dataset = time.time(), Path(dataset).resolve()
    try:
        source = read_dataset(dataset)
    except DatasetError as err:
        print(f"FAIL: {err}", file=sys.stderr)
        return 1
    entries = [{"file": m["file"], "sha256": m["sha256"], "seed": m["seed"], "task": task,
                "sentence": sentence_for(task, m["seed"], i, hold_out=hold_out)}
               for i, m in enumerate(source.manifest["episodes"])]
    data = {"format_version": FORMAT_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": task,
            "source": {"folder": str(dataset), "manifest_sha256": _sha256(dataset / MANIFEST)}, "episodes": entries}
    if hold_out is not None:
        data["held_out"] = TASKS[task].sentences[hold_out]
    problems = _problems(data)
    if problems:                                    # nothing is written for data that does not perform the task
        return _report(problems, len(entries), f"{dataset} labelled {task!r} (not written)")
    folder = new_run_folder(Path(runs_dir), "task-sentences")
    (folder / SIDECAR).write_text(json.dumps(data, indent=1) + "\n")
    code = check(folder / SIDECAR)
    (folder / "run.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.task_sentences", *argv],
         "dataset": str(dataset), "task": task, "n": len(entries), "seconds": time.time() - started,
         "passed": code == 0}, indent=2) + "\n")
    print(f"written to {folder}")
    return code


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="rll.task_sentences", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="write a sidecar with one sentence per episode into a new run folder")
    lab.add_argument("dataset", type=Path)
    lab.add_argument("--task", required=True, choices=sorted(TASKS))
    lab.add_argument("--hold-out", type=int, choices=range(3), help="sentence index to exclude (0, 1, or 2)")
    lab.add_argument("--runs-dir", type=Path, default=Path("runs"), help="parent of the new run folder (default: runs)")
    chk = sub.add_parser("check", help="exit 0 only if the sidecar holds against its source dataset")
    chk.add_argument("sidecar", type=Path)
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args.sidecar)
    return label(args.dataset, args.task, args.runs_dir, argv, args.hold_out)


if __name__ == "__main__":
    sys.exit(main())
