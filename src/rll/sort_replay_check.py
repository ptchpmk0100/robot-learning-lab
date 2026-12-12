"""Replay stored sorting demonstrations and check the final simulator state."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
from teleop_il.dataset import MANIFEST, DatasetError, Episode, read_dataset

from rll.run_folder import new_run_folder
from rll.sort_scene import TRAYS, SortEnv, sentence_for
from rll.task_sentences import SIDECAR


def _named_trays(folder: Path, entries: list[dict]) -> dict[str, str]:
    # Scripted demos can override the seed's tray. Their per-episode names live in the task sidecar.
    path = folder / SIDECAR
    if not path.exists() and folder.name == "dataset":
        path = folder.parent / SIDECAR
    if not path.exists():
        return {}
    labels = json.loads(path.read_text())["episodes"]
    if not isinstance(labels, list):
        raise DatasetError(f"{path}: expected an episodes list")
    trays_by_sentence = {sentence_for(tray): tray for tray in TRAYS}
    seeds = {entry["file"]: entry["seed"] for entry in entries}
    trays = {}
    for label in labels:
        if not isinstance(label, dict):
            raise DatasetError(f"{path}: expected an episode object")
        file, seed, sentence = label.get("file"), label.get("seed"), label.get("sentence")
        if (not isinstance(file, str) or file in trays or type(seed) is not int or seeds.get(file) != seed
                or not isinstance(sentence, str) or sentence not in trays_by_sentence):
            raise DatasetError(f"{path}: invalid sorting label for {file!r}")
        trays[file] = trays_by_sentence[sentence]
    if trays.keys() != seeds.keys():
        raise DatasetError(f"{path}: expected a sorting label for every episode")
    return trays


def _replay(env: SortEnv, episode: Episode, tray: str | None, executed: np.ndarray | None = None) -> bool:
    env.reset(episode.seed, tray=tray)
    initial = {**episode.initial_state, "target_tray": env.target_tray}
    for key in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
        values = initial[key]
        if values.shape != getattr(env.data, key).shape or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise DatasetError(f"invalid initial {key}")
    if not np.isfinite(initial["time"]) or initial["time"] < 0 or initial["hold_steps"] < 0:
        raise DatasetError("invalid initial time or hold count")
    targets = episode.joint_targets
    if targets.dtype.kind not in "iuf" or not np.isfinite(targets).all():
        raise DatasetError("joint_targets must be finite real numbers")
    if executed is not None:
        if executed.shape != targets.shape or executed.dtype.kind not in "iuf" or not np.isfinite(executed).all():
            raise DatasetError(f"executed_targets must have shape {targets.shape} and contain finite real numbers")
        targets = executed
    env.restore(initial)
    for action in targets:
        env.step(action)
    return env.success() and env.is_sorted()


def _check(folder: Path) -> list[dict]:
    dataset = read_dataset(folder)
    entries = dataset.manifest["episodes"]
    if not entries:
        raise DatasetError(f"{MANIFEST} contains no episodes")
    trays = _named_trays(folder, entries)
    env = SortEnv()
    results = []
    for index, (entry, episode) in enumerate(zip(entries, dataset.episodes, strict=True)):
        name, seed = entry["file"], entry["seed"]
        try:
            if type(seed) is not int or seed < 0:
                raise DatasetError("seed must be a nonnegative integer")
            # The reader converts the stored seed to int, which can hide the original array shape or dtype.
            with np.load(folder / name, allow_pickle=False) as archive:
                stored_seed = archive["seed"]
                if stored_seed.ndim != 0 or stored_seed.dtype.kind not in "iu":
                    raise DatasetError("stored seed must be an integer scalar")
                executed = archive.get("executed_targets")
            tray = trays.get(name, episode.initial_state.get("target_tray", dataset.manifest.get("tray")))
            if tray is not None and (np.ndim(tray) != 0 or str(tray) not in TRAYS):
                raise DatasetError(f"invalid target tray {tray!r}")
            ok = _replay(env, episode, str(tray) if tray is not None else None, executed)
        except (KeyError, ValueError) as error:
            raise DatasetError(f"{name}: {error}") from error
        results.append({"index": index, "file": name, "seed": seed, "tray": env.target_tray, "replayed_ok": ok})
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.sort_replay_check", description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--min-fraction", type=float, default=0.95)
    args = parser.parse_args(argv)
    if not 0 <= args.min_fraction <= 1:
        print("FAIL: --min-fraction must be between 0 and 1", file=sys.stderr)
        return 1

    result = {"dataset": str(args.dataset_dir.resolve()), "min_fraction": args.min_fraction, "passed": False}
    try:
        episodes = _check(args.dataset_dir)
    except (AttributeError, BadZipFile, EOFError, IndexError, KeyError, OSError, OverflowError,
            RuntimeError, TypeError, ValueError, ZlibError) as error:
        # The dataset reader can raise JSON, NumPy or ZIP errors before it has an Episode to validate.
        message = " ".join(str(error).splitlines())
        lines = [f"FAIL: {args.dataset_dir}: {message}"]
        result["error"] = lines[0]
    else:
        total = len(episodes)
        replayed = sum(row["replayed_ok"] for row in episodes)
        fraction = replayed / total
        result.update(episodes=episodes, total=total, replayed=replayed, fraction=fraction,
                      passed=fraction >= args.min_fraction)
        lines = [f"episode {row['index']} seed {row['seed']} ({row['file']}): "
                 f"replayed {'ok' if row['replayed_ok'] else 'not ok'}" for row in episodes]
        lines.append(f"replayed {replayed} of {total}")
        if not result["passed"]:
            failed = ", ".join(f"{row['file']} (seed {row['seed']})" for row in episodes if not row["replayed_ok"])
            lines.append(f"FAIL: replay fraction below {args.min_fraction:g}; did not replay: {failed}")

    output = "\n".join(lines) + "\n"
    run = new_run_folder(Path("runs"), "sort-replay-check")
    (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (run / "output.txt").write_text(output)
    print(output, end="", file=sys.stderr if "error" in result else sys.stdout)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
