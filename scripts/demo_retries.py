"""How many demonstrations close the gripper more than once (a failed grasp and a retry)? CPU, descriptive, scores nothing.

    env -u PYTHONPATH uv run python scripts/demo_retries.py runs/<stamp>-sort-demos
    env -u PYTHONPATH uv run python scripts/demo_retries.py --seeds runs/<stamp>-sort-demos   (comma list of the retry seeds)

Reads dataset/episode_*.npz, column 5 of joint_targets (the gripper target). It must be two-valued (open, closed); a close event is a
step where it goes from the open value to the closed one. A retry demonstration has at least 2 close events. Prints the number of
episodes, how many are retries, the share. It does not split by tray. One FAIL line and exit 1 on a bad folder or
an episode whose gripper target has more than two values.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


class BadDemos(Exception):
    pass


def close_events(gripper) -> int:
    values = np.unique(np.asarray(gripper, float))
    if len(values) > 2 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise BadDemos(f"the gripper target has {len(values)} different values, expected at most 2")
    if len(values) == 1:
        return 0
    open_value, closed_value = values.max(), values.min()
    series = np.asarray(gripper, float)
    return int(np.sum((series[:-1] == open_value) & (series[1:] == closed_value)))


def retry_seeds(folder: Path) -> list[int]:
    """Seeds (from tasks.json order = episode file order) of the demonstrations with at least 2 close events."""
    import json
    try:
        episodes = json.loads((folder / "tasks.json").read_text(encoding="utf-8"))["episodes"]
        seeds = [int(entry["seed"]) for entry in episodes]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise BadDemos(f"{folder / 'tasks.json'}: {error}") from None
    files = sorted((folder / "dataset").glob("episode_*.npz"))
    if len(files) != len(seeds):
        raise BadDemos(f"{len(files)} episode files but {len(seeds)} entries in tasks.json")
    found = []
    for seed, path in zip(seeds, files, strict=True):
        with np.load(path) as data:
            events = close_events(data["joint_targets"][:, 5])
        if events >= 2:
            found.append(seed)
    return found


def count(folder: Path) -> tuple[int, int]:
    files = sorted((folder / "dataset").glob("episode_*.npz"))
    if not files:
        raise BadDemos(f"no episode_*.npz in {folder / 'dataset'}")
    retries = 0
    for path in files:
        with np.load(path) as data:
            targets = data["joint_targets"]
        if targets.ndim != 2 or targets.shape[1] != 6:
            raise BadDemos(f"{path.name}: joint_targets must be steps x 6")
        try:
            events = close_events(targets[:, 5])
        except BadDemos as error:
            raise BadDemos(f"{path.name}: {error}") from None
        retries += events >= 2
    return len(files), retries


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--seeds":
        try:
            print(",".join(str(seed) for seed in retry_seeds(Path(argv[1]))))
        except (OSError, ValueError, KeyError, BadDemos) as error:
            print("FAIL: " + " ".join(str(error).splitlines()), file=sys.stderr)
            return 1
        return 0
    if len(argv) != 1:
        print("FAIL: usage: demo_retries.py [--seeds] DEMOS_FOLDER", file=sys.stderr)
        return 1
    try:
        n, retries = count(Path(argv[0]))
    except (OSError, ValueError, KeyError, BadDemos) as error:
        print("FAIL: " + " ".join(str(error).splitlines()), file=sys.stderr)
        return 1
    print(f"{n} episodes, {retries} with at least 2 close events ({100 * retries / n:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
