"""Do the stored demonstration actions, replayed in the simulator, still sort the cube?

The memorize test (6 training demos) failed in closed loop although the frame check passed. This rules the export and the action
meaning in or out: it replays the actions stored with chosen demonstrations (as float64 and as float32, the dataset's type) and
reads success from the simulator, never from a status message. It exits 1 if any replay does not sort the cube.

    env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/replay_stored_actions.py --demos runs/20261211T134605Z-sort-demos --episodes 0,100,200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", required=True, help="a sort-demos run folder (tasks.json and dataset/)")
    parser.add_argument("--episodes", required=True, help="episode indices, e.g. 0,100,200")
    args = parser.parse_args(argv)
    folder = Path(args.demos)
    from rll.sort_scene import TRAYS, SortEnv, sentence_for

    trays_by_sentence = {sentence_for(tray): tray for tray in TRAYS}
    try:
        listed = json.loads((folder / "tasks.json").read_text())["episodes"]
        wanted = [int(x) for x in args.episodes.split(",")]
        rows = []
        for index in wanted:
            entry = listed[index]
            sentence, seed = entry["sentence"], entry["seed"]
            if not isinstance(sentence, str) or sentence not in trays_by_sentence:
                raise ValueError(f"episode {index} has no valid sorting sentence")
            if type(seed) is not int or seed < 0:
                raise ValueError(f"episode {index} needs a non-negative integer seed")
            tray = trays_by_sentence[sentence]
            with np.load(folder / "dataset" / entry["file"], allow_pickle=True) as data:
                targets = np.asarray(data["joint_targets"])
            if targets.ndim != 2 or targets.shape[1] != 6:
                raise ValueError(f"episode {index} needs six joint targets per step")
            if targets.dtype.kind not in "fiu" or not np.isfinite(targets).all():
                raise ValueError(f"episode {index} has nonnumeric or nonfinite joint targets")
            with np.errstate(over="ignore"):
                if not np.isfinite(targets.astype(np.float32)).all():
                    raise ValueError(f"episode {index} has joint targets outside the float32 range")
            rows.append((index, seed, tray, targets))
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError, EOFError,
            BadZipFile, UnpicklingError) as error:
        detail = " ".join(str(error).splitlines())
        print(f"FAIL: cannot read the demonstrations: {type(error).__name__}: {detail}")
        return 1
    env = SortEnv()
    failed = False
    for index, seed, tray, targets in rows:
        for dtype in (np.float64, np.float32):
            env.reset(seed, tray=tray)
            for action in targets.astype(dtype):
                env.step(np.asarray(action, dtype=float))
                if env.success():
                    break
            ok = bool(env.success())
            failed = failed or not ok
            print(f"episode {index} seed {seed} tray {tray} {dtype.__name__}: {len(targets)} stored steps, success {ok}")
    print("FAIL: a stored demonstration did not sort the cube" if failed else "PASS: every replay sorted the cube")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
