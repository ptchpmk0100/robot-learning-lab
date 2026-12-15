"""Score one camera-blanking condition on the sorting task.

Needs a checkpoint fed both cameras (front and wrist): it calls `_need_both_cameras`, so a front-only checkpoint such as run H
(VQ-BeT) is refused here. Only `rll.sort_harness score --one-camera front` scores one-camera checkpoints.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from rll import sort_harness
from rll.pipe_policy import PolicyServerError
from rll.policy_harness import HarnessError, parse_policy
from rll.run_folder import new_run_folder
from rll.sort_scene import CAMERAS, EPISODE_STEPS, IMAGE_SIZE, TRAYS, SortEnv

SEED_BLOCKS = {name: sort_harness.SEED_BLOCKS[name] for name in ("dev", "tune")}


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise HarnessError(message)


class BlankedCameraView:
    """Supply replacement frames to the harness while forwarding the environment state."""

    def __init__(self, env, cameras, replacement):
        self._env = env
        self._cameras = cameras
        self._replacement = replacement

    def __getattr__(self, name):
        return getattr(self._env, name)

    def render(self, camera):
        frame = self._env.render(camera)
        if camera not in self._cameras:
            return frame
        if isinstance(self._replacement, np.ndarray):
            return self._replacement.copy()
        return np.full_like(frame, self._replacement)


def load_mean_image(path: Path) -> np.ndarray:
    """Read an RGB image or a NumPy array of RGB pixel means in the range 0–255."""
    height, width = IMAGE_SIZE
    shape_error = f"expected an RGB image of {width} by {height} pixels"
    try:
        if path.suffix.lower() == ".npy":
            pixels = np.lib.format.open_memmap(path, mode="r")
            if pixels.shape != (height, width, 3):
                raise ValueError(shape_error)
            if pixels.dtype.kind not in "uif":
                raise ValueError("expected numeric RGB pixels")
        else:
            with Image.open(path) as image:
                if image.size != (width, height):
                    raise ValueError(shape_error)
                pixels = np.asarray(image.convert("RGB"))
        if not np.all(np.isfinite(pixels)) or pixels.min() < 0 or pixels.max() > 255:
            raise ValueError("expected finite RGB pixels in the range 0–255")
        return np.rint(pixels).astype(np.uint8)
    except (OSError, ValueError, EOFError, SyntaxError, OverflowError, Image.DecompressionBombError) as err:
        raise HarnessError(f"--mean-image {str(path)!r}: {err}") from err


def _parser():
    parser = ArgumentParser(description=__doc__, prog="blank_camera.py [score]", allow_abbrev=False)
    parser.add_argument("--policy", required=True, help="do-nothing, random, expert, lerobot:DIR or pipe:COMMAND")
    parser.add_argument("--condition", choices=("none", "black", "gray"), default="none")
    parser.add_argument("--camera", choices=(*CAMERAS, "both"), default="both")
    parser.add_argument("--tray", choices=TRAYS, help="score one tray (default: all trays)")
    parser.add_argument("--seeds", choices=SEED_BLOCKS, default="dev")
    parser.add_argument("--mean-image", type=Path, help="precomputed training mean for gray as an image or RGB .npy")
    return parser


def _run(args, seed_blocks, env_factory, max_steps):
    kind, _ = parse_policy(args.policy)
    if kind == "lerobot-cuda":
        raise HarnessError("camera blanking runs on CPU; use lerobot:DIR")
    if kind == "expert" and args.seeds != "tune":
        raise HarnessError("the expert requires --seeds tune")
    if args.mean_image is not None and args.condition != "gray":
        raise HarnessError("--mean-image requires --condition gray")

    replacement = 0 if args.condition == "black" else 128
    if args.mean_image is not None:
        replacement = load_mean_image(args.mean_image)
    seeds = tuple(seed_blocks[args.seeds])
    plan = {"seeds": seeds, "trays": [args.tray] if args.tray else list(TRAYS), "video": (), "execution": {}}
    runs_dir = Path("runs")
    env = env_factory()
    nulls, problems = sort_harness._null_checks(env, plan, max_steps)
    if args.condition != "none":
        cameras = CAMERAS if args.camera == "both" else (args.camera,)
        env = BlankedCameraView(env, cameras, replacement)
    # This score does not record video, so the harness will not write to its staging path.
    rows, _, camera_map = sort_harness._score(env, args.policy, plan, runs_dir, max_steps)

    table = [f"policy {args.policy}, seeds {args.seeds} ({seeds[0]} to {seeds[-1]})",
             "condition\tcamera\ttray\tsuccess\tnull do-nothing\tnull random"]
    for row in rows:
        tray = row["tray"]
        row["null"] = null = nulls[tray]
        table.append(f"{args.condition}\t{args.camera}\t{tray}\t{row['successes']}/{row['n']}\t"
                     f"{null['do_nothing']}/{null['n']}\t{null['random']}/{null['n']}")
    table.append("null checks: " + (", ".join(problems) if problems else "pass"))
    result = {
        "task": "sort", "policy": args.policy, "condition": args.condition, "camera": args.camera,
        "mean_image": str(args.mean_image) if args.mean_image is not None else None,
        "seed_block": args.seeds, "seeds": list(seeds), "max_steps": max_steps,
        "camera_map": camera_map, "trays": rows, "null_problems": problems, "passed": not problems,
    }
    folder = new_run_folder(runs_dir, "blank-camera")
    table_text = "\n".join(table)
    (folder / "table.txt").write_text(table_text + "\n")
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(table_text)
    print(f"{'FAIL' if problems else 'PASS'}: {folder}")
    return int(bool(problems))


def main(argv=None, *, seed_blocks=SEED_BLOCKS, env_factory=SortEnv, max_steps=EPISODE_STEPS):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["score"]:
        argv = argv[1:]
    try:
        return _run(_parser().parse_args(argv), seed_blocks, env_factory, max_steps)
    except (HarnessError, PolicyServerError, OSError) as err:
        print("FAIL: " + " ".join(str(err).splitlines()))
        return 1


if __name__ == "__main__":
    sys.exit(main())
