"""Render stored place states with their target marker into foundation image files."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from teleop_il.dataset import MANIFEST, read_dataset
from teleop_il.env import IMAGE_SIZE, POLICY_CAMERA
from teleop_il.replay import IMAGES_FORMAT_VERSION, IMAGES_MANIFEST

from rll.place import MARKER_HEIGHT, PlaceEnv
from rll.run_folder import new_run_folder


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _images_name(episode_file: str) -> str:
    return "images_" + Path(episode_file).stem + ".npz"


def _read_source(source: Path):
    try:
        return read_dataset(source)
    except Exception as error:  # noqa: BLE001 - malformed third-party dataset files raise several unrelated exceptions
        raise ValueError(f"cannot read {source}: {error}") from None


def render_dataset(source: Path, runs_dir: Path) -> tuple[Path, int, int]:
    """Render `source` into a new ``<stamp>-place-images`` folder under `runs_dir`."""
    source = Path(source)
    dataset = _read_source(source)
    if not dataset.episodes:
        raise ValueError("source dataset has no episodes")
    for i, episode in enumerate(dataset.episodes):
        target = episode.initial_state.get("target")
        if np.asarray(target).shape != (2,):
            raise ValueError(f"episode {i} has no valid target in its initial state")

    out = new_run_folder(Path(runs_dir), "place-images")
    env = PlaceEnv()
    data = mujoco.MjData(env.model)
    height, width = IMAGE_SIZE
    renderer = mujoco.Renderer(env.model, height, width)
    entries = []
    try:
        for entry, episode in zip(dataset.manifest["episodes"], dataset.episodes, strict=True):
            frames = np.empty((episode.steps, height, width, 3), dtype=np.uint8)
            data.mocap_pos[0] = [*episode.initial_state["target"], MARKER_HEIGHT]
            for step in range(episode.steps):
                data.qpos[:] = episode.qpos[step]
                data.qvel[:] = episode.qvel[step]
                mujoco.mj_forward(env.model, data)
                renderer.update_scene(data, camera=POLICY_CAMERA)
                frames[step] = renderer.render()
            path = out / _images_name(entry["file"])
            with open(path, "xb") as file:
                np.savez_compressed(file, images=frames)
            entries.append({"episode_file": entry["file"], "images_file": path.name, "frames": episode.steps,
                            "sha256": _sha256(path)})
    finally:
        renderer.close()

    manifest = {"format_version": IMAGES_FORMAT_VERSION, "camera": POLICY_CAMERA, "size": [height, width],
                "source": str(source), "source_manifest_sha256": _sha256(source / MANIFEST), "episodes": entries}
    with open(out / IMAGES_MANIFEST, "x") as file:
        json.dump(manifest, file, indent=1)
    return out, len(dataset.episodes), sum(episode.steps for episode in dataset.episodes)


def _fail(message: str) -> int:
    print(f"FAIL: {message}")
    return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.place_render", description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="parent of the new run folder (default: runs)")
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        folder, episodes, frames = render_dataset(args.source, args.runs_dir)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return _fail(str(error))
    print(f"PASS: rendered {episodes} episodes and {frames} frames to {folder} in {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
