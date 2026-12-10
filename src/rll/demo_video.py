"""Render recorded demonstrations as watchable, full-resolution video clips."""
from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterable
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from teleop_il.dataset import read_dataset
from teleop_il.env import CONTROL_HZ, Env

from rll.place import MARKER_HEIGHT, PlaceEnv
from rll.run_folder import new_run_folder

FPS = CONTROL_HZ


class DemoVideoError(ValueError):
    """A refused video request; its message is safe to show after ``FAIL:``."""


def render_state_frames(
    model: mujoco.MjModel,
    camera: mujoco.MjvCamera,
    states: Iterable[tuple[np.ndarray, np.ndarray]],
    target=None,
    size: tuple[int, int] = (960, 720),
) -> np.ndarray:
    """Render stored ``(qpos, qvel)`` states with a free camera at native size.

    ``size`` is ``(width, height)``. If supplied, ``target`` is the place
    marker's two-dimensional table position.
    """
    width, height = size
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    data = mujoco.MjData(model)
    if target is not None:
        target = np.asarray(target)
        if target.shape != (2,):
            raise ValueError(f"target has shape {target.shape}, expected (2,)")
        data.mocap_pos[0] = [*target, MARKER_HEIGHT]
    renderer = mujoco.Renderer(model, height=height, width=width)
    frames = []
    try:
        for qpos, qvel in states:
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render().copy())
    finally:
        renderer.close()
    return np.stack(frames)


def _episodes(value: str, count: int) -> list[int]:
    parts = value.split(",")
    try:
        indices = [int(part) for part in parts]
    except ValueError:
        raise DemoVideoError(f"episodes must be comma-separated integers, got {value!r}") from None
    if not indices or any(not part for part in parts):
        raise DemoVideoError(f"episodes must be comma-separated integers, got {value!r}")
    if len(set(indices)) != len(indices):
        raise DemoVideoError("episode indices must not be duplicated")
    bad = next((index for index in indices if not 0 <= index < count), None)
    if bad is not None:
        raise DemoVideoError(f"episode index {bad} is out of range for a dataset with {count} episodes")
    return indices


def _size(value: str) -> tuple[int, int]:
    try:
        width_text, height_text = value.lower().split("x", maxsplit=1)
        width, height = int(width_text), int(height_text)
    except ValueError:
        raise DemoVideoError(f"size must be WIDTHxHEIGHT, got {value!r}") from None
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise DemoVideoError("video width and height must be positive even integers")
    return width, height


def _lookat(value: str) -> tuple[float, float, float]:
    try:
        result = tuple(float(part) for part in value.split(","))
    except ValueError:
        raise DemoVideoError(f"lookat must be three comma-separated numbers, got {value!r}") from None
    if len(result) != 3:
        raise DemoVideoError(f"lookat must be three comma-separated numbers, got {value!r}")
    return result


def _camera(azimuth: float, elevation: float, distance: float, lookat) -> mujoco.MjvCamera:
    if distance <= 0:
        raise DemoVideoError("camera distance must be positive")
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = azimuth
    camera.elevation = elevation
    camera.distance = distance
    camera.lookat[:] = lookat
    return camera


def _encode_video(frames: np.ndarray, path: Path) -> None:
    height, width = frames.shape[1:3]
    command = [
        "ffmpeg", "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", str(path),
    ]
    try:
        result = subprocess.run(command, input=frames.tobytes(), capture_output=True, check=False)
    except OSError as error:
        raise DemoVideoError(f"cannot run ffmpeg: {error}") from None
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()[:300]
        raise DemoVideoError(f"ffmpeg failed (exit {result.returncode}): {detail}")


def _validated_request(args):
    try:
        dataset = read_dataset(args.dataset)
    except Exception as error:  # noqa: BLE001 - malformed dataset files raise several third-party exceptions
        raise DemoVideoError(f"cannot read {args.dataset}: {error}") from None
    indices = _episodes(args.episodes, len(dataset.episodes))
    size = _size(args.size)
    lookat = _lookat(args.lookat)
    camera = _camera(args.azimuth, args.elevation, args.distance, lookat)
    selections = []
    for index in indices:
        episode = dataset.episodes[index]
        has_target = "target" in episode.initial_state
        target = episode.initial_state.get("target")
        if has_target and np.asarray(target).shape != (2,):
            raise DemoVideoError(
                f"episode {index} target has shape {np.asarray(target).shape}, expected (2,)"
            )
        selections.append((index, episode, target if has_target else None))
    return selections, size, lookat, camera


def make_videos(args) -> tuple[Path, list[dict]]:
    """Validate the request and write its selected clips into one new run folder."""
    selections, size, lookat, camera = _validated_request(args)
    folder = new_run_folder(args.runs_dir, "demo-video")
    clips = []
    for position, (index, episode, target) in enumerate(selections):
        env = PlaceEnv() if target is not None else Env()
        states = zip(episode.qpos, episode.qvel, strict=True)
        frames = render_state_frames(env.model, camera, states, target=target, size=size)
        if position == 0:
            Image.fromarray(frames[0]).save(folder / "scene.png")
        held = np.concatenate((frames, np.repeat(frames[-1:], FPS, axis=0)))
        name = f"episode_{index:05d}.mp4"
        _encode_video(held, folder / name)
        clip = {
            "file": name,
            "episode": index,
            "seed": episode.seed,
            "source": episode.source,
            "success": episode.success,
            "task": "place" if target is not None else "lift",
            "steps": episode.steps,
        }
        clips.append(clip)
        print(
            f"episode={index} seed={episode.seed} source={episode.source} "
            f"success={episode.success} clip={folder / name}"
        )
    metadata = {
        "dataset": str(args.dataset),
        "camera": {
            "azimuth": args.azimuth,
            "elevation": args.elevation,
            "distance": args.distance,
            "lookat": list(lookat),
        },
        "size": list(size),
        "fps": FPS,
        "clips": clips,
    }
    with open(folder / "videos.json", "x") as file:
        json.dump(metadata, file, indent=2)
    return folder, clips


def _fail(message: str) -> int:
    print(f"FAIL: {message}")
    return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.demo_video", description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--episodes", default="0,1,2")
    parser.add_argument("--size", default="960x720")
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-25.0)
    parser.add_argument("--distance", type=float, default=0.8)
    parser.add_argument("--lookat", default="0.2,0,0.05")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    try:
        folder, clips = make_videos(args)
    except (DemoVideoError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return _fail(str(error))
    print(f"PASS: wrote {len(clips)} clips to {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
