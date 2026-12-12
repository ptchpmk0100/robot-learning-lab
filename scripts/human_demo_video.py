"""Replay kept webcam sorting demonstrations into a single video."""
from __future__ import annotations

import argparse
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from teleop_il.dataset import DatasetError, Episode, read_dataset
from teleop_il.env import CONTROL_HZ

from rll.run_folder import new_run_folder
from rll.sort_replay_check import _replay
from rll.sort_scene import TRAYS, SortEnv
from rll.sort_teleop import SortDisplay

MAIN_WIDTH, PANE_WIDTH, PANE_HEIGHT = 768, 256, 192
CAPTION_HEIGHT = 72
WIDTH, HEIGHT = MAIN_WIDTH + PANE_WIDTH, CAPTION_HEIGHT + 3 * PANE_HEIGHT
WHITE, GREEN = (245, 245, 245), (112, 234, 133)
TITLE = "Human teleoperation (webcam hand tracking), replayed from the recorded episode"


def _captions(task: str, step: int, total: int, assist: bool, sorted_cube: bool | None):
    lines = [((16, 10), TITLE, WHITE), ((16, 42), task, WHITE),
             ((444, 42), f"Step {step}/{total}", WHITE)]
    if assist:
        lines.append(((616, 42), "gripper assist", GREEN))
    if sorted_cube is not None:
        result = "Cube sorted" if sorted_cube else "Cube not sorted"
        lines.append(((812, 42), result, GREEN if sorted_cube else WHITE))
    return lines


def render_frame(
    env: SortEnv, display: SortDisplay, step: int, total: int, assist: bool,
) -> Image.Image:
    """Render one post-action simulator frame, with the result on the final step."""
    marker = "active" if assist else "off"
    main = display._render(display._main, "main", marker)[:, :, ::-1]
    top = display._render(display._small, "top", marker)[:, :, ::-1]
    image = Image.new("RGB", (WIDTH, HEIGHT), (20, 20, 20))
    image.paste(Image.fromarray(main).resize((MAIN_WIDTH, 3 * PANE_HEIGHT), Image.Resampling.BILINEAR),
                (0, CAPTION_HEIGHT))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    sorted_cube = env.success() and env.is_sorted() if step == total else None
    for position, caption, color in _captions(env.task, step, total, assist, sorted_cube):
        draw.text(position, caption, fill=color, font=font)

    small_font = ImageFont.load_default(size=15)
    for row, (label, camera) in enumerate((("Top", None), ("Front", "front"), ("Wrist", "wrist_cam"))):
        pixels = top
        if camera is not None:
            display._small.update_scene(env.data, camera=camera)
            pixels = display._small.render()
        y = CAPTION_HEIGHT + row * PANE_HEIGHT
        pane = Image.fromarray(pixels).resize((PANE_WIDTH, PANE_HEIGHT), Image.Resampling.BILINEAR)
        image.paste(pane, (MAIN_WIDTH, y))
        draw.rectangle((MAIN_WIDTH + 8, y + 8, MAIN_WIDTH + 62, y + 29), fill=(20, 20, 20))
        draw.text((MAIN_WIDTH + 14, y + 10), label, fill=WHITE, font=small_font)
    return image


def _ffmpeg_command(path: Path, fps: int) -> list[str]:
    return [
        "ffmpeg", "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-threads", "2", "-f", "mp4", str(path),
    ]


def _selected_episodes(folder: Path, selection: str):
    try:
        dataset = read_dataset(folder)
    except Exception as error:  # noqa: BLE001 - malformed files can raise several reader-specific exceptions
        raise DatasetError(f"cannot read {folder}: {error}") from None
    try:
        indices = [int(part) for part in selection.split(",")]
    except ValueError:
        raise ValueError(f"--episodes expects comma-separated indices, got {selection!r}") from None
    if len(set(indices)) != len(indices):
        raise ValueError("--episodes contains duplicate indices")
    for index in indices:
        if not 0 <= index < len(dataset.episodes):
            raise ValueError(f"episode index {index} is out of range for {len(dataset.episodes)} kept episodes")
    for index in indices:
        episode = dataset.episodes[index]
        seed = dataset.manifest["episodes"][index]["seed"]
        if type(seed) is not int or seed < 0:
            raise DatasetError(f"episode {index}: seed must be a nonnegative integer")
        tray = episode.initial_state.get("target_tray", dataset.manifest.get("tray"))
        if tray is not None and (np.ndim(tray) != 0 or str(tray) not in TRAYS):
            raise DatasetError(f"episode {index}: invalid target tray {tray!r}")
        if episode.assist_active.shape != (episode.steps,) or episode.assist_active.dtype.kind != "b":
            raise DatasetError(f"episode {index}: assist_active must contain one boolean per step")
        yield index, episode, str(tray) if tray is not None else None


def _verified_episodes(env: SortEnv, selected):
    verified, skipped = [], []
    for index, episode, tray in selected:
        if episode.source not in ("human", "human+assist"):
            skipped.append(f"episode {index}: skipped (source is {episode.source!r})")
            continue
        try:
            ok = _replay(env, episode, tray)
        except (KeyError, ValueError) as error:
            raise DatasetError(f"episode {index}: {error}") from error
        if ok:
            verified.append((index, episode, env.target_tray))
        else:
            skipped.append(f"episode {index}: skipped (cube did not end sorted on replay)")
    for line in skipped:
        print(line)
    if not verified:
        raise ValueError("no selected human episode ended sorted on replay")
    return verified


def _frames(env: SortEnv, display: SortDisplay, episode: Episode, tray: str):
    env.reset(episode.seed, tray=tray)
    env.restore({**episode.initial_state, "target_tray": tray})
    for step, (target, assist) in enumerate(zip(episode.joint_targets, episode.assist_active, strict=True), 1):
        env.step(target)
        yield render_frame(env, display, step, episode.steps, bool(assist))


def _write_video(env: SortEnv, verified, path: Path, fps: int) -> None:
    # Keep four software-rendered views affordable at the recorded control rate.
    env.model.vis.quality.offsamples = 0
    partial = path.with_suffix(".mp4.part")
    with closing(SortDisplay(env)) as display, subprocess.Popen(
        _ffmpeg_command(partial, fps), stdin=subprocess.PIPE,
    ) as encoder:
        for renderer in (display._main, display._small):
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        for index, episode, tray in verified:
            for step, frame in enumerate(_frames(env, display, episode, tray), 1):
                if step == 1:
                    frame.save(path.parent / f"episode_{index:05d}-first.png")
                if step == episode.steps:
                    frame.save(path.parent / f"episode_{index:05d}-last.png")
                encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed (exit {encoder.returncode})")
    partial.rename(path)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


def main(argv=None) -> int:
    parser = _Parser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--episodes", required=True, help="comma-separated indices in the order to show")
    parser.add_argument("--fps", type=int, default=CONTROL_HZ)
    parser.add_argument("--out-name", default="human-demo", help="MP4 filename in the new run folder")
    try:
        args = parser.parse_args(argv)
        if args.fps < 1:
            raise ValueError("--fps must be positive")
        name = args.out_name
        if not name or Path(name).name != name or name == ".." or "\x00" in name:
            raise ValueError("--out-name must be a filename")
        if not name.lower().endswith(".mp4"):
            name += ".mp4"
        selected = list(_selected_episodes(args.dataset_dir, args.episodes))
        env = SortEnv()
        verified = _verified_episodes(env, selected)
        path = new_run_folder(Path("runs"), "human-demo-video") / name
        _write_video(env, verified, path, args.fps)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"FAIL: {' '.join(str(error).splitlines())}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
