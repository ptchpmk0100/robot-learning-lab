"""Video of the scripted expert putting the green cube in the left, middle and right tray, front and wrist side by side.

Run with `memgate run 3000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/sort_video.py`.
Writes a new folder under runs/. The result printed on each frame is `env.success()`, read from the simulator.
It shows the first development seed once per tray, so it is an illustration, not a score (`rll.sort_expert check` is).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEV_SEEDS
from rll.sort_expert import SortExpert
from rll.sort_scene import EPISODE_STEPS, TRAYS, SortEnv

HEIGHT, WIDTH = 480, 640
FPS = 20                      # one frame per control step, so the video plays in real time
_AFTER_SUCCESS = 30           # frames kept after success, so the retreat is visible


def _frame(env: SortEnv, status: str) -> bytes:
    image = Image.fromarray(np.hstack([env.render(name, HEIGHT, WIDTH) for name in ("front", "wrist")]))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 2 * WIDTH, 34), fill=(20, 20, 20))
    draw.text((12, 6), f"{env.task}    {status}", fill=(255, 255, 255), font=ImageFont.load_default(size=20))
    draw.text((2 * WIDTH - 120, 6), "wrist camera", fill=(170, 170, 170), font=ImageFont.load_default(size=16))
    return image.tobytes()


def main() -> int:
    env, expert = SortEnv(), SortExpert()
    path = new_run_folder(Path("runs"), "sort-video") / "sort.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * WIDTH}x{HEIGHT}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    results = {}
    for tray in TRAYS:
        obs = env.reset(SORT_DEV_SEEDS[0], tray=tray)
        expert.reset()
        remaining = _AFTER_SUCCESS
        for _ in range(EPISODE_STEPS):
            obs = env.step(expert(obs))
            encoder.stdin.write(_frame(env, "SUCCESS" if env.success() else "running"))
            if env.success():
                remaining -= 1
                if remaining == 0:
                    break
        results[tray] = env.success()
        for _ in range(FPS):
            encoder.stdin.write(_frame(env, "SUCCESS" if results[tray] else "FAILED"))
        print(f"{tray}: {'success' if results[tray] else 'failed'}")
    encoder.stdin.close()
    if encoder.wait() != 0:
        print("error: ffmpeg failed", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
