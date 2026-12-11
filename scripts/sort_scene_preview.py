"""Four views of the sorting scene for a human look check: front, top, left side, right side.

Run with `memgate run 4000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/sort_scene_preview.py`.
The side views are for this picture only; the policy sees the front and wrist cameras.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw

from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEV_SEEDS
from rll.sort_scene import SortEnv

SIZE = (600, 800)                                     # height, width of one view
_LOOK_AT = (0.12, 0.0, -0.18)


def _side(azimuth: float) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.lookat[:] = _LOOK_AT
    camera.distance, camera.azimuth, camera.elevation = 1.75, azimuth, -24.0
    return camera


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args:
        print(f"error: unexpected arguments: {' '.join(args)}", file=sys.stderr)
        return 1
    try:
        env = SortEnv()
        env.reset(SORT_DEV_SEEDS[0], tray="middle")
        renderer = mujoco.Renderer(env.model, *SIZE)
        height, width = SIZE
        preview = Image.new("RGB", (2 * width, 2 * height))
        views = (("front", "front"), ("top", "top"), ("left side", _side(35.0)), ("right side", _side(145.0)))
        for index, (label, camera) in enumerate(views):
            renderer.update_scene(env.data, camera=camera)
            panel = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(panel)
            draw.rectangle((0, 0, 110, 22), fill=(20, 20, 20))
            draw.text((6, 5), label, fill=(255, 255, 255))
            preview.paste(panel, ((index % 2) * width, (index // 2) * height))
        path = new_run_folder(Path("runs"), "sort-preview") / "preview.png"
        preview.save(path)
        print(path)
        return 0
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
