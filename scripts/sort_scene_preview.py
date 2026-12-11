"""Run with `memgate run 4000 -- env -u PYTHONPATH MUJOCO_GL=egl uv run python scripts/sort_scene_preview.py`."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from teleop_il.ik import ArmController, _align_axis_down

from rll.run_folder import new_run_folder
from rll.seeds import SORT_DEV_SEEDS
from rll.sort_scene import IMAGE_SIZE, SORT_HOME, TARGET_OBJECT, SortEnv


def _hover_joints(target: np.ndarray) -> np.ndarray:
    controller = ArmController()
    controller._home_q[:] = SORT_HOME
    data = mujoco.MjData(controller._model)
    data.qpos[:] = SORT_HOME
    mujoco.mj_forward(controller._model, data)
    site = mujoco.mj_name2id(controller._model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    controller._home_position = data.site_xpos[site].copy()
    controller._home_rotation = _align_axis_down(data.site_xmat[site].reshape(3, 3).copy())
    controller._home_yaw = math.atan2(controller._home_position[1], controller._home_position[0])
    controller.reset(SORT_HOME)
    joints = np.array(SORT_HOME)
    for step in range(1, 31):
        point = controller.home_position + (target - controller.home_position) * step / 30
        joints = controller.track(point, 20)
    return joints


def _panel(image: np.ndarray, label: str) -> Image.Image:
    panel = Image.fromarray(image)
    ImageDraw.Draw(panel).rectangle((0, 0, 115, 18), fill=(20, 20, 20))
    ImageDraw.Draw(panel).text((5, 3), label, fill=(255, 255, 255))
    return panel


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args:
        print(f"error: unexpected arguments: {' '.join(args)}", file=sys.stderr)
        return 1
    try:
        env = SortEnv()
        env.reset(SORT_DEV_SEEDS[0], tray="middle")
        home = [_panel(env.render("front"), "front - home"),
                _panel(env.render("wrist"), "wrist - home")]
        top_renderer = mujoco.Renderer(env.model, *IMAGE_SIZE)
        top_renderer.update_scene(env.data, camera="top")
        home.append(_panel(top_renderer.render().copy(), "top - home"))
        target = env.object_pose(TARGET_OBJECT)[:3] + np.array([0.0, 0.0, 0.08])
        env.data.qpos[env._arm_qadr] = _hover_joints(target)
        mujoco.mj_forward(env.model, env.data)
        hover = [_panel(env.render("front"), "front - hover"),
                 _panel(env.render("wrist"), "wrist - hover")]
        top_renderer.update_scene(env.data, camera="top")
        hover.append(_panel(top_renderer.render().copy(), "top - hover"))
        width, height = IMAGE_SIZE[1], IMAGE_SIZE[0]
        preview = Image.new("RGB", (3 * width, 2 * height))
        for index, panel in enumerate((*home, *hover)):
            preview.paste(panel, ((index % 3) * width, (index // 3) * height))
        folder = new_run_folder(Path("runs"), "sort-preview")
        path = folder / "preview.png"
        preview.save(path)
        print(path)
        return 0
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
