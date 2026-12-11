"""T3: the front and wrist camera contract."""
import mujoco
import numpy as np
import pytest

from rll.seeds import SORT_DEV_SEEDS
from rll.sort_expert import SortArmController
from rll.sort_scene import (
    CAMERAS,
    CUBE_HALF,
    IMAGE_SIZE,
    OBJECTS,
    SORT_HOME,
    SOURCE_TRAY,
    TRAYS,
    SortEnv,
)


@pytest.fixture(scope="module")
def env():
    value = SortEnv()
    value.reset(SORT_DEV_SEEDS[0])
    return value


def _project(env, camera, point):
    camera_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    rotation = env.data.cam_xmat[camera_id].reshape(3, 3)
    local = rotation.T @ (np.asarray(point) - env.data.cam_xpos[camera_id])
    focal = IMAGE_SIZE[0] / (2 * np.tan(np.deg2rad(env.model.cam_fovy[camera_id]) / 2))
    return np.array([IMAGE_SIZE[1] / 2 + focal * local[0] / -local[2],
                     IMAGE_SIZE[0] / 2 - focal * local[1] / -local[2]])


def test_render_shapes_and_unknown_camera(env):
    for camera in CAMERAS:
        image = env.render(camera)
        assert image.shape == (*IMAGE_SIZE, 3)
        assert image.dtype == np.uint8
    with pytest.raises(ValueError, match="unknown camera"):
        env.render("ceiling")


def test_front_camera_sees_all_objects_and_trays(env):
    env.reset(SORT_DEV_SEEDS[0])
    points = [env.object_pose(obj.name)[:3] for obj in OBJECTS]
    for tray in (*TRAYS.values(), SOURCE_TRAY):
        cx, cy = tray.center_xy
        hx, hy = tray.half_xy
        points.extend((cx + dx * hx, cy + dy * hy, tray.floor_top) for dx in (-1, 1) for dy in (-1, 1))
    for point in points:
        x, y = _project(env, "front", point)
        assert 0 <= x < IMAGE_SIZE[1] and 0 <= y < IMAGE_SIZE[0], (point, x, y)


def test_wrist_camera_sees_cube_from_hover(env):
    env.reset(SORT_DEV_SEEDS[0])
    cube = env.object_pose("green cube")[:3]
    arm = SortArmController()              # worked out from where the cube is, so a new layout cannot stale it
    target = np.array([cube[0], cube[1], 0.12])
    for step in range(1, 31):
        joints = arm.track(arm.home_position + (target - arm.home_position) * step / 30, 20)
    env.data.qpos[env._arm_qadr[:5]] = joints[:5]
    mujoco.mj_forward(env.model, env.data)
    ee = env.ee_position()
    assert np.linalg.norm(ee[:2] - cube[:2]) < 0.005
    assert ee[2] > cube[2] + CUBE_HALF + 0.02
    image = env.render("wrist")
    centre = image[IMAGE_SIZE[0] // 2 - 16:IMAGE_SIZE[0] // 2 + 16,
                   IMAGE_SIZE[1] // 2 - 16:IMAGE_SIZE[1] // 2 + 16].astype(int)
    green = (centre[..., 1] > centre[..., 0] + 35) & (centre[..., 1] > centre[..., 2] + 35)
    assert green.mean() > 0.5


def test_wrist_camera_sits_on_top(env):
    env.reset(SORT_DEV_SEEDS[0])
    assert np.array_equal(env._obs()["joint_pos"], np.array(SORT_HOME))
    camera_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    assert env.data.cam_xpos[camera_id, 2] > env.ee_position()[2]


def test_render_leaves_state_untouched(env):
    obs = env.reset(SORT_DEV_SEEDS[0])
    before = env.snapshot()
    env.render("front")
    env.render("wrist")
    after = env.snapshot()
    for key in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
        assert np.array_equal(before[key], after[key])
    expected = env.step(obs["joint_pos"])
    expected_state = env.snapshot()
    env.restore(before)
    actual = env.step(obs["joint_pos"])
    actual_state = env.snapshot()
    assert expected["target_tray"] == actual["target_tray"]
    for key in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
        assert np.array_equal(expected_state[key], actual_state[key])
