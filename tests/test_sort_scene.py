"""T1: the sorting workcell scene, reset contract, and state-only success rule."""
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import mujoco
import numpy as np
import pytest

import rll.sort_scene as scene
from rll.seeds import (
    SORT_DEMO_SEEDS,
    SORT_DEV_SEEDS,
    SORT_HELD_OUT_SEEDS,
    SORT_TUNE_SEEDS,
)
from rll.sort_scene import (
    CUBE_HALF,
    OBJECTS,
    SOURCE_TRAY,
    TRAYS,
    ObjectSpec,
    SortEnv,
    build_sort_model,
)


@pytest.fixture(scope="module")
def env():
    return SortEnv()


def _object_positions(env):
    return {obj.name: env.object_pose(obj.name)[:3] for obj in OBJECTS}


def _settle(env, steps=20):
    action = env._obs()["joint_pos"]
    for _ in range(steps):
        env.step(action)


def test_model_has_every_object_and_tray():
    model = build_sort_model()
    body_names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)}
    geom_names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)}
    assert {"cube", "red cube", "yellow cylinder", "orange cup", "blue block"} <= body_names
    assert {f"{name}_floor" for name in (*TRAYS, "source")} <= geom_names
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube") >= 0
    assert len({obj.name for obj in OBJECTS}) == 5


def test_object_list_accepts_a_new_pickable_and_a_same_colour_object(monkeypatch):
    extra = ObjectSpec("second green cube", "box", (0.01, 0.01, 0.01), OBJECTS[0].rgba, 0.015, True)
    monkeypatch.setattr(scene, "OBJECTS", (*OBJECTS, extra))
    model = scene.build_sort_model()
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, extra.name) >= 0
    spawned = scene.SortEnv()
    spawned.reset(60_000)
    assert spawned.object_pose(extra.name).shape == (7,)


def test_reset_is_deterministic_per_seed(env):
    first = env.reset(SORT_DEV_SEEDS[0])
    layout = _object_positions(env)
    again = env.reset(SORT_DEV_SEEDS[0])
    assert first["target_tray"] == again["target_tray"]
    assert all(np.array_equal(layout[name], pose) for name, pose in _object_positions(env).items())
    other = env.reset(SORT_DEV_SEEDS[1])
    assert any(not np.array_equal(layout[name], pose) for name, pose in _object_positions(env).items())
    assert first["cube_pose"].shape == other["cube_pose"].shape == (7,)


def test_spawn_inside_source_tray_with_clearance_and_settles(env):
    env.reset(SORT_DEV_SEEDS[0])
    poses = _object_positions(env)
    centre, half = np.array(SOURCE_TRAY.center_xy), np.array(SOURCE_TRAY.half_xy)
    for obj in OBJECTS:
        assert np.all(np.abs(poses[obj.name][:2] - centre) <= half - obj.footprint_radius)
    for left, right in combinations(OBJECTS, 2):
        clearance = 0.035 if scene.TARGET_OBJECT in {left.name, right.name} else 0.010
        distance = np.linalg.norm(poses[left.name][:2] - poses[right.name][:2])
        assert distance >= left.footprint_radius + right.footprint_radius + clearance
    _settle(env)
    for obj in OBJECTS:
        pose = env.object_pose(obj.name)
        dof = env._object_dofs[obj.name]
        assert np.isfinite(pose).all()
        assert abs(pose[2] - (SOURCE_TRAY.floor_top + obj.half_size[2])) < 0.006
        assert np.linalg.norm(env.data.qvel[dof:dof + 3]) < 0.01
        assert np.linalg.norm(env.data.qvel[dof + 3:dof + 6]) < 0.1


def test_target_tray_drawn_from_seed_and_forceable(env):
    drawn = {env.reset(seed)["target_tray"] for seed in SORT_DEV_SEEDS}
    assert drawn == set(TRAYS)
    env.reset(SORT_DEV_SEEDS[0])
    natural_layout = _object_positions(env)
    for name in TRAYS:
        obs = env.reset(SORT_DEV_SEEDS[0], tray=name)
        assert obs["target_tray"] == name
        assert all(np.array_equal(natural_layout[obj], pose) for obj, pose in _object_positions(env).items())
    with pytest.raises(ValueError, match="unknown tray"):
        env.reset(SORT_DEV_SEEDS[0], tray="back")


def test_sentence_names_the_target_tray(env):
    assert len(scene.SENTENCES) == 3
    assert set(scene.SENTENCES) == {f"Put the green cube in the {name} tray." for name in TRAYS}
    for name in TRAYS:
        obs = env.reset(SORT_DEV_SEEDS[0], tray=name)
        assert obs["task"] == scene.sentence_for(name)


def test_cube_resting_in_named_tray_succeeds_after_hold(env):
    obs = env.reset(SORT_DEV_SEEDS[0], tray="middle")
    tray = TRAYS["middle"]
    env.place_cube([*tray.center_xy, tray.floor_top + CUBE_HALF])
    for step in range(20):
        env.step(obs["joint_pos"])
        assert not env.success() or step == 19
    assert env.success() and env.is_sorted()


def test_cube_in_wrong_tray_fails(env):
    obs = env.reset(SORT_DEV_SEEDS[0], tray="left")
    wrong = TRAYS["right"]
    env.place_cube([*wrong.center_xy, wrong.floor_top + CUBE_HALF])
    for _ in range(30):
        env.step(obs["joint_pos"])
    assert not env.is_sorted() and not env.success()


def test_rim_held_or_moving_cube_fails(env):
    obs = env.reset(SORT_DEV_SEEDS[0], tray="middle")
    tray = TRAYS["middle"]
    env.place_cube([tray.center_xy[0] + tray.half_xy[0], tray.center_xy[1], tray.wall_height + CUBE_HALF])
    assert not env.is_sorted()
    env.place_cube([*tray.center_xy, tray.floor_top + CUBE_HALF])
    env.data.qvel[env._cube_dofadr] = 0.02
    mujoco.mj_forward(env.model, env.data)
    assert not env.is_sorted()
    env.place_cube(env.ee_position())
    env.step(obs["joint_pos"])
    assert not env.is_sorted()


def test_cube_left_in_source_tray_fails(env):
    env.reset(SORT_DEV_SEEDS[0], tray="middle")
    assert not env.is_sorted()


def test_snapshot_restore_replays(env):
    obs = env.reset(SORT_DEV_SEEDS[0], tray="right")
    for _ in range(4):
        obs = env.step(obs["joint_pos"])
    snapshot = env.snapshot()
    expected = env.step(obs["joint_pos"])
    expected_state = env.snapshot()
    env.reset(SORT_DEV_SEEDS[1], tray="left")
    env.restore(snapshot)
    actual = env.step(obs["joint_pos"])
    actual_state = env.snapshot()
    assert actual["target_tray"] == expected["target_tray"] == "right"
    assert actual["task"] == expected["task"]
    for key in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
        assert np.array_equal(actual_state[key], expected_state[key])


@pytest.mark.slow
def test_null_checks():
    result = subprocess.run([sys.executable, "scripts/sort_null_checks.py"], cwd=Path(__file__).parents[1],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "do-nothing 0/100" in result.stdout


def test_every_seed_of_every_sort_block_has_a_layout():
    # Tune seeds 9944 and 9976 once ran out of placement draws and crashed reset.
    env = SortEnv()
    failed = []
    for seed in (*SORT_DEMO_SEEDS, *SORT_TUNE_SEEDS, *SORT_DEV_SEEDS, *SORT_HELD_OUT_SEEDS):
        try:
            env._layout(seed)
        except RuntimeError:
            failed.append(seed)
    assert failed == []


def test_no_object_starts_inside_a_wall_or_another_object():
    # Layouts once ignored the wall thickness and a turned box's corners, so objects were pushed out after reset.
    env = SortEnv()
    deep = []
    for seed in (*SORT_DEMO_SEEDS, *SORT_TUNE_SEEDS, *SORT_DEV_SEEDS, *SORT_HELD_OUT_SEEDS):
        env.reset(seed)
        if any(contact.dist < -0.0005 for contact in env.data.contact[:env.data.ncon]):
            deep.append(seed)
    assert deep == [], f"{len(deep)} seeds start with overlapping geoms"
