"""Sorting workcell scene and its state-only success rule."""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import teleop_il.env as _foundation
from teleop_il.env import Env

from rll.sort_decor import add_research_lab

SORT_HOME = (-0.0227, -1.4849, 0.9102, 1.1856, -1.5551, 0.7277)
EPISODE_STEPS = 400
IMAGE_SIZE = (240, 320)
CAMERAS = ("front", "wrist")
TARGET_OBJECT = "green cube"

_TRAY_STREAM = 0x7A47
_LAYOUT_STREAM = 0x5C3E
_WALL_HALF_THICKNESS = 0.003
_MIN_CLEARANCE = 0.010
_TARGET_CLEARANCE = 0.035
_MAX_REST_SPEED = 0.01
_MAX_REST_SPIN = 0.1
# A guard against an impossible scene only: crowded but possible layouts need several thousand rejected draws.
_MAX_FAILED_DRAWS = 100_000


@dataclass(frozen=True)
class ObjectSpec:
    """`footprint_radius` must hold the object at any yaw it can be given: a turned box needs its corner distance."""

    name: str
    shape: str
    half_size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    footprint_radius: float
    pickable: bool


@dataclass(frozen=True)
class TraySpec:
    center_xy: tuple[float, float]
    half_xy: tuple[float, float]
    wall_height: float
    floor_top: float


OBJECTS = (
    ObjectSpec(TARGET_OBJECT, "box", (0.020, 0.020, 0.020), (0.0, 0.75, 0.1, 1.0), 0.020, True),
    ObjectSpec("red cube", "box", (0.012, 0.012, 0.012), (0.85, 0.05, 0.05, 1.0), math.hypot(0.012, 0.012), False),
    ObjectSpec("yellow cylinder", "cylinder", (0.017, 0.017, 0.030), (0.95, 0.8, 0.0, 1.0), 0.017, False),
    ObjectSpec("orange cup", "cup", (0.022, 0.022, 0.023), (1.0, 0.45, 0.0, 1.0), 0.022, False),
    ObjectSpec("blue block", "box", (0.035, 0.016, 0.014), (0.05, 0.2, 0.9, 1.0), math.hypot(0.035, 0.016), False),
)
CUBE_HALF = next(obj.half_size[2] for obj in OBJECTS if obj.name == TARGET_OBJECT)

TRAYS = {
    "left": TraySpec((0.05, 0.18), (0.05, 0.045), 0.025, 0.004),
    "middle": TraySpec((0.17, 0.18), (0.05, 0.045), 0.025, 0.004),
    "right": TraySpec((0.29, 0.18), (0.05, 0.045), 0.025, 0.004),
}
SOURCE_TRAY = TraySpec((0.215, -0.155), (0.10, 0.07), 0.025, 0.004)


def sentence_for(tray: str) -> str:
    if tray not in TRAYS:
        raise ValueError(f"unknown tray {tray!r}; choose from {', '.join(TRAYS)}")
    return f"Put the green cube in the {tray} tray."


SENTENCES = tuple(sentence_for(name) for name in TRAYS)


def _camera(world, name, pos, look, fovy) -> None:
    pos = np.asarray(pos, float)
    forward = np.asarray(look, float) - pos
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    camera = world.add_camera(name=name, pos=pos, fovy=fovy)
    camera.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    camera.alt.xyaxes = [*right, *up]


def _add_box(world, name, pos, size, rgba, *, collision=True) -> None:
    bits = {} if collision else {"contype": 0, "conaffinity": 0}
    world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba, **bits)


def _add_tray(world, name: str, tray: TraySpec, rgba) -> None:
    x, y = tray.center_xy
    hx, hy = tray.half_xy
    floor_half = tray.floor_top / 2
    _add_box(world, f"{name}_floor", [x, y, floor_half], [hx, hy, floor_half], rgba)
    wall_half_height = tray.wall_height / 2
    walls = (
        (x + hx, y, _WALL_HALF_THICKNESS, hy),
        (x - hx, y, _WALL_HALF_THICKNESS, hy),
        (x, y + hy, hx, _WALL_HALF_THICKNESS),
        (x, y - hy, hx, _WALL_HALF_THICKNESS),
    )
    for index, (wx, wy, sx, sy) in enumerate(walls):
        _add_box(world, f"{name}_wall_{index}", [wx, wy, wall_half_height],
                 [sx, sy, wall_half_height], rgba)


def _add_object(world, obj: ObjectSpec) -> None:
    body_name = "cube" if obj.name == TARGET_OBJECT else obj.name
    body = world.add_body(name=body_name, pos=[SOURCE_TRAY.center_xy[0], SOURCE_TRAY.center_xy[1],
                                               SOURCE_TRAY.floor_top + obj.half_size[2]])
    body.add_freejoint()
    geom_name = "cube" if obj.name == TARGET_OBJECT else obj.name
    common = {"name": geom_name, "friction": [1, 0.03, 0.003], "contype": 2, "conaffinity": 3,
              "solref": [0.01, 1], "rgba": obj.rgba}
    if obj.shape == "box":
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=obj.half_size, **common)
    elif obj.shape in {"cylinder", "cup"}:
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      size=[obj.half_size[0], obj.half_size[2], 0], **common)
        if obj.shape == "cup":
            body.add_geom(name=f"{obj.name}_inside", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          pos=[0, 0, obj.half_size[2] + 0.0005], size=[0.017, 0.0005, 0],
                          rgba=[0.5, 0.2, 0.0, 1], contype=0, conaffinity=0)
    else:
        raise ValueError(f"unknown object shape {obj.shape!r}")


def build_sort_model() -> mujoco.MjModel:
    """Build the approved fixed workcell around the SO-101."""
    names = [obj.name for obj in OBJECTS]
    if len(names) != len(set(names)):
        raise ValueError("object names must be unique")
    spec = mujoco.MjSpec.from_file(str(_foundation.ASSET_DIR / "so101.xml"))
    world = spec.worldbody
    spec.visual.global_.offwidth = 1200
    spec.visual.global_.offheight = 900
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.35, 0.55, 0.85],
                     rgb2=[0.6, 0.75, 0.95], width=256, height=256)
    for material in spec.materials:
        if material.rgba[0] > 0.5 and material.rgba[2] < 0.5:
            material.rgba = [0.9, 0.9, 0.89, 1]
    # The physical table is the foundation's floor plane, left invisible so the sky shows around the visual table box.
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.16, 0.16, 0.17, 0])
    _add_box(world, "table", [0.12, 0.0, -0.006], [0.27, 0.27, 0.005], [0.16, 0.16, 0.17, 1], collision=False)
    frame = [0.7, 0.72, 0.74, 1]
    for x in (-0.15, 0.39):
        for y in (-0.27, 0.27):
            _add_box(world, f"frame_post_{x}_{y}", [x, y, 0.31], [0.009, 0.009, 0.315], frame, collision=False)
    index = 0
    for z in (0.005, 0.62):
        for y in (-0.27, 0.27):
            _add_box(world, f"frame_x_{index}", [0.12, y, z], [0.27, 0.009, 0.009], frame, collision=False)
            index += 1
        for x in (-0.15, 0.39):
            _add_box(world, f"frame_y_{index}", [x, 0, z], [0.009, 0.27, 0.009], frame, collision=False)
            index += 1
    for name, tray in TRAYS.items():
        _add_tray(world, name, tray, [0.93, 0.93, 0.92, 1])
    _add_tray(world, "source", SOURCE_TRAY, [0.72, 0.73, 0.74, 1])
    for obj in OBJECTS:
        _add_object(world, obj)
    world.add_light(pos=[0.1, -0.1, 1.0], dir=[0, 0, -1], diffuse=[0.35, 0.35, 0.35])
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    add_research_lab(spec)
    # Keep the view extent of the bare cell: the scenery must not move the cameras' near clipping or coarsen shadows.
    spec.stat.extent = 1.278
    spec.stat.center = [0.12, 0.0, 0.251]
    _camera(world, "front", [0.12, -0.76, 0.58], [0.12, -0.01, 0.07], 43)
    _camera(world, "top", [0.12, 0.01, 1.05], [0.12, 0.015, 0], 36)
    return spec.compile()


class SortEnv(Env):
    def __init__(self) -> None:
        original, _foundation.build_model = _foundation.build_model, lambda with_cube=True: build_sort_model()
        try:
            super().__init__()
        finally:
            _foundation.build_model = original
        self._home = np.array(SORT_HOME)
        self._target_tray = "middle"
        self._objects = {}
        self._object_dofs = {}
        self._object_bodies = set()
        for obj in OBJECTS:
            body_name = "cube" if obj.name == TARGET_OBJECT else obj.name
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            joint_id = int(self.model.body_jntadr[body_id])
            self._objects[obj.name] = int(self.model.jnt_qposadr[joint_id])
            self._object_dofs[obj.name] = int(self.model.body_dofadr[body_id])
            self._object_bodies.add(body_id)
        self._cube_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
        base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self._robot_geoms = set()
        for geom_id, body_id in enumerate(self.model.geom_bodyid):
            current = int(body_id)
            while current:
                if current == base:
                    self._robot_geoms.add(geom_id)
                    break
                current = int(self.model.body_parentid[current])

    @property
    def target_tray(self) -> str:
        return self._target_tray

    @property
    def task(self) -> str:
        return sentence_for(self._target_tray)

    def _obs(self) -> dict:
        return {**super()._obs(), "target_tray": self._target_tray, "task": self.task}

    def _layout(self, seed: int) -> dict[str, tuple[np.ndarray, float]]:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _LAYOUT_STREAM]))
        centre = np.array(SOURCE_TRAY.center_xy)
        half = np.array(SOURCE_TRAY.half_xy) - _WALL_HALF_THICKNESS        # the walls reach this far inwards
        order = sorted(OBJECTS,
                       key=lambda value: (value.name == TARGET_OBJECT, value.footprint_radius),
                       reverse=True)
        failed_draws = 0
        candidates_per_object = 12
        while failed_draws < _MAX_FAILED_DRAWS:
            placed: dict[str, np.ndarray] = {}
            for index, obj in enumerate(order):
                valid = []
                for _ in range(1 if index == 0 else candidates_per_object):
                    xy = rng.uniform(centre - half + obj.footprint_radius,
                                     centre + half - obj.footprint_radius)
                    rejected = False
                    for other in order:
                        if other.name not in placed:
                            continue
                        gap = (_TARGET_CLEARANCE if TARGET_OBJECT in {obj.name, other.name}
                               else _MIN_CLEARANCE)
                        if np.linalg.norm(xy - placed[other.name]) < (
                                obj.footprint_radius + other.footprint_radius + gap):
                            rejected = True
                            break
                    if rejected:
                        failed_draws += 1
                        if failed_draws == _MAX_FAILED_DRAWS:
                            raise RuntimeError("could not place objects after too many failed draws")
                        continue
                    valid.append(xy)
                if not valid:
                    break
                placed[obj.name] = valid[int(rng.integers(len(valid)))]
            else:
                break
        else:
            raise RuntimeError("could not place objects after too many failed draws")
        return {obj.name: (placed[obj.name], 0.0 if obj.name == TARGET_OBJECT else rng.uniform(-math.pi, math.pi))
                for obj in OBJECTS}

    def reset(self, seed: int, tray: str | None = None) -> dict:
        if tray is not None and tray not in TRAYS:
            raise ValueError(f"unknown tray {tray!r}; choose from {', '.join(TRAYS)}")
        tray_rng = np.random.default_rng(np.random.SeedSequence([int(seed), _TRAY_STREAM]))
        self._target_tray = list(TRAYS)[int(tray_rng.integers(len(TRAYS)))] if tray is None else tray
        layout = self._layout(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._arm_qadr] = self._home
        self.data.ctrl[:] = self._home
        for obj in OBJECTS:
            address, dof = self._objects[obj.name], self._object_dofs[obj.name]
            xy, yaw = layout[obj.name]
            self.data.qpos[address:address + 7] = [*xy, SOURCE_TRAY.floor_top + obj.half_size[2],
                                                   math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            self.data.qvel[dof:dof + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        self._hold_steps = 0
        self._sub_count = 0
        self._succeeded = False
        return self._obs()

    def object_pose(self, name: str) -> np.ndarray:
        if name not in self._objects:
            raise ValueError(f"unknown object {name!r}")
        address = self._objects[name]
        return self.data.qpos[address:address + 7].copy()

    def is_sorted(self) -> bool:
        tray = TRAYS[self._target_tray]
        address, dof = self._cube_qadr, self._cube_dofadr
        xy = self.data.qpos[address:address + 2]
        inner = np.array(tray.half_xy) - _WALL_HALF_THICKNESS
        if np.any(np.abs(xy - tray.center_xy) > inner):
            return False
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.data.qpos[address + 3:address + 7])
        bottom = self.data.qpos[address + 2] - CUBE_HALF * np.abs(rotation.reshape(3, 3)[2]).sum()
        if bottom >= tray.wall_height:
            return False
        if np.linalg.norm(self.data.qvel[dof:dof + 3]) >= _MAX_REST_SPEED:
            return False
        if np.linalg.norm(self.data.qvel[dof + 3:dof + 6]) >= _MAX_REST_SPIN:
            return False
        for contact in self.data.contact[:self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            if self._cube_geom in pair and pair & self._robot_geoms:
                return False
        return True

    def _physics_step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        self._sub_count += 1
        if self._sub_count == self._substeps:
            self._sub_count = 0
            self._hold_steps = self._hold_steps + 1 if self.is_sorted() else 0
            if self._hold_steps >= self._hold_needed:
                self._succeeded = True

    def render(self, camera: str = "front", height: int = IMAGE_SIZE[0], width: int = IMAGE_SIZE[1]) -> np.ndarray:
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera {camera!r}; choose from {', '.join(CAMERAS)}")
        key = (height, width)
        if getattr(self, "_renderer_key", None) != key:
            self._renderer = mujoco.Renderer(self.model, height, width)
            self._renderer_key = key
            self._render_data = mujoco.MjData(self.model)
        scratch = self._render_data
        scratch.qpos[:], scratch.qvel[:] = self.data.qpos, self.data.qvel
        mujoco.mj_forward(self.model, scratch)
        self._renderer.update_scene(scratch, camera="wrist_cam" if camera == "wrist" else camera)
        return self._renderer.render().copy()

    def snapshot(self) -> dict:
        return {**super().snapshot(), "target_tray": self._target_tray}

    def restore(self, snapshot: dict) -> None:
        self._target_tray = snapshot["target_tray"]
        super().restore(snapshot)
