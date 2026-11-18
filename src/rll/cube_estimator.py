"""E1: where the cube is, read from the policy camera image (plus the arm's own state), never from the simulator's cube.

The cube is the only pure-green object in the picture, so its pixels are found by colour; the centroid of those pixels is a
ray from the camera, and the ray meets the table-top plane at the cube centre's height. The camera's pose and field of view
are taken as known (a calibration; a wrong calibration is the camera-shift condition, path E level 3).

Four cases, decided in `update`:
- First picture: the cube rests, so the plane intersection is its position; that position is kept. (While the gripper
  descends it hides part of the cube and pulls the centroid by up to about 8 mm, so a cube that has not moved is better
  described by its clean first view.)
- The picture agrees with the kept position within 8 mm: resting, keep it.
- It disagrees and the jaws are closed on a cube at the place the ray passes (the gripper frame, 12 mm above the held
  cube's centre): the cube is held and rising; its position is the point of the ray nearest the hand. A rise of more than
  2 cm in one picture is refused (it is a hand hiding the cube, not a lift).
- It disagrees and nothing is held: if the cube shows at least 85 percent of the area a whole cube would at that place
  (known from the first picture and the distance) it slid along the table, so follow the table-plane estimate; if less, a
  hand is hiding part of it, so keep the last estimate.
The first version of E1 kept the first position always and lost 18 lifts of 100 for one policy that knocks the cube 2 to 5
cm; the gripper's position and jaws are the arm's own state (forward kinematics, joint reading), not the cube's. A cube
that is hidden after the first frame returns the last estimate; hidden in the first frame is an error.
"""
from __future__ import annotations

import mujoco
import numpy as np
from teleop_il.env import CUBE_HALF, POLICY_CAMERA

MIN_PIXELS = 20                  # fewer green pixels than this: the cube is not seen (a resting cube shows 60 or more)
HELD_RADIUS = 0.04               # a cube is held if the camera ray passes within 4 cm of where the gripper holds a cube
HELD_BELOW_GRIPPER = 0.012       # a held cube's centre is this far below the gripper frame (measured: 10-17 mm in the lift)
FULL_VIEW = 0.85                 # a slide is followed only if the cube shows at least this share of the area a whole cube would
MAX_RISE_PER_PICTURE = 0.02      # a cube cannot rise more than 2 cm between two pictures (50 ms); a bigger jump is a hidden cube
MIN_RISE = 0.01                  # a cube that is under 1 cm off the table has not risen
REST_TOLERANCE = 0.008           # the table-plane position agrees with the kept one within 8 mm: still resting
_GREEN_MIN, _OTHER_FRACTION = 60, 0.25   # pure green: green above 60 of 255, red and blue under a quarter of it (arm is yellow)


class CubeEstimator:
    def __init__(self, camera_position, camera_axes, fovy_deg: float, half: float = CUBE_HALF) -> None:
        self._pos = np.asarray(camera_position, float)
        self._axes = np.asarray(camera_axes, float).reshape(3, 3)     # columns: camera x (right), y (up), z (backwards)
        self._tan_half_fovy = float(np.tan(np.radians(fovy_deg) / 2))
        self._half = half
        self.reset()

    @classmethod
    def for_env(cls, env) -> "CubeEstimator":
        """The calibration of the policy camera of a simulator `Env` (position, orientation and field of view)."""
        model = env.model
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, POLICY_CAMERA)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return cls(data.cam_xpos[cam], data.cam_xmat[cam], float(model.cam_fovy[cam]))

    def reset(self) -> None:
        self._rest_xy: np.ndarray | None = None
        self._area_scale: float | None = None        # whole-cube pixel area times distance squared, from the first picture
        self._last: np.ndarray | None = None

    def state(self) -> dict:
        """What the estimator keeps between frames, as copies (for a simulator snapshot)."""
        return {"rest_xy": None if self._rest_xy is None else self._rest_xy.copy(), "area_scale": self._area_scale,
                "last": None if self._last is None else self._last.copy()}

    def set_state(self, state: dict) -> None:
        self._rest_xy = None if state["rest_xy"] is None else state["rest_xy"].copy()
        self._area_scale = state["area_scale"]
        self._last = None if state["last"] is None else state["last"].copy()

    def update(self, image, gripper=None, jaws_closed: bool = True) -> np.ndarray:
        """The cube centre (x, y, z in metres, world frame) from one (height, width, 3) uint8 RGB image. `gripper` is the
        gripper frame's position (x, y, z) and `jaws_closed` says whether the jaws are shut on something; a cube is believed
        risen only if it is in a closed hand. Without `gripper` any apparent rise is believed."""
        found = self._cube_ray(np.asarray(image))
        if found is None:
            if self._last is None:
                raise ValueError("no cube in the first image: nothing green to find")
            return self._last.copy()
        ray, area = found
        on_table = self._pos + ray * ((self._half - self._pos[2]) / ray[2])      # the ray meets the table-top plane here
        distance_sq = float(((on_table - self._pos) @ -self._axes[:, 2]) ** 2)        # along the optical axis
        if self._rest_xy is None:
            self._rest_xy = on_table[:2].copy()
            self._area_scale = area * distance_sq
        z = self._half
        if np.linalg.norm(on_table[:2] - self._rest_xy) > REST_TOLERANCE:
            risen = self._risen(ray, gripper, jaws_closed)
            if risen is not None:                                                # the gripper is where the picture puts the cube
                if self._half + MIN_RISE <= risen[2] <= self._last[2] + MAX_RISE_PER_PICTURE:
                    self._rest_xy, z = risen[:2], risen[2]                       # held and rising: where the ray meets the hand
                else:
                    return self._last.copy()                                     # a hand hiding the cube, or an impossible jump
            elif area >= FULL_VIEW * self._area_scale / distance_sq:            # the gripper is elsewhere and the cube is whole
                self._rest_xy = on_table[:2].copy()                              # slid along the table: follow it
            else:
                return self._last.copy()                                         # partly hidden: keep what was seen when it was whole
        self._last = np.array([*self._rest_xy, z])
        return self._last.copy()

    def _risen(self, ray: np.ndarray, gripper, jaws_closed: bool) -> np.ndarray | None:
        """Where a held cube is if the picture shows it risen, else None. Held means the camera ray passes the cube's place in
        the hand; the cube is the point of the ray nearest to it. Without the gripper position the cube is taken to rise
        straight up from where it rested: the point of the ray above that position."""
        if gripper is None:
            flat = ray[:2]
            t = float((self._rest_xy - self._pos[:2]) @ flat / (flat @ flat))
            return np.array([*self._rest_xy, self._pos[2] + t * ray[2]])
        if not jaws_closed:
            return None
        in_hand = np.asarray(gripper, float) - [0.0, 0.0, HELD_BELOW_GRIPPER]
        unit = ray / np.linalg.norm(ray)
        nearest = self._pos + unit * float((in_hand - self._pos) @ unit)
        return nearest if np.linalg.norm(nearest - in_hand) <= HELD_RADIUS else None

    def _cube_ray(self, image: np.ndarray) -> tuple[np.ndarray, int] | None:
        """World direction of the ray through the centroid of the green pixels and how many there are; None when too few."""
        green = image[..., 1].astype(float)
        mask = (green > _GREEN_MIN) & (image[..., 0] < _OTHER_FRACTION * green) & (image[..., 2] < _OTHER_FRACTION * green)
        rows, cols = np.nonzero(mask)
        if len(cols) < MIN_PIXELS:
            return None
        height, width = mask.shape
        focal = (height / 2) / self._tan_half_fovy
        camera_dir = np.array([(cols.mean() - (width - 1) / 2) / focal, -(rows.mean() - (height - 1) / 2) / focal, -1.0])
        return self._axes @ camera_dir, len(cols)
