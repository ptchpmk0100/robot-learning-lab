"""The frozen simulator with the cube position read from the policy camera instead of from the simulator (E1).

Every observation's `cube_pose` position is the CubeEstimator's answer on the policy-camera image rendered at that moment;
the orientation is the identity (the estimator does not measure it, and a policy must not get it for free). Joints and time
are the simulator's own, and success is still read from MuJoCo state."""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")        # rendering needs an OpenGL backend; EGL works without a display (before mujoco loads)

import numpy as np  # noqa: E402
from teleop_il.env import Env  # noqa: E402

from rll.cube_estimator import CubeEstimator  # noqa: E402


JAWS_CLOSED_BELOW = 0.65         # gripper joint reading (rad): 0.31-0.52 on a held cube (traced), 0.73 at home, above 1.0 when open


class EstimatedEnv(Env):
    def __init__(self) -> None:
        super().__init__()
        self._estimator = CubeEstimator.for_env(self)
        self.errors: list[np.ndarray] = []              # estimate minus truth (metres) of each observation this episode

    def reset(self, seed: int) -> dict:
        self._estimator.reset()
        self.errors = []
        return self._observed(super().reset(seed))

    def step(self, action) -> dict:
        return self._observed(super().step(action))

    def _observed(self, obs: dict) -> dict:
        # the arm's own state (gripper position, jaws) is proprioception; the cube's pose comes from the picture alone
        jaws_closed = bool(obs["joint_pos"][5] < JAWS_CLOSED_BELOW)
        estimate = self._estimator.update(self.render(), self.ee_position(), jaws_closed)
        self.errors.append(estimate - self.cube_position())       # for reporting only: the policy never sees this
        pose = np.array([*estimate, 1.0, 0.0, 0.0, 0.0])
        return {**obs, "cube_pose": pose}

    def snapshot(self) -> dict:
        return {**super().snapshot(), "estimator": self._estimator.state()}

    def restore(self, snapshot: dict) -> None:
        super().restore(snapshot)
        self._estimator.set_state(snapshot["estimator"])
