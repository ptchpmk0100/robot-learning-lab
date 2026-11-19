"""H1: the scripted reach expert. It points the gripper frame at the target with the foundation's IK and reads only the
target from the observation (never the simulator's internals). It is the proof that the task is solvable and the ceiling
that the PPO policy is measured against; it is not used to train the policy."""
from __future__ import annotations

import numpy as np
from teleop_il.ik import ArmController


class ReachExpert:
    def __init__(self) -> None:
        self._arm = ArmController()

    def reset(self) -> None:
        self._arm.reset()

    def __call__(self, obs) -> np.ndarray:
        return self._arm.track(np.asarray(obs["target"], float))
