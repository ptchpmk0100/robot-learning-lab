"""Hand-built episodes and datasets for the task-sentence tests: arrays only, no simulator run. The cube pose is the only
thing the task predicates read, so each episode is a cube path plus the stored target (place)."""
from __future__ import annotations

import numpy as np
from teleop_il.dataset import DatasetWriter, Episode
from teleop_il.env import CUBE_HALF, LIFT_THRESHOLD

STEPS = 40
TARGET = np.array([0.22, 0.05])


def episode(seed: int, *, final_bottom: float, final_xy=(0.2, 0.0), target=None) -> Episode:
    """A cube that starts on the table at (0.2, 0.0) and ends with its bottom `final_bottom` above the table at
    `final_xy`. `target` (x, y), when given, is stored in the start state as a place episode's is."""
    pose = np.zeros((STEPS, 7))
    pose[:, 3] = 1.0
    pose[:, 0], pose[:, 1], pose[:, 2] = 0.2, 0.0, CUBE_HALF
    ramp = np.linspace(0.0, 1.0, STEPS)
    pose[:, 0] += ramp * (final_xy[0] - 0.2)
    pose[:, 1] += ramp * (final_xy[1] - 0.0)
    pose[:, 2] += ramp * final_bottom
    state = {"time": 0.0, "hold_steps": 0, "succeeded": False}
    if target is not None:
        state["target"] = np.asarray(target, float)
    return Episode(seed=seed, source="expert", success=True, flagged=False, assist_fired=0, initial_state=state,
                   time=np.arange(STEPS) * 0.05, qpos=np.zeros((STEPS, 13)), qvel=np.zeros((STEPS, 12)),
                   joint_targets=np.zeros((STEPS, 6)), cube_pose=pose, tracking_lost=np.zeros(STEPS, bool),
                   assist_active=np.zeros(STEPS, bool))


def lift_episode(seed: int) -> Episode:
    return episode(seed, final_bottom=LIFT_THRESHOLD + 0.03)


def place_episode(seed: int) -> Episode:
    return episode(seed, final_bottom=0.0, final_xy=(TARGET[0] + 0.005, TARGET[1] - 0.005), target=TARGET)


def write_dataset(folder, episodes) -> None:
    writer = DatasetWriter(folder)
    for e in episodes:
        writer.add(e)
    writer.close({"task": "synthetic"})
