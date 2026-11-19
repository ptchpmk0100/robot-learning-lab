"""H1: a gym-style wrapper around `ReachEnv` for training. `reset(seed)` returns the observation; `step(action)` returns
`(observation, reward, terminated, truncated, info)`. No `gymnasium` dependency.

Observation (12): the 6 joint positions, the gripper-frame position times 5, the vector from the gripper frame to the target
times 10 (the scales only bring the values to about 1; they are fixed, so a trained policy can be exported without
statistics). Action (5, in [-1, 1]): a change of at most `ACTION_SCALE` rad per control step of each commanded arm joint,
clipped to the joint limits; the gripper stays at its home value.

The reward trains the policy and nothing else: success and termination are the env's, read from simulator state, so no
reward weight can make a policy "succeed"."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from teleop_il.env import HOME_ARM, HOME_GRIPPER

from rll.reach import HORIZON, ReachEnv

ACTION_SCALE = 0.1           # rad per control step at action 1
EE_SCALE = 5.0
RELATIVE_SCALE = 10.0
DIST_SCALE = 10.0            # reward: minus this times the distance in metres
ACTION_PENALTY = 0.01        # reward: minus this times the mean squared action
SUCCESS_BONUS = 1.0          # reward: added on the step where the env reports success
OBS_SIZE, ACT_SIZE = 12, 5


@lru_cache(maxsize=1)
def _arm_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper limits of the 5 commanded arm joints (the foundation's actuator ranges)."""
    low, high = ReachEnv().action_bounds
    return low[:5], high[:5]


def features(obs: dict) -> np.ndarray:
    """The 12 policy inputs from an observation dict of `ReachEnv`."""
    return np.concatenate([obs["joint_pos"], np.asarray(obs["ee"]) * EE_SCALE,
                           (np.asarray(obs["target"]) - np.asarray(obs["ee"])) * RELATIVE_SCALE])


class ReachGym:
    obs_size, act_size = OBS_SIZE, ACT_SIZE

    def __init__(self, env: ReachEnv | None = None, *, dist_scale: float = DIST_SCALE,
                 action_penalty: float = ACTION_PENALTY, success_bonus: float = SUCCESS_BONUS) -> None:
        self.env = ReachEnv() if env is None else env
        self._low, self._high = (b[:5] for b in self.env.action_bounds)
        self._home = np.array(HOME_ARM)
        self._weights = (dist_scale, action_penalty, success_bonus)
        self.commanded = self._home.copy()
        self._steps = 0

    def reset(self, seed: int) -> np.ndarray:
        obs = self.env.reset(seed)
        self.commanded = self._home.copy()
        self._steps = 0
        return features(obs)

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1.0, 1.0)
        self.commanded = np.clip(self.commanded + ACTION_SCALE * action, self._low, self._high)
        obs = self.env.step(np.array([*self.commanded, HOME_GRIPPER]))
        self._steps += 1
        dist = float(np.linalg.norm(obs["ee"] - obs["target"]))
        dist_scale, action_penalty, success_bonus = self._weights
        terminated = bool(self.env.success())
        reward = -dist_scale * dist - action_penalty * float(np.mean(action ** 2)) + (success_bonus if terminated else 0.0)
        truncated = (not terminated) and self._steps >= HORIZON
        return features(obs), reward, terminated, truncated, {"success": terminated, "distance": dist}


class DeltaPolicy:
    """Runs a trained network inside the foundation's scorer: `act_fn(features) -> 5 actions in [-1, 1]` becomes joint
    targets exactly as `ReachGym.step` turns them (same scale, same limits, same gripper)."""

    def __init__(self, act_fn) -> None:
        self._act_fn = act_fn
        self.reset()

    def reset(self) -> None:
        self._commanded = np.array(HOME_ARM)

    def __call__(self, obs: dict) -> np.ndarray:
        low, high = _arm_bounds()
        action = np.clip(np.asarray(self._act_fn(features(obs)), float), -1.0, 1.0)
        self._commanded = np.clip(self._commanded + ACTION_SCALE * action, low, high)
        return np.array([*self._commanded, HOME_GRIPPER])
