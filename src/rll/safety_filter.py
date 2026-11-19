"""J1: joint-range, speed and workspace limits as a filter around any harness policy (obs -> 6 joint targets)."""
from __future__ import annotations

import numpy as np
from teleop_il.controller import GripperController
from teleop_il.env import CONTROL_DT

from rll.limits import N_ARM, Limits

MATERIAL_CLIP = 1e-3                        # rad: a smaller range clip is not counted (the simulator clips it itself)


class SafetyFilter:
    """Wraps any harness policy. Order: joint range, speed, workspace. `episodes` holds, for each episode since the
    first `reset`, the steps taken and the steps on which each kind of limit changed the command."""

    def __init__(self, policy, limits: Limits | None = None) -> None:
        self._policy = policy
        self.limits = limits or Limits.default()
        self._kinematics = GripperController()
        self.episodes: list[dict] = []

    def reset(self) -> None:
        if hasattr(self._policy, "reset"):
            self._policy.reset()
        self.episodes.append({"steps": 0, "joint": 0, "speed": 0, "workspace": 0})

    def _outside(self, arm) -> float:
        """How far the gripper frame is outside the box (shrunk by the slack); 0 inside."""
        lim = self.limits
        p = self._kinematics.gripper_position(arm)
        low, high = np.array(lim.box_low) + lim.box_slack, np.array(lim.box_high) - lim.box_slack
        return float(np.linalg.norm(np.maximum(low - p, 0.0) + np.maximum(p - high, 0.0)))

    def __call__(self, obs):
        if not self.episodes:
            self.reset()
        lim, count = self.limits, self.episodes[-1]
        raw = np.asarray(self._policy(obs), float)
        low, high = np.array(lim.low), np.array(lim.high)
        low[:N_ARM] += lim.arm_inset
        high[:N_ARM] -= lim.arm_inset
        command = np.clip(raw, low, high)
        measured = np.asarray(obs["joint_pos"], float)
        reach = lim.arm_speed * CONTROL_DT                      # the farthest an arm joint may be sent in one control step
        fast = np.clip(command[:N_ARM], measured[:N_ARM] - reach, measured[:N_ARM] + reach)
        count["steps"] += 1
        count["joint"] += int(np.max(np.abs(command - raw)) > MATERIAL_CLIP)
        count["speed"] += int(np.any(fast != command[:N_ARM]))
        command[:N_ARM] = fast
        # Workspace: shorten the arm's step (from the measured joints toward the command) to the longest one that does
        # not leave the box any farther than the arm already is. Bisection keeps "the low end is accepted" as its invariant.
        here, target = measured[:N_ARM], command[:N_ARM].copy()
        allowed = self._outside(here)
        if self._outside(target) > allowed:
            lo, hi = 0.0, 1.0
            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if self._outside(here + mid * (target - here)) <= allowed else (lo, mid)
            command[:N_ARM] = here + lo * (target - here)
            count["workspace"] += 1
        return command
