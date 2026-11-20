"""J1: joint-range, speed and workspace limits as a filter around any harness policy (obs -> 6 joint targets)."""
from __future__ import annotations

import numpy as np
from teleop_il.controller import GripperController
from teleop_il.env import CONTROL_DT

from rll.limits import N_ARM, Limits

MATERIAL_CLIP = 1e-3                        # rad: a smaller range clip is not counted (the simulator clips it itself)
BLOCKED_FRACTION = 1e-3                     # a workspace step cut to less than this fraction of itself counts as blocked
BISECTION_STEPS = 14                        # halvings of the step: 2**-14 of it, far finer than the box slack


class SafetyFilter:
    """Wraps any harness policy. Order: joint range, speed, workspace. `episodes` holds, for each episode since the
    first `reset`, the steps taken and the steps on which each kind of limit changed the command."""

    def __init__(self, policy, limits: Limits | None = None) -> None:
        self._policy = policy
        self.limits = limits or Limits.default()
        self._kinematics = GripperController()
        self.episodes: list[dict] = []
        self._safe = None                  # the last arm pose seen inside the box: where a blocked arm is sent back to
        self._previous = None              # the joints measured one step ago, for the speed toward a limit

    def reset(self) -> None:
        if hasattr(self._policy, "reset"):
            self._policy.reset()
        self.episodes.append({"steps": 0, "joint": 0, "speed": 0, "workspace": 0})
        self._safe = None
        self._previous = None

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
        measured = np.asarray(obs["joint_pos"], float)
        # The margin from each limit grows with the joint's speed toward it: a joint pinned at its limit may stay there
        # (the controllers of the policies do that), one moving into it is stopped early, because momentum carries it past.
        speed = np.zeros(len(measured)) if self._previous is None else (measured - self._previous) / CONTROL_DT
        self._previous = measured.copy()
        low = np.array(lim.low) + lim.inset + lim.inset_gain * np.maximum(-speed, 0.0)
        high = np.array(lim.high) - lim.inset - lim.inset_gain * np.maximum(speed, 0.0)
        command = np.clip(raw, low, high)
        count["steps"] += 1
        count["joint"] += int(np.max(np.abs(command - raw)) > MATERIAL_CLIP)
        reach = lim.speed_fraction * lim.arm_speed * CONTROL_DT                      # the farthest an arm joint may be sent in one control step
        fast = np.clip(command[:N_ARM], measured[:N_ARM] - reach, measured[:N_ARM] + reach)
        if lim.gripper_speed is not None:
            grip = lim.gripper_speed * CONTROL_DT
            command[N_ARM] = np.clip(command[N_ARM], measured[N_ARM] - grip, measured[N_ARM] + grip)
        count["speed"] += int(np.any(fast != command[:N_ARM]))
        command[:N_ARM] = fast
        # Workspace: shorten the arm's step (from the measured joints toward the command) to the longest one that does
        # not leave the box any farther than the arm already is. Bisection keeps "the low end is accepted" as its invariant.
        # An arm that is blocked outside the box is sent back toward the last pose seen inside it: holding the measured
        # pose would leave droop and momentum to carry it farther out.
        here, target = measured[:N_ARM], command[:N_ARM].copy()
        outside_now = self._outside(here)
        if outside_now == 0.0:
            self._safe = here.copy()
        if self._outside(target) > outside_now:
            lo, hi = 0.0, 1.0
            for _ in range(BISECTION_STEPS):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if self._outside(here + mid * (target - here)) <= outside_now else (lo, mid)
            command[:N_ARM] = here + lo * (target - here)
            if outside_now > 0.0 and lo < BLOCKED_FRACTION and self._safe is not None:
                command[:N_ARM] = np.clip(here + 0.5 * (self._safe - here), here - reach, here + reach)
            count["workspace"] += 1
        return command
