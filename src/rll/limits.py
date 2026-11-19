"""J1: the numbers of the three limits, shared by the filter that enforces them and the monitor that checks them."""
from __future__ import annotations

from dataclasses import dataclass

from teleop_il.env import build_model

N_ARM = 5                                   # the five arm joints; the sixth value is the gripper


@dataclass(frozen=True)
class Limits:
    low: tuple[float, ...]                  # true joint range, six values (the environment's own target range)
    high: tuple[float, ...]
    arm_inset: float = 0.03                 # rad the filter keeps the arm commands inside the true range
    arm_speed: float = 3.5                  # rad/s, the five arm joints (the gripper has no speed limit)
    box_low: tuple[float, float, float] = (0.14, -0.18, 0.012)     # gripper-frame workspace, metres
    box_high: tuple[float, float, float] = (0.32, 0.18, 0.24)
    box_slack: float = 0.005                # metres the filter keeps inside the box (the servos lag the commands)

    @classmethod
    def default(cls) -> Limits:
        bounds = build_model(with_cube=False).actuator_ctrlrange
        return cls(tuple(bounds[:, 0]), tuple(bounds[:, 1]))
