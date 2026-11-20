"""J1: the numbers of the three limits, shared by the filter that enforces them and the monitor that checks them."""
from __future__ import annotations

from dataclasses import dataclass

from teleop_il.env import build_model

N_ARM = 5                                   # the five arm joints; the sixth value is the gripper


@dataclass(frozen=True)
class Limits:
    low: tuple[float, ...]                  # true joint range, six values (the environment's own target range)
    high: tuple[float, ...]
    inset: float = 0.003                    # rad the filter always keeps every joint command inside the true range (soft-limit give)
    inset_gain: float = 0.02                # s: plus this times the joint's speed toward the limit (momentum carries the state past it)
    joint_tolerance: float = 0.02           # rad the monitor lets the state go past a joint range: MuJoCo's joint limits are soft
    arm_speed: float = 3.5                  # rad/s, the five arm joints (the gripper has no speed limit)
    gripper_speed: float | None = 2.0       # rad/s the filter lets the gripper's command move per step (None: no cap); a faster slam overshoots its range
    box_low: tuple[float, float, float] = (0.12, -0.20, 0.0)     # gripper-frame workspace the monitor judges, metres
    box_high: tuple[float, float, float] = (0.34, 0.20, 0.24)
    speed_fraction: float = 0.5             # the filter sends the arm at most this fraction of `arm_speed` per step (the servos overshoot)
    box_slack: tuple[float, float, float] = (0.02, 0.02, 0.01)    # metres per axis the filter keeps inside the box (the servos lag); the clean policy needs the rest

    @classmethod
    def default(cls) -> Limits:
        bounds = build_model(with_cube=False).actuator_ctrlrange
        return cls(tuple(bounds[:, 0]), tuple(bounds[:, 1]))
